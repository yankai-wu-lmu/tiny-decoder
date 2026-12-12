"""合成任务基准：比较标准注意力与两种 Synthesizer。

两个合成任务（第三个维度 TinyStories 见 ablation.py）：

1. induction —— **序列依赖**
   随机取一个长度 L 的 key，原样重复一遍，要求模型复制第二个 key。
       [BOS] k1 k2 ... kL  k1 k2 ... kL [EOS]
   关键点：key 的内容每次随机、位置固定。
   模型必须"按内容找到前面相同的那个 token"才能预测，这正是 QKᵀ 提供的能力。
   只靠位置权重的 Random Synthesizer 应该停在随机水平。

2. bag —— **顺序无关**
   给 n_tok 个 token，其中恰好一个出现两次，要求说出是哪一个。
       [BOS] t1 ... tn [ANS] dup [EOS]
   答案只取决于多重集合，与排列无关。均匀聚合就能解，不依赖两两比较。

两者都用损失掩码：只有"该预测"的位置计入 loss（随机内容本身不可预测，
计进去只会稀释信号）。

用法:
    .venv/bin/python synth_bench.py                  # 跑全部（约 5 分钟）
    .venv/bin/python synth_bench.py --steps 800      # 快速试跑
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# make the repository root importable when this file is run directly
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT

VARIANTS = ["sdpa", "dense_synth", "random_synth"]
LABEL = {"sdpa": "标准注意力", "dense_synth": "Dense Synth.", "random_synth": "Random Synth."}


# ----------------------------------------------------------------------------
# 任务定义
# ----------------------------------------------------------------------------
class InductionTask:
    """随机 key 重复一遍，要求复制第二个 key。

    任务成立依赖两个随机化，缺一不可：
      1. **key 长度 L 随机** —— 否则两副本间位移是常数，位置权重学一条对角线即可复制。
      2. **前缀长度 F 随机** —— 否则第一个副本永远从位置 1 开始，key[k] 永远在
         k+1，绝对位置本身就能索引答案。
    两者都随机后，答案的位置 = j - L，与绝对位置无关且 L 不可知，
    模型只能靠内容匹配找回前一个副本。

    变长序列用右侧 padding 到统一长度；因为因果掩码，前面的位置看不到后面的
    padding，所以不影响计算。loss 只在第二个 key 上计算。
    """

    name = "induction"
    desc = "随机 key 重复，要求复制（序列依赖，key 长度随机）"

    def __init__(self, n_content: int = 16, min_len: int = 8, max_len: int = 16,
                 max_prefix: int = 8):
        self.n_content = n_content
        self.min_len = min_len
        self.max_len = max_len
        self.max_prefix = max_prefix      # 第一个副本的起始位置也随机，堵死绝对位置捷径
        self.BOS = n_content
        self.EOS = n_content + 1
        self.V = n_content + 2
        self.seq_len = 1 + max_prefix + 2 * max_len + 1
        self.block_size = 64
        self.chance_loss = math.log(n_content)
        self.chance_acc = 1.0 / n_content

    def batch(self, B: int, rng: np.random.Generator):
        lens = rng.integers(self.min_len, self.max_len + 1, size=B)
        seq = np.full((B, self.seq_len), self.EOS, dtype=np.int64)
        mask = np.zeros((B, self.seq_len - 1), dtype=np.float32)

        for b in range(B):
            L = int(lens[b])
            key = rng.integers(0, self.n_content, size=L)
            F = int(rng.integers(0, self.max_prefix + 1))   # 随机前缀长度
            start = 1 + F
            seq[b, 0] = self.BOS
            seq[b, start:start + L] = key
            seq[b, start + L:start + 2 * L] = key
            seq[b, start + 2 * L] = self.EOS
            mask[b, start + L - 1:start + 2 * L - 1] = 1.0   # 只考"复制第二个 key"

        x, y = seq[:, :-1], seq[:, 1:]
        return x, y, mask


class BagTask:
    """n_tok 个 token 中恰好一个出现两次，找出它。与排列无关。"""

    name = "bag"
    desc = "找出重复的 token（顺序无关）"

    def __init__(self, n_content: int = 32, n_tok: int = 16):
        assert n_tok < n_content, "n_tok 必须小于词表，否则不存在重复 token，标签无意义"
        self.n_content = n_content
        self.n_tok = n_tok
        self.BOS = n_content
        self.ANS = n_content + 1
        self.EOS = n_content + 2
        self.V = n_content + 3
        self.seq_len = 1 + n_tok + 3
        self.block_size = 64
        self.chance_loss = math.log(n_content)
        self.chance_acc = 1.0 / n_content

    def batch(self, B: int, rng: np.random.Generator):
        dup = rng.integers(0, self.n_content, size=B)
        seq = np.empty((B, self.seq_len), dtype=np.int64)
        for b in range(B):
            others = [t for t in range(self.n_content) if t != dup[b]]
            pick = rng.choice(others, size=self.n_tok - 1, replace=False)
            toks = np.concatenate([[dup[b]], pick])
            rng.shuffle(toks)
            seq[b, 0] = self.BOS
            seq[b, 1:1 + self.n_tok] = toks
            seq[b, 1 + self.n_tok] = self.ANS
            seq[b, 2 + self.n_tok] = dup[b]
            seq[b, -1] = self.EOS

        x, y = seq[:, :-1], seq[:, 1:]
        mask = np.zeros_like(y, dtype=np.float32)
        mask[:, 1 + self.n_tok] = 1.0          # 只考 [ANS] 之后那一个答案
        return x, y, mask


class MajorityTask:
    """找出得票最多的 token（顺序无关）。

    [BOS] + 6 个 token + [ANS] + 答案 + [EOS]
    其中获胜者得 3 票，另外 3 个各得 1 票 —— 与排列无关，只需要计数。
    随机水平 1/8。
    """

    name = "majority"
    desc = "找出得票最多的 token（顺序无关）"

    def __init__(self, n_content: int = 8, n_tok: int = 6, win_votes: int = 3):
        n_other = n_tok - win_votes
        assert 0 < n_other <= n_content - 1, "票数配置不合法"
        self.n_content, self.n_tok, self.win_votes = n_content, n_tok, win_votes
        self.BOS = n_content
        self.ANS = n_content + 1
        self.EOS = n_content + 2
        self.V = n_content + 3
        self.seq_len = 1 + n_tok + 3
        self.block_size = 32
        self.chance_loss = math.log(n_content)
        self.chance_acc = 1.0 / n_content

    def batch(self, B: int, rng: np.random.Generator):
        seq = np.empty((B, self.seq_len), dtype=np.int64)
        for b in range(B):
            winner = int(rng.integers(0, self.n_content))
            others = [t for t in range(self.n_content) if t != winner]
            pick = rng.choice(others, size=self.n_tok - self.win_votes, replace=False)
            toks = np.concatenate([np.full(self.win_votes, winner), pick])
            rng.shuffle(toks)
            seq[b, 0] = self.BOS
            seq[b, 1:1 + self.n_tok] = toks
            seq[b, 1 + self.n_tok] = self.ANS
            seq[b, 2 + self.n_tok] = winner
            seq[b, -1] = self.EOS
        x, y = seq[:, :-1], seq[:, 1:]
        mask = np.zeros_like(y, dtype=np.float32)
        mask[:, 1 + self.n_tok] = 1.0
        return x, y, mask


class ContainsTask:
    """判断某个 token 是否出现在前面的集合里（顺序无关）。

    [BOS] + 集合 + [Q] + q + 答案 + [EOS]
    答案紧跟在查询词后面 —— 这一点很关键：查询位置自身的表示就是 q，
    注意力可以直接拿它去和集合元素比对（1 跳）。
    若中间再插一个 [ANS]，模型必须先用一层把 q 取过来、再用一层比对（2 跳），
    实测 3 层模型学不动，会停在随机水平。

    默认集合大小 6 < 词表 8，随机水平 50%。
    """

    name = "contains"
    desc = "判断集合里是否含 q（顺序无关）"

    def __init__(self, n_content: int = 8, n_tok: int = 6):
        assert n_tok < n_content
        self.n_content, self.n_tok = n_content, n_tok
        self.BOS = n_content
        self.Q = n_content + 1
        self.YES = n_content + 2
        self.NO = n_content + 3
        self.EOS = n_content + 4
        self.V = n_content + 5
        self.seq_len = 1 + n_tok + 4
        self.block_size = 32
        self.chance_loss = math.log(2)
        self.chance_acc = 0.5

    def batch(self, B: int, rng: np.random.Generator):
        seq = np.empty((B, self.seq_len), dtype=np.int64)
        for b in range(B):
            toks = rng.integers(0, self.n_content, size=self.n_tok)
            if rng.random() < 0.5:
                q = int(toks[rng.integers(0, self.n_tok)])
            else:
                absent = [t for t in range(self.n_content) if t not in set(toks.tolist())]
                q = int(rng.choice(absent)) if absent else int(toks[0])
            seq[b, 0] = self.BOS
            seq[b, 1:1 + self.n_tok] = toks
            seq[b, 1 + self.n_tok] = self.Q
            seq[b, 2 + self.n_tok] = q
            seq[b, 3 + self.n_tok] = self.YES if q in toks else self.NO
            seq[b, -1] = self.EOS
        x, y = seq[:, :-1], seq[:, 1:]
        mask = np.zeros_like(y, dtype=np.float32)
        mask[:, 2 + self.n_tok] = 1.0
        return x, y, mask


# ----------------------------------------------------------------------------
# 训练与评估
# ----------------------------------------------------------------------------
def masked_loss(logits, y, mask):
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                             reduction="none").view(y.shape)
    return (losses * mask).sum() / mask.sum().clamp(min=1)


def lr_at(step, total, warmup, base, minimum):
    if step < warmup:
        return base * (step + 1) / warmup
    r = (step - warmup) / max(1, total - warmup)
    return minimum + 0.5 * (1 + math.cos(math.pi * r)) * (base - minimum)


def build_eval_set(task, device, n_batches: int = 8, B: int = 128, seed: int = 12345):
    """固定一份评估集：所有变体、所有种子共用，消除评估抽样噪声。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        x, y, m = task.batch(B, rng)
        out.append((torch.from_numpy(x).to(device),
                    torch.from_numpy(y).to(device),
                    torch.from_numpy(m).to(device)))
    return out


@torch.no_grad()
def evaluate(model, eval_set):
    model.eval()
    tot_loss, correct, counted = 0.0, 0, 0
    for x, y, m in eval_set:
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=x.device.type == "mps"):
            logits, _ = model(x)
        logits = logits.float()
        tot_loss += masked_loss(logits, y, m).item()
        correct += int(((logits.argmax(-1) == y) & (m > 0)).sum())
        counted += int((m > 0).sum())
    model.train()
    return tot_loss / len(eval_set), correct / counted


def run_one(task, attn_type, seed, args, device, eval_set):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = GPT(task.V, d=128, n_head=4, n_layer=3,
                block_size=task.block_size, attn_type=attn_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.warmup, args.lr, args.lr * 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, m = task.batch(args.batch_size, rng)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        m = torch.from_numpy(m).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "mps"):
            logits, _ = model(x)
        loss = masked_loss(logits.float(), y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    secs = time.perf_counter() - t0
    loss, acc = evaluate(model, eval_set)
    return {"params": model.num_params(), "loss": loss, "acc": acc, "seconds": secs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--n-seeds", type=int, default=5,
                    help="每个变体跑几个独立种子（用于均值±标准差）")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--tasks", default="induction,bag")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    registry = {"induction": InductionTask, "bag": BagTask,
                "majority": MajorityTask, "contains": ContainsTask}
    tasks = [registry[t.strip()]() for t in args.tasks.split(",") if t.strip()]
    seeds = list(range(args.n_seeds))

    print(f"设备 {device} | 每配置 {args.steps} 步 × {len(seeds)} 个种子 "
          f"× {len(VARIANTS)} 个变体")
    print(f"评估集固定（同一份数据，所有配置共用）\n")

    for task in tasks:
        eval_set = build_eval_set(task, device)
        print("=" * 84)
        print(f"任务: {task.name} —— {task.desc}")
        print(f"  词表 {task.V} | 序列长 {task.seq_len} | 随机水平 loss "
              f"{task.chance_loss:.3f} / 准确率 {task.chance_acc:.1%}")
        print("=" * 84)
        print(f"  {'变体':<16} {'参数':>6} {'loss (mean±std)':>20} "
              f"{'准确率 (mean±std)':>22} {'相对随机':>9}")
        print("  " + "-" * 80)

        for v in VARIANTS:
            rs = [run_one(task, v, sd, args, device, eval_set) for sd in seeds]
            L = np.array([r["loss"] for r in rs], dtype=float)
            A = np.array([r["acc"] for r in rs], dtype=float)
            ddof = 1 if len(rs) > 1 else 0
            print(f"  {LABEL[v]:<16} {rs[0]['params']/1e3:>5.0f}k "
                  f"{L.mean():>10.4f} ± {L.std(ddof=ddof):.4f} "
                  f"{A.mean()*100:>13.1f}% ± {A.std(ddof=ddof)*100:.1f}% "
                  f"{A.mean()/task.chance_acc:>8.1f}x", flush=True)
            print(f"  {'':<16} {'':>6} {'逐个种子 acc: ' + ' '.join(f'{a*100:.0f}%' for a in A):<50}")
        print()


if __name__ == "__main__":
    main()

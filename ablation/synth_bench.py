"""Synthetic-task benchmark: standard attention vs. the two Synthesizers.

Three synthetic tasks (the fourth dimension, TinyStories, lives in story_bench.py):

1. induction - **sequence-dependent**
   A key of random length L is repeated verbatim; the model must copy the second key.
       [BOS] k1 k2 ... kL  k1 k2 ... kL [EOS]
   Both the content and the position are randomised.
   The model can only predict it by matching content, which is exactly what QK^T provides.
   A Random Synthesizer, whose weights are position-only, should stay at chance.

2. bag - **order-independent**
   n_tok tokens, exactly one of which occurs twice; identify it.
       [BOS] t1 ... tn [ANS] dup [EOS]
   The answer depends only on the multiset, so uniform pooling suffices - no pairwise comparison.

Both use loss masking: only the positions that are actually predictable contribute
(random content would only dilute the signal).

Usage:
    .venv/bin/python synth_bench.py                  # everything (~5 min)
    .venv/bin/python synth_bench.py --steps 800      # quick smoke test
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
LABEL = {"sdpa": "standard attention", "dense_synth": "Dense Synth.", "random_synth": "Random Synth."}


# ----------------------------------------------------------------------------
# task definitions
# ----------------------------------------------------------------------------
class InductionTask:
    """A random key is repeated; the model must copy the second occurrence.

    The task only works because of two randomisations, and both are needed:
      1. **key length L is random** - otherwise the offset between the two copies is
         constant and a position weight can copy by learning one diagonal.
      2. **prefix length F is random** - otherwise the first copy always starts at
         position 1, key[k] always sits at k+1, and the absolute position alone
         indexes the answer.
    With both randomised, the answer sits at j - L: independent of the absolute
    position and with L unknown,
    so the only way to find the earlier copy is content matching.

    Variable-length sequences are right-padded; thanks to the causal mask the earlier
    positions never see the padding. Loss is computed on the second key only.
    """

    name = "induction"
    desc = "repeat a random key (sequence-dependent, random key length)"

    def __init__(self, n_content: int = 16, min_len: int = 8, max_len: int = 16,
                 max_prefix: int = 8):
        self.n_content = n_content
        self.min_len = min_len
        self.max_len = max_len
        self.max_prefix = max_prefix      # the first copy also starts at a random offset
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
            F = int(rng.integers(0, self.max_prefix + 1))   # random prefix length
            start = 1 + F
            seq[b, 0] = self.BOS
            seq[b, start:start + L] = key
            seq[b, start + L:start + 2 * L] = key
            seq[b, start + 2 * L] = self.EOS
            mask[b, start + L - 1:start + 2 * L - 1] = 1.0   # score the second key only

        x, y = seq[:, :-1], seq[:, 1:]
        return x, y, mask


class BagTask:
    """Of n_tok tokens exactly one occurs twice; find it. Order-independent."""

    name = "bag"
    desc = "find the duplicated token (order-independent)"

    def __init__(self, n_content: int = 32, n_tok: int = 16):
        assert n_tok < n_content, "n_tok must be smaller than the vocabulary, otherwise there is no duplicate"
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
        mask[:, 1 + self.n_tok] = 1.0          # score only the single answer after [ANS]
        return x, y, mask


class MajorityTask:
    """Find the token with the most votes (order-independent).

    [BOS] + 6 tokens + [ANS] + answer + [EOS]
    The winner gets 3 votes, three others get 1 each - order-independent, counting suffices.
    Chance level is 1/8.
    """

    name = "majority"
    desc = "find the most frequent token (order-independent)"

    def __init__(self, n_content: int = 8, n_tok: int = 6, win_votes: int = 3):
        n_other = n_tok - win_votes
        assert 0 < n_other <= n_content - 1, "invalid vote configuration"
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
    """Is a given token contained in the preceding set? (order-independent)

    [BOS] + set + [Q] + q + answer + [EOS]
    The answer directly follows the query token - which matters: the query position
    already represents q,
    so attention can compare it against the set elements in a single hop.
    Inserting an [ANS] token in between would force two hops (fetch q, then compare),
    which a 3-layer model does not learn:
    measured behaviour is chance level.

    Default set size 6 < vocabulary 8, chance level 50%.
    """

    name = "contains"
    desc = "is q in the set? (order-independent)"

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
# training and evaluation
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
    """Build one fixed evaluation set, shared by every variant and seed."""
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
                    help="independent seeds per variant (for mean +- standard deviation)")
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

    print(f"device {device} | {args.steps} steps x {len(seeds)} seeds per configuration "
          f"x {len(VARIANTS)} variants")
    print(f"fixed evaluation set (same data for every configuration)\n")

    for task in tasks:
        eval_set = build_eval_set(task, device)
        print("=" * 84)
        print(f"task: {task.name} - {task.desc}")
        print(f"  vocab {task.V} | seq len {task.seq_len} | chance loss "
              f"{task.chance_loss:.3f} / chance acc {task.chance_acc:.1%}")
        print("=" * 84)
        print(f"  {'variant':<16} {'params':>6} {'loss (mean+-std)':>20} "
              f"{'accuracy (mean+-std)':>22} {'vs chance':>9}")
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
            print(f"  {'':<16} {'':>6} {'per-seed acc: ' + ' '.join(f'{a*100:.0f}%' for a in A):<50}")
        print()


if __name__ == "__main__":
    main()

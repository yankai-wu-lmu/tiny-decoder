"""Training script.

Usage:
    # overfitting self-check first (loss must approach 0, otherwise the model,
    # the loss or the mask is wrong)
    .venv/bin/python train.py --overfit

    # the real run
    .venv/bin/python train.py --max-steps 20000

    # quick look at the behaviour
    .venv/bin/python train.py --max-steps 500 --eval-interval 100
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, generate

BOS_ID, EOS_ID = 0, 1


# ----------------------------------------------------------------------------
# learning-rate schedule: warmup + cosine
# ----------------------------------------------------------------------------
def get_lr(step: int, max_steps: int, warmup: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (base_lr - min_lr)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
class TokenStream:
    def __init__(self, path: Path, in_memory: bool = True):
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        self.data = np.array(arr) if in_memory else arr
        self.n = len(self.data)

    def batch(self, offsets, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """offsets: array of start indices. Returns x, y where y is x shifted by one."""
        x = np.stack([self.data[i: i + T] for i in offsets]).astype(np.int64)
        y = np.stack([self.data[i + 1: i + 1 + T] for i in offsets]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
        )

    def rand_offsets(self, rng: np.random.Generator, B: int, T: int) -> np.ndarray:
        return rng.integers(0, self.n - T - 1, size=B)


@torch.no_grad()
def evaluate(model, stream: TokenStream, groups, T, device, device_type) -> float:
    """Mean loss over a fixed set of offset groups. groups: array of shape (G, B)."""
    model.eval()
    total = 0.0
    for offsets in groups:
        x, y = stream.batch(offsets, T, device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / len(groups)


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    # model
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-layer", type=int, default=3)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "dense_synth", "random_synth"],
                    help="attention implementation: standard / Dense Synthesizer / Random Synthesizer")
    # data
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tokenizer", default="data/bpe8k.json")
    ap.add_argument("--mmap", action="store_true", help="do not load the training stream into RAM")
    # training
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    # evaluation
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--eval-groups", type=int, default=32)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--sample-tokens", type=int, default=256)
    # misc
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--overfit", action="store_true", help="single-batch overfitting self-check")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"],
                    help="auto = MPS if available; cpu for debugging")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    device_type = device.type
    T, B = args.block_size, args.batch_size

    train = TokenStream(Path(args.data_dir) / "bpe_train.bin", in_memory=not args.mmap)
    val = TokenStream(Path(args.data_dir) / "bpe_val.bin", in_memory=True)
    tok = Tokenizer.from_file(args.tokenizer)

    model = GPT(
        vocab_size=tok.get_vocab_size(), d=args.d, n_head=args.n_head,
        n_layer=args.n_layer, block_size=T, dropout=args.dropout,
        attn_type=args.attn,
    ).to(device)

    print(f"device: {device} | parameters: {model.num_params()/1e6:.2f}M")
    print(f"config: d={args.d} H={args.n_head} L={args.n_layer} T={T} B={B} "
          f"V={tok.get_vocab_size()} attn={args.attn}")
    print(f"tokens per step: {T*B:,} | planned {args.max_steps:,} steps "
          f"(~{T*B*args.max_steps/1e6:.0f}M tokens)")

    # fixed validation batches: drawn once, reused throughout, so runs stay comparable
    val_groups = np.stack([
        val.rand_offsets(np.random.default_rng(10_000 + g), B, T)
        for g in range(args.eval_groups)
    ])

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- overfitting self-check ----------------
    if args.overfit:
        print("\n=== overfitting self-check: repeated steps on one fixed batch ===")
        x, y = train.batch(train.rand_offsets(rng, B, T), T, device)
        model.train()
        t0 = time.perf_counter()
        for step in range(300):
            lr = get_lr(step, 300, 20, args.lr, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            if step % 25 == 0 or step == 299:
                print(f"  step {step:3d} | loss {loss.item():.4f} | lr {lr:.2e}")
        print(f"took {time.perf_counter()-t0:.1f}s")
        print("Criterion: loss must fall below 0.1. Stuck above 2 means the mask "
              "direction or the y shift is wrong.")
        return

    # ---------------- real training ----------------
    best_val = float("inf")
    t_start = time.perf_counter()
    tokens_seen = 0
    loss_hist = []

    model.train()
    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps, args.warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = train.batch(train.rand_offsets(rng, B, T), T, device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        tokens_seen += T * B
        loss_hist.append(loss.item())

        if step % args.log_interval == 0:
            dt = time.perf_counter() - t_start
            print(f"step {step:6d} | train {loss.item():.3f} | lr {lr:.2e} | "
                  f"{tokens_seen/dt/1000:.1f}k tok/s | {dt/60:5.1f} min")

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            torch.mps.synchronize() if device_type == "mps" else None
            v = evaluate(model, val, val_groups, T, device, device_type)

            # fixed-seed sample, so generation quality can be tracked by eye
            torch.manual_seed(42)
            idx = torch.full((1, 1), BOS_ID, dtype=torch.long, device=device)
            out = generate(model, idx, args.sample_tokens, device_type=device_type)
            text = tok.decode(out[0, 1:].tolist()).strip().replace("\n", " ")

            print(f"\n--- step {step} | val {v:.3f} (ppl {math.exp(v):.1f}) ---")
            print(f"  sample: {text[:220]}")
            print()

            ckpt = {
                "model": model.state_dict(),
                "config": model.config,
                "step": step,
                "val_loss": v,
                "args": vars(args),
            }
            torch.save(ckpt, out_dir / "last.pt")
            if v < best_val:
                best_val = v
                torch.save(ckpt, out_dir / "best.pt")
                print("  new best val loss, saved best.pt\n")

    total = (time.perf_counter() - t_start) / 60
    print(f"training finished | {total:.1f} min | best val loss {best_val:.3f}")
    (out_dir / "run.json").write_text(
        json.dumps({"best_val": best_val, "steps": args.max_steps,
                    "minutes": round(total, 1), "args": vars(args)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

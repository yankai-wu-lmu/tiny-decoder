"""Attention ablation on TinyStories, with progress reporting.

Each (variant x seed) trains for a fixed number of steps and is scored on a
fixed validation set.

Usage:
    .venv/bin/python story_bench.py --steps 6000 --seeds 3
    .venv/bin/python story_bench.py --steps 2000 --seeds 1 --variants sdpa   # smoke test
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# make the repository root importable when this file is run directly
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT
from progress import Progress, fmt

VARIANTS = ["sdpa", "dense_synth", "random_synth"]
LABEL = {"sdpa": "standard attention", "dense_synth": "Dense Synth", "random_synth": "Random Synth"}


def get_batch(stream, rng, B, T, device):
    ix = rng.integers(0, len(stream) - T - 1, size=B)
    x = np.stack([stream[i:i + T] for i in ix]).astype(np.int64)
    y = np.stack([stream[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def build_eval_groups(val, B, T, n_groups, seed=12345):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, len(val) - T - 1, size=B) for _ in range(n_groups)]


@torch.no_grad()
def evaluate(model, val, groups, T, device):
    model.eval()
    tot = 0.0
    for ix in groups:
        x = torch.from_numpy(np.stack([val[i:i + T] for i in ix]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([val[i + 1:i + 1 + T] for i in ix]).astype(np.int64)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "mps"):
            _, loss = model(x, y)
        tot += loss.item()
    model.train()
    return tot / len(groups)


def run_one(variant, seed, args, prog, device, train, val, groups, run_no, run_total):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = GPT(args.vocab, d=args.d, n_head=args.n_head, n_layer=args.n_layer,
                block_size=args.block, attn_type=variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    T, B = args.block, args.batch

    prog.start_run(f"{LABEL[variant]} · seed {seed}", args.steps)
    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        warm = args.warmup
        if step < warm:
            lr = args.lr * (step + 1) / warm
        else:
            r = (step - warm) / max(1, args.steps - warm)
            lr = args.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (args.lr - args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train, rng, B, T, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "mps"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            prog.update(step)
        if step % 1000 == 0 and step:
            print(f"    [{run_no}/{run_total}] {LABEL[variant]} seed{seed} "
                  f"step {step} train {loss.item():.3f} "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)

    v = evaluate(model, val, groups, T, device)
    prog.finish_run()
    return v, model.num_params(), time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-layer", type=int, default=3)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-groups", type=int, default=16)
    ap.add_argument("--out", default="story_results.json")
    ap.add_argument("--remaining-minutes", type=float, default=0,
                    help="minutes of other work queued after this stage (for the overall ETA)")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # read fully into memory: much faster than memmap for random batches (862 MB)
    train = np.array(np.memmap("data/bpe_train.bin", dtype=np.uint16, mode="r"))
    val = np.array(np.memmap("data/bpe_val.bin", dtype=np.uint16, mode="r"))
    groups = build_eval_groups(val, args.batch, args.block, args.eval_groups)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    total_runs = len(variants) * args.seeds
    prog = Progress(Path("bench_progress.json"), stage="TinyStories corpus",
                    runs_total=total_runs,
                    remaining_stages_minutes=args.remaining_minutes)

    print(f"TinyStories comparison | d={args.d} H={args.n_head} L={args.n_layer} "
          f"T={args.block} B={args.batch} | {args.steps} steps x {args.seeds} seeds")
    print(f"{total_runs} runs, about "
          f"{args.steps * 0.16 / 60:.0f} min each\n", flush=True)

    # ---- resumable: read existing results, skip finished (variant, seed) ----
    done = []
    if Path(args.out).exists():
        try:
            done = json.loads(Path(args.out).read_text(encoding="utf-8")).get("done", [])
        except Exception:
            done = []
    done_keys = {(d["variant"], d["seed"]) for d in done}
    pending = [(sd, v) for sd in range(args.seeds) for v in variants
               if (v, sd) not in done_keys]
    if done:
        print(f"resuming: {len(done)} runs done, {len(pending)} left\n", flush=True)

    prog.runs_total = len(done) + len(pending)
    prog.runs_done = len(done)

    def save_partial():
        out = {"config": vars(args), "done": done,
               "updated": time.strftime("%Y-%m-%d %H:%M")}
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                  encoding="utf-8")

    results: dict[str, list] = {v: [d["loss"] for d in done if d["variant"] == v]
                                for v in variants}
    meta = None
    run_no = len(done)
    for seed, v in pending:
        run_no += 1
        loss, params, secs = run_one(v, seed, args, prog, device,
                                     train, val, groups, run_no, total_runs)
        results[v].append(loss)
        meta = {"params": params, "seconds": secs}
        done.append({"variant": v, "seed": seed, "loss": loss,
                     "minutes": round(secs / 60, 1)})
        save_partial()
        print(f"  {LABEL[v]:<16} seed{seed}  val {loss:.4f}  (ppl {math.exp(loss):.2f})"
              f"  [{secs/60:.1f} min]", flush=True)

    print("\n" + "=" * 66)
    print(f"{'variant':<18} {'val loss (mean±std)':>24} {'ppl':>8}")
    print("-" * 66)
    summary = {}
    for v in variants:
        arr = np.array(results[v]) if results[v] else np.array([float("nan")])
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary[v] = {"mean": mean, "std": std, "all": results[v]}
        print(f"{LABEL[v]:<18} {mean:>16.4f} ± {std:.4f} {math.exp(mean):>8.2f}")
    print("=" * 66)

    out = {
        "config": vars(args),
        "params": meta["params"] if meta else 0,
        "results": summary,
        "done": done,
        "updated": time.strftime("%Y-%m-%d %H:%M"),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresults written to {args.out}")
    prog.finish()


if __name__ == "__main__":
    main()

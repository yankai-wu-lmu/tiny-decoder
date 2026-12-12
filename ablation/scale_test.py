"""Scaling experiment: same task, different widths - does the gap close with capacity?

Usage:
    .venv/bin/python scale_test.py --d 256 --steps 3000 --seeds 3
    .venv/bin/python scale_test.py --d 512 --steps 3000 --seeds 2 --tasks induction
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# make the repository root importable when this file is run directly
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT
from synth_bench import (ContainsTask, InductionTask, build_eval_set, evaluate,
                         lr_at, masked_loss, LABEL, VARIANTS)
from progress import Progress


def run(task, d, n_head, variant, steps, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = GPT(task.V, d=d, n_head=n_head, n_layer=3,
            block_size=task.block_size, attn_type=variant).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.01)
    t0 = time.perf_counter()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, steps, 100, 1e-3, 1e-4)
        x, y, msk = task.batch(64, rng)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        msk = torch.from_numpy(msk).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "mps"):
            logits, _ = m(x)
        loss = masked_loss(logits.float(), y, msk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    _, acc = evaluate(m, build_eval_set(task, device, n_batches=4, B=100, seed=7))
    return acc, m.num_params(), time.perf_counter() - t0


def load_done(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-head", type=int, default=0, help="0 = use d/64")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", default="induction,contains")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--remaining-minutes", type=float, default=0)
    ap.add_argument("--stage-name", default="", help="stage name shown in the progress output")
    ap.add_argument("--out", default="scale_results.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    n_head = args.n_head or max(1, args.d // 64)
    registry = {"induction": InductionTask, "contains": ContainsTask}
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # ---- resumable: read existing results, skip finished combinations ----
    out_path = Path(args.out)
    done = load_done(out_path)
    tasks = {t: registry[t]() for t in task_names}
    all_jobs = [(t, v, sd) for t in task_names for v in variants
                for sd in range(args.seeds)]
    pending = [(t, v, sd) for (t, v, sd) in all_jobs
               if f"d{args.d}:{t}:{v}:{sd}" not in done]
    if len(done):
        print(f"resuming: {len(all_jobs) - len(pending)} combinations already done, "
              f"{len(pending)} left for this run", flush=True)

    prog = Progress(Path("bench_progress.json"),
                    stage=args.stage_name or f"d={args.d} scaling",
                    runs_total=len(all_jobs),
                    remaining_stages_minutes=args.remaining_minutes)
    prog.runs_done = len(all_jobs) - len(pending)

    print(f"d={args.d}, n_head={n_head}, {args.steps} steps x {args.seeds} seeds")
    for tname in task_names:
        task = tasks[tname]
        print(f"\n=== {task.name} (chance {task.chance_acc:.1%}) ===", flush=True)
        for v in variants:
            for sd in range(args.seeds):
                key = f"d{args.d}:{tname}:{v}:{sd}"
                if key in done:
                    continue
                prog.start_run(f"{task.name} · {LABEL[v]} · seed {sd}", args.steps)
                acc, params, secs = run(task, args.d, n_head, v, args.steps, sd, device)
                prog.finish_run()
                done[key] = {"task": tname, "variant": v, "seed": sd, "d": args.d,
                             "acc": acc, "params": params, "seconds": round(secs, 1)}
                out_path.write_text(json.dumps(done, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

        # aggregate this task across variants
        for v in variants:
            accs = [done[f"d{args.d}:{tname}:{v}:{sd}"]["acc"]
                    for sd in range(args.seeds)
                    if f"d{args.d}:{tname}:{v}:{sd}" in done]
            if not accs:
                continue
            arr = np.array(accs)
            std = arr.std(ddof=1) if len(arr) > 1 else 0.0
            print(f"  {LABEL[v]:<16} {done[f'd{args.d}:{tname}:{v}:0']['params']/1e6:>5.2f}M  "
                  + " ".join(f"{a*100:5.1f}%" for a in arr)
                  + f"   -> {arr.mean()*100:5.1f}% ± {std*100:.1f}%", flush=True)

    prog.finish()
    print(f"\nall results written to {out_path}")


if __name__ == "__main__":
    main()

"""Full experiment matrix: run every synthetic task, one JSONL line per training run.

Design principles
--------
* Every run is persisted (results/runs.jsonl); every number in the report is
  generated from that data, never transcribed by hand.
* Resumable: finished job ids are skipped.
* Fixed evaluation set: shared by all variants and seeds, which removes sampling noise.
* Same seed, same steps, same data order - only the attention layer differs.

Usage:
    .venv/bin/python run_matrix.py                 # everything (~30 min)
    .venv/bin/python run_matrix.py --only d128     # one group only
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
from progress import Progress
from synth_bench import (ContainsTask, InductionTask, MajorityTask,
                         build_eval_set, evaluate, lr_at, masked_loss, VARIANTS, LABEL)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results"
JSONL = OUT_DIR / "runs.jsonl"

# ---------------------------------------------------------------- task matrix
INDUCTION_KW = dict(min_len=8, max_len=16, max_prefix=8)
INDUCTION_SHORT = dict(min_len=4, max_len=6, max_prefix=2)
INDUCTION_LONG = dict(min_len=20, max_len=28, max_prefix=8)

GROUPS = {
    # main experiment: d=128, three tasks, five seeds each
    "d128": dict(d=128, steps=None, seeds=5, jobs=[
        ("induction", 1500, INDUCTION_KW),
        ("contains", 3000, {}),
        ("majority", 1500, {}),
    ]),
    # scaling: d=256, two tasks, three seeds each
    "d256": dict(d=256, steps=None, seeds=3, jobs=[
        ("induction", 3000, INDUCTION_KW),
        ("contains", 3000, {}),
    ]),
    # length sweep: d=128, one seed, three information budgets
    "sweep": dict(d=128, steps=None, seeds=1, jobs=[
        ("induction", 1500, INDUCTION_SHORT),
        ("induction", 1500, INDUCTION_KW),
        ("induction", 1500, INDUCTION_LONG),
    ]),
}

REGISTRY = {"induction": InductionTask, "contains": ContainsTask,
            "majority": MajorityTask}


def job_id(d, task, variant, seed, steps, kw) -> str:
    k = ",".join(f"{a}={b}" for a, b in sorted(kw.items()))
    return f"d{d}|{task}|{k}|{steps}|{variant}|s{seed}"


def load_done() -> set[str]:
    if not JSONL.exists():
        return set()
    ids = set()
    for line in JSONL.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["id"])
        except Exception:
            continue
    return ids


def run_one(task, d, n_head, variant, steps, seed, device, eval_set):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GPT(task.V, d=d, n_head=n_head, n_layer=3,
                block_size=task.block_size, attn_type=variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.01)
    t0 = time.perf_counter()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, steps, 100, 1e-3, 1e-4)
        x, y, m = task.batch(64, rng)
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
    eval_loss, acc = evaluate(model, eval_set)
    return {"eval_loss": round(eval_loss, 6), "acc": round(acc, 6),
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="run one group only: d128 / d256 / sweep")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=100)
    args = ap.parse_args()

    device = torch.device(args.device)
    OUT_DIR.mkdir(exist_ok=True)
    done = load_done()
    groups = [args.only] if args.only else list(GROUPS)

    total_jobs = 0
    for g in groups:
        cfg = GROUPS[g]
        for task_name, steps, kw in cfg["jobs"]:
            total_jobs += len(VARIANTS) * cfg["seeds"]
    print(f"{total_jobs} runs planned, {len(done)} already recorded\n", flush=True)

    prog = Progress(Path("bench_progress.json"), stage="full synthetic matrix",
                    runs_total=total_jobs, remaining_stages_minutes=0)
    prog.runs_done = min(len(done), total_jobs)
    n_run = 0

    for g in groups:
        cfg = GROUPS[g]
        d = cfg["d"]
        n_head = max(1, d // 64)
        for task_name, steps, kw in cfg["jobs"]:
            task = REGISTRY[task_name](**kw)
            # the sweep needs a longer context; 96 for all three budgets so that
            # window size does not become a second variable
            if g == "sweep":
                task.block_size = 96
            eval_set = build_eval_set(task, device, n_batches=args.eval_batches,
                                      B=args.eval_batch_size, seed=12345)
            tag = f"{g} · {task_name}"
            if kw:
                tag += f"({kw.get('min_len')}-{kw.get('max_len')})"
            print(f"\n=== {tag} | d={d} | {steps} steps ===", flush=True)

            for v in VARIANTS:
                for sd in range(cfg["seeds"]):
                    jid = job_id(d, task_name, v, sd, steps, kw)
                    if jid in done:
                        continue
                    n_run += 1
                    prog.start_run(f"{tag} · {LABEL[v]} · seed {sd}", steps)
                    r = run_one(task, d, n_head, v, steps, sd, device, eval_set)
                    prog.finish_run()
                    rec = {"id": jid, "group": g, "task": task_name, "task_kw": kw,
                           "d": d, "n_head": n_head, "n_layer": 3, "steps": steps,
                           "variant": v, "seed": sd,
                           "batch_size": 64, "lr": 1e-3,
                           "eval_batches": args.eval_batches,
                           "eval_batch_size": args.eval_batch_size,
                           "chance_acc": round(task.chance_acc, 6),
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **r}
                    with open(JSONL, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add(jid)
                    print(f"  {LABEL[v]:<16} seed{sd}  acc {r['acc']*100:5.1f}%  "
                          f"loss {r['eval_loss']:.4f}  ({r['seconds']:.0f}s)", flush=True)

    prog.finish()
    print(f"\n{n_run} new runs, {len(done)} records total -> {JSONL}")


if __name__ == "__main__":
    main()

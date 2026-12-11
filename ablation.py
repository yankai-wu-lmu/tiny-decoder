"""Attention ablation: standard / Dense Synthesizer / Random Synthesizer.

Identical seed, step count and data order -- only the attention implementation
changes.

Usage:
    .venv/bin/python ablation.py --steps 6000      # full run (~70 min)
    .venv/bin/python ablation.py --skip-train      # evaluate existing checkpoints only
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, generate

VARIANTS = ["sdpa", "dense_synth", "random_synth"]
LABEL = {"sdpa": "standard attention", "dense_synth": "Dense Synthesizer",
         "random_synth": "Random Synthesizer"}
BOS_ID, EOS_ID = 0, 1

# frequent words to exclude when looking for character names
STOP = set("""The A An Once One He She It They We I You His Her Their Our My Your
This That These Those There Then When After Before And But So If At In On For
To With From As By Not No Yes Do Did Does Was Were Is Are Had Has Have""".split())


def train_one(variant: str, steps: int, seed: int, root: Path) -> Path:
    out_dir = root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "train.log"
    cmd = [
        sys.executable, "train.py",
        "--attn", variant,
        "--max-steps", str(steps),
        "--seed", str(seed),
        "--eval-interval", "1000",
        "--log-interval", "200",
        "--out-dir", str(out_dir),
    ]
    t0 = time.perf_counter()
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    return out_dir / "best.pt", time.perf_counter() - t0


def story_probe(story: str) -> dict | None:
    """Find the character via the explicit "named X" introduction pattern and
    check whether the protagonist persists through the second half.

    In TinyStories characters are almost always introduced as "a boy named Tom";
    this pattern is far more reliable than counting capitalised words, which also
    picks up sentence-initial function words and multi-character stories.
    """
    introduced = re.findall(r"named ([A-Z][a-zA-Z']+)", story)
    if not introduced:
        return None
    protagonist = introduced[0]
    half = len(story) // 2
    # does the protagonist still appear in the second half?
    persistence = int(protagonist in story[half:])
    return {
        "protagonist": protagonist,
        "n_characters": len(set(introduced)),
        "persistence": persistence,
    }


@torch.no_grad()
def evaluate(ckpt: Path, tok: Tokenizer, n_samples: int = 12,
             max_new: int = 200, temperature: float = 0.7) -> dict:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = GPT(**ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()

    stories, probes, finished = [], [], []
    for i in range(n_samples):
        torch.manual_seed(1000 + i)
        idx = torch.full((1, 1), BOS_ID, dtype=torch.long)
        out = generate(model, idx, max_new, temperature=temperature,
                       top_k=50, device_type="cpu")
        ids = out[0, 1:].tolist()
        story = tok.decode(ids, skip_special_tokens=True).strip()
        stories.append(story)
        finished.append(bool(ids and ids[-1] == EOS_ID))
        pr = story_probe(story)
        if pr is not None:
            probes.append(pr)

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "val": ck.get("val_loss"),
        "step": ck.get("step"),
        "eos_rate": sum(finished) / len(finished),
        "persistence": (sum(p["persistence"] for p in probes) / len(probes)
                        if probes else None),
        "n_characters": (sum(p["n_characters"] for p in probes) / len(probes)
                         if probes else None),
        "n_scored": len(probes),
        "stories": stories,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--root", default="checkpoints/ablation")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--samples", type=int, default=12)
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file("data/bpe8k.json")

    results: dict[str, dict] = {}
    for v in VARIANTS:
        ckpt = root / v / "best.pt"
        elapsed = None
        if not args.skip_train:
            print(f"\n=== training {LABEL[v]} ({args.steps} steps) ===", flush=True)
            ckpt, elapsed = train_one(v, args.steps, args.seed, root)
        if not ckpt.exists():
            print(f"  skipping {v}: {ckpt} not found")
            continue
        r = evaluate(ckpt, tok, n_samples=args.samples)
        r["minutes"] = round(elapsed / 60, 1) if elapsed else None
        results[v] = r
        print(f"  {LABEL[v]}: val {r['val']:.4f} | "
              f"protagonist persistence {r['persistence']:.0%} | "
              f"natural ending {r['eos_rate']:.0%}",
              flush=True)

    if not results:
        return

    # ---------------- summary ----------------
    print("\n" + "=" * 78)
    print(f"{'variant':<20} {'params':>8} {'val loss':>10} {'ppl':>7} "
          f"{'persistence':>12} {'chars':>7} {'EOS':>7}")
    print("-" * 78)
    base = results.get("sdpa", {}).get("val")
    for v, r in results.items():
        d = "" if (base is None or v == "sdpa") else f" ({r['val']-base:+.3f})"
        ps = "—" if r["persistence"] is None else f"{r['persistence']:.0%}"
        nc = "—" if r["n_characters"] is None else f"{r['n_characters']:.1f}"
        print(f"{LABEL[v]:<20} {r['params']/1e6:>7.2f}M {r['val']:>9.4f}{d:<8} "
              f"{torch.exp(torch.tensor(r['val'])).item():>7.1f} {ps:>12} "
              f"{nc:>7} {r['eos_rate']:>6.0%}")
    print("=" * 78)

    out = root / "results.json"
    out.write_text(json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk != "stories"} for k, v in results.items()},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsummary written to {out}")

    print("\n" + "=" * 78)
    print("generated samples per variant (same seeds, temperature 0.7)")
    for v, r in results.items():
        print(f"\n--- {LABEL[v]} ---")
        for s in r["stories"][:3]:
            print("  " + s.replace("\n", " ")[:200])


if __name__ == "__main__":
    main()

"""Generate stories from a checkpoint.

Usage:
    .venv/bin/python sample.py                              # best.pt, 3 samples
    .venv/bin/python sample.py --ckpt checkpoints/last.pt -n 5
    .venv/bin/python sample.py --temperature 0.7 --top-k 40
"""

from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from model import GPT, generate

BOS_ID = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="data/bpe8k.json")
    ap.add_argument("-n", "--num", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = Tokenizer.from_file(args.tokenizer)
    print(f"checkpoint: {args.ckpt} | step {ckpt.get('step', '?')} | "
          f"val loss {ckpt.get('val_loss', float('nan')):.3f}")
    print(f"temperature {args.temperature} | top-k {args.top_k}\n")

    for i in range(args.num):
        if args.seed is not None:
            torch.manual_seed(args.seed + i)
        idx = torch.full((1, 1), BOS_ID, dtype=torch.long, device=device)
        out = generate(
            model, idx, args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k,
            device_type=device.type,
        )
        text = tok.decode(out[0, 1:].tolist()).strip()
        print(f"--- sample {i + 1} ({out.shape[1] - 1} tokens) ---")
        print(text)
        print()


if __name__ == "__main__":
    main()

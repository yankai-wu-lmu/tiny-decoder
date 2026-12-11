"""Evaluate a checkpoint on the held-out test split.

The training run reported in the README never evaluated `data/bpe_test.bin`;
run this to get the test loss / perplexity of `checkpoints/best.pt`.

Usage:
    .venv/bin/python eval_test.py                       # 200 batches, seed 1234
    .venv/bin/python eval_test.py --batches 500
    .venv/bin/python eval_test.py --ckpt checkpoints/last.pt --split val

The evaluation uses the same fixed-batch protocol as training (see
`train.evaluate`), so the number is directly comparable to the validation loss
printed in the training log.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT
from train import TokenStream


@torch.no_grad()
def evaluate(model, stream: TokenStream, batches: int, T: int, B: int,
             device, device_type: str, seed: int = 1234) -> tuple[float, float]:
    """Mean cross-entropy over `batches` fixed batches. Returns (loss, std)."""
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        offsets = stream.rand_offsets(rng, B, T)
        x, y = stream.batch(offsets, T, device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16,
                            enabled=device_type in ("mps", "cuda")):
            _, loss = model(x, y)
        losses.append(loss.item())
    arr = np.asarray(losses, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tokenizer", default="data/bpe8k.json")
    ap.add_argument("--batches", type=int, default=200,
                    help="number of batches (each batch = B x T tokens)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])

    tok = Tokenizer.from_file(args.tokenizer)
    if ck["config"]["vocab_size"] != tok.get_vocab_size():
        print(f"warning: checkpoint vocab {ck['config']['vocab_size']} != tokenizer "
              f"vocab {tok.get_vocab_size()}")

    stream = TokenStream(Path(args.data_dir) / f"bpe_{args.split}.bin", in_memory=True)
    n_tokens = args.batches * args.batch_size * args.block_size

    loss, std = evaluate(model, stream, args.batches, args.block_size,
                         args.batch_size, device, device.type, args.seed)

    print(f"checkpoint : {args.ckpt} (step {ck.get('step')})")
    print(f"split      : {args.split}  ({len(stream):,} tokens available)")
    print(f"evaluated  : {args.batches} batches x {args.batch_size} x {args.block_size} "
          f"= {n_tokens:,} tokens")
    print(f"loss       : {loss:.4f} nats/token  (batch-to-batch sd {std:.4f})")
    print(f"perplexity : {math.exp(loss):.2f}")
    print()
    print(f"run.json says best_val = {ck.get('val_loss'):.4f}; "
          f"this {args.split} number is {'higher' if loss > ck.get('val_loss', 0) else 'lower'}.")


if __name__ == "__main__":
    main()

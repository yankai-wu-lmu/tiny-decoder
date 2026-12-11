"""BPE vocabulary training + TinyStories encoding (80/10/10 split by story).

Outputs (default in data/):
    bpe8k.json            BPE vocabulary and merge rules
    bpe_train.bin         training token stream
    bpe_val.bin           validation token stream
    bpe_test.bin          test token stream
    bpe_meta.json         statistics and special tokens

Special tokens (pinned to the front, ids 0..2):
    0 = <begin>           start of story
    1 = <|endoftext|>     end of story
    2 = <unk>             never produced (ByteLevel covers all bytes); kept for compatibility

Splitting is done per **story**, not at a token offset -- cutting at a token
offset would put the boundary inside a story and leak validation text into
training.

Usage:
    .venv/bin/python prepare_bpe.py                 # full pipeline
    .venv/bin/python prepare_bpe.py --max-mb 20     # small trial run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOS_STR = "<|endoftext|>"
SPECIALS = ["<begin>", EOS_STR, "<unk>"]
SPLITS = ("train", "val", "test")


def iter_stories(path: Path, max_bytes: int = 0):
    """Yield stories, streaming, split on <|endoftext|>."""
    with open(path, encoding="utf-8") as f:
        tail = ""
        read = 0
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            read += len(chunk)
            parts = (tail + chunk).split(EOS_STR)
            tail = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
            if max_bytes and read >= max_bytes:
                break
        tail = tail.strip()
        if tail:
            yield tail


def build_tokenizer(train_path: Path, vocab_size: int, sample_bytes: int, save_path: Path):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    # ByteLevel: text is first split into byte-level units, so every character has
    # a representation and OOV can never occur.
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def sample():
        read = 0
        for s in iter_stories(train_path):
            yield s
            read += len(s)
            if read >= sample_bytes:
                return

    t0 = time.perf_counter()
    tok.train_from_iterator(sample(), trainer=trainer)
    tok.save(str(save_path))
    return tok, time.perf_counter() - t0


def prepare(tok, src: Path, out_dir: Path, max_bytes: int, ratios, seed, batch: int):
    """Single pass: assign each story to a split at random, encode, write."""
    bos = tok.token_to_id("<begin>")
    eos = tok.token_to_id(EOS_STR)
    rng = np.random.default_rng(seed)

    bufs: dict[str, list[str]] = {n: [] for n in SPLITS}
    stats = {n: {"tokens": 0, "stories": 0} for n in SPLITS}
    handles = {n: open(out_dir / f"bpe_{n}.bin", "wb") for n in SPLITS}

    def flush(name: str) -> None:
        if not bufs[name]:
            return
        encs = tok.encode_batch(bufs[name], add_special_tokens=False)
        pieces = []
        for e in encs:
            ids = np.asarray(e.ids, dtype=np.uint16)
            piece = np.empty(len(ids) + 2, dtype=np.uint16)
            piece[0] = bos
            piece[1:-1] = ids
            piece[-1] = eos
            pieces.append(piece)
        np.concatenate(pieces).tofile(handles[name])
        stats[name]["stories"] += len(encs)
        stats[name]["tokens"] += int(sum(len(p) for p in pieces))
        bufs[name] = []

    t0 = time.perf_counter()
    p_train, p_val = ratios
    for story in iter_stories(src, max_bytes):
        r = rng.random()
        name = "train" if r < p_train else ("val" if r < p_train + p_val else "test")
        bufs[name].append(story)
        if len(bufs[name]) >= batch:
            flush(name)
    for n in SPLITS:
        flush(n)
        handles[n].close()

    dt = time.perf_counter() - t0
    for n in SPLITS:
        stats[n]["file"] = f"bpe_{n}.bin"
        stats[n]["bytes"] = (out_dir / f"bpe_{n}.bin").stat().st_size
    stats["_encode_seconds"] = round(dt, 1)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="BPE vocabulary training + encoding")
    ap.add_argument("--train", default="data/TinyStoriesV2-train.txt")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--sample-mb", type=int, default=150,
                    help="how many MB of text to train the vocabulary on (encoding still uses everything)")
    ap.add_argument("--max-mb", type=int, default=0,
                    help="limit the encoded input (0 = everything); for trial runs")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    train_path = Path(args.train)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / f"bpe{args.vocab_size // 1000}k.json"

    print(f"training BPE vocabulary (vocab_size={args.vocab_size}, sampling {args.sample_mb} MB)...")
    tok, dt = build_tokenizer(train_path, args.vocab_size, args.sample_mb << 20, tok_path)
    real_vocab = tok.get_vocab_size()
    print(f"  done in {dt:.1f}s | vocabulary {real_vocab} | written to {tok_path}")
    print("  special tokens: " + ", ".join(f"{s}={tok.token_to_id(s)}" for s in SPECIALS))

    # vocabulary sanity check: how many tokens one sentence becomes
    demo = "Once upon a time, there was a little girl named Lily."
    enc = tok.encode(demo)
    print(f"  example: {len(enc.tokens)} tokens -> {enc.tokens[:14]}")
    print(f"           decoded back: {tok.decode(enc.ids)!r}")

    print(f"\nencoding ({'all' if not args.max_mb else f'first {args.max_mb} MB'}, 80/10/10 by story)...")
    stats = prepare(tok, train_path, out_dir, args.max_mb << 20, (0.8, 0.1), args.seed, 512)
    total = sum(stats[n]["tokens"] for n in SPLITS)
    for n in SPLITS:
        s = stats[n]
        print(f"  {n:5}: {s['tokens']:>13,} tokens | {s['stories']:>9,} stories | "
              f"{s['bytes'] / 1e6:7.0f} MB")
    print(f"  total: {total:,} tokens | encoding took {stats['_encode_seconds']}s "
          f"({total / max(stats['_encode_seconds'], 1e-9) / 1e6:.2f}M tok/s)")

    meta = {
        "format": "uint16 token stream; story = [<begin>] + bpe ids + [<|endoftext|>]",
        "tokenizer": tok_path.name,
        "vocab_size": real_vocab,
        "special_tokens": {"<begin>": 0, EOS_STR: 1, "<unk>": 2},
        "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "split_by": "story (random, seeded)",
        "seed": args.seed,
        "train": stats["train"],
        "val": stats["val"],
        "test": stats["test"],
        "max_mb": args.max_mb,
    }
    meta_path = out_dir / "bpe_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {meta_path}")

    # ---- self-check: id range + round-trip decode ----
    print("\nself-check:")
    for n in SPLITS:
        s = np.memmap(out_dir / f"bpe_{n}.bin", dtype=np.uint16, mode="r")
        mx, mn = int(s.max()), int(s.min())
        ok = mx < real_vocab
        print(f"  {n:5}: length {len(s):>13,} | id range [{mn}, {mx}] | vocab {real_vocab} "
              f"-> {'OK' if ok else '!! out of range'}")

    stream = np.memmap(out_dir / "bpe_train.bin", dtype=np.uint16, mode="r")
    mid = len(stream) // 2
    seg = stream[mid:mid + 120].tolist()
    text = tok.decode(seg)
    print(f"\nround-trip decode (120 tokens from the middle of the training stream):\n"
          f"  {text.replace(chr(10), ' / ')[:300]}")

    n = len(stream)
    for T in (128, 192, 256):
        print(f"  T={T}: {n // (T * 32):,} steps per epoch (batch=32)")


if __name__ == "__main__":
    main()

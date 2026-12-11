"""Character-level data preparation: TinyStories raw text -> uint16 token stream.

Outputs (default in data/):
    ts_char_train.bin   training token stream (np.uint16)
    ts_char_valid.bin   validation token stream (np.uint16)
    ts_char_meta.json   vocabulary and special-token definitions

Stream format (important -- training relies on it):
    every story is encoded as  [<begin>] + story characters + [<|endoftext|>]
    and all stories are concatenated into one continuous token stream.

    Training then just cuts random windows of length T:
        x = stream[i : i+T]
        y = stream[i+1 : i+T+1]      # shifted by one

Vocabulary convention (the first three ids are reserved special tokens):
    0 = <begin>          start-of-story marker (prompt for generation)
    1 = <|endoftext|>    end-of-story marker (stop on generation)
    2 = <unk>            characters below the frequency threshold
    3.. = actual characters, ordered by code point

Usage:
    .venv/bin/python prepare_data.py                  # first 300 MB of training text
    .venv/bin/python prepare_data.py --max-mb 0       # full 2.2 GB
    .venv/bin/python prepare_data.py --min-count 100  # vocabulary threshold
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

EOS_STR = "<|endoftext|>"

BOS_ID = 0    # <begin>
EOS_ID = 1    # <|endoftext|>
UNK_ID = 2    # <unk>
N_SPECIAL = 3


# ----------------------------------------------------------------------------
# story splitting (streaming, so 2.2 GB never has to fit in memory)
# ----------------------------------------------------------------------------
def iter_stories(path: Path, max_bytes: int = 0):
    """Yield stories split on <|endoftext|>. max_bytes > 0 reads only a prefix."""
    with open(path, encoding="utf-8") as f:
        tail = ""
        read = 0
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            read += len(chunk)
            parts = (tail + chunk).split(EOS_STR)
            tail = parts.pop()  # the tail may end mid-marker; keep it for the next round
            for p in parts:
                yield p
            if max_bytes and read >= max_bytes:
                break
        if tail.strip():
            yield tail  # trailing fragment at EOF, kept as-is (no EOS appended)


# ----------------------------------------------------------------------------
# vocabulary
# ----------------------------------------------------------------------------
def build_vocab(path: Path, min_count: int, max_bytes: int) -> tuple[list[str], dict[str, int]]:
    """Count character frequencies over the story stream (not the markers); drop rare ones."""
    cnt: Counter[str] = Counter()
    for story in iter_stories(path, max_bytes):
        cnt.update(story)

    kept = sorted(c for c, n in cnt.items() if n >= min_count)
    dropped = {c: n for c, n in cnt.items() if n < min_count}
    return kept, dropped


def make_encoder(chars: list[str]) -> tuple[np.ndarray, dict[str, int], int]:
    """Build a code-point -> id lookup table for vectorised encoding.

    The LUT defaults to UNK_ID; only characters in the vocabulary map elsewhere.
    """
    stoi = {c: i for i, c in enumerate(chars, start=N_SPECIAL)}
    vocab_size = len(chars) + N_SPECIAL

    max_ord = max(ord(c) for c in chars) if chars else 0
    lut = np.full(max_ord + 1, UNK_ID, dtype=np.uint16)
    for c, i in stoi.items():
        lut[ord(c)] = i
    return lut, stoi, vocab_size


def encode_text(text: str, lut: np.ndarray) -> np.ndarray:
    """Encode text to ids; out-of-vocabulary characters map to <unk>.

    utf-32-le lets the string be viewed as an array of code points and looked up
    in one go -- two orders of magnitude faster than a per-character loop.
    """
    if not text:
        return np.empty(0, dtype=np.uint16)
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    out = np.full(codes.shape, UNK_ID, dtype=np.uint16)
    inside = codes < len(lut)
    out[inside] = lut[codes[inside]]
    return out


# ----------------------------------------------------------------------------
# encode to .bin
# ----------------------------------------------------------------------------
def prepare(src: Path, dst: Path, lut: np.ndarray, max_bytes: int) -> dict:
    """Encode the story stream and write it out in chunks to bound peak memory."""
    buf: list[np.ndarray] = []
    buf_len = 0
    total = n_stories = n_unk = 0
    flush_at = 1 << 26  # flush every ~64 M tokens

    t0 = time.perf_counter()
    with open(dst, "wb") as out:
        for story in iter_stories(src, max_bytes):
            story = story.strip()
            if not story:
                continue
            ids = encode_text(story, lut)
            n_unk += int((ids == UNK_ID).sum())

            piece = np.empty(len(ids) + 2, dtype=np.uint16)
            piece[0] = BOS_ID
            piece[1:-1] = ids
            piece[-1] = EOS_ID

            buf.append(piece)
            buf_len += len(piece)
            total += len(piece)
            n_stories += 1
            if buf_len >= flush_at:
                np.concatenate(buf).tofile(out)
                buf, buf_len = [], 0
        if buf:
            np.concatenate(buf).tofile(out)

    dt = time.perf_counter() - t0
    return {
        "file": dst.name,
        "tokens": int(total),
        "stories": n_stories,
        "unk_tokens": n_unk,
        "bytes": dst.stat().st_size,
        "seconds": round(dt, 1),
        "tokens_per_sec": int(total / dt) if dt else 0,
    }


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="character-level token stream generation")
    ap.add_argument("--train", default="data/TinyStoriesV2-train.txt")
    ap.add_argument("--valid", default="data/TinyStoriesV2-valid.txt")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--prefix", default="ts_char")
    ap.add_argument("--max-mb", type=int, default=300,
                    help="how many MB of training text to use (0 = everything); "
                         "the validation set is never truncated")
    ap.add_argument("--min-count", type=int, default=100,
                    help="a character must occur at least this often to enter the vocabulary")
    args = ap.parse_args()

    train_path, valid_path = Path(args.train), Path(args.valid)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = args.max_mb * 1024 * 1024

    print(f"scanning {train_path.name} to build the vocabulary (min-count={args.min_count})...")
    chars, dropped = build_vocab(train_path, args.min_count, max_bytes)
    lut, stoi, vocab_size = make_encoder(chars)

    print(f"  characters kept: {len(chars)}  (+3 special tokens) -> vocab_size = {vocab_size}")
    print(f"  dropped rare characters: {len(dropped)} distinct, "
          f"{sum(dropped.values()):,} occurrences -> all become <unk>")
    if dropped:
        demo = sorted(dropped.items(), key=lambda x: -x[1])[:8]
        print("    e.g. " + ", ".join(f"{repr(c)}×{n}" for c, n in demo))
    print(f"  kept characters: {''.join(chars)[:70]!r}")

    print(f"\nencoding the training set ({'all' if not max_bytes else f'first {args.max_mb} MB'})...")
    tr = prepare(train_path, out_dir / f"{args.prefix}_train.bin", lut, max_bytes)
    print(f"  {tr['tokens']:,} tokens | {tr['stories']:,} stories | "
          f"{tr['bytes']/1e6:.0f} MB | {tr['seconds']}s | <unk> {tr['unk_tokens']:,} "
          f"({tr['unk_tokens']/tr['tokens']*100:.4f}%)")

    print("encoding the validation set...")
    va = prepare(valid_path, out_dir / f"{args.prefix}_valid.bin", lut, 0)
    print(f"  {va['tokens']:,} tokens | {va['stories']:,} stories | {va['bytes']/1e6:.0f} MB")

    meta = {
        "format": "uint16 token stream; story = [<begin>] + chars + [<|endoftext|>]",
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "special_tokens": {"<begin>": BOS_ID, "<|endoftext|>": EOS_ID, "<unk>": UNK_ID},
        "chars": chars,
        "stoi": stoi,
        "train": tr,
        "valid": va,
        "min_count": args.min_count,
        "max_mb": args.max_mb,
    }
    meta_path = out_dir / f"{args.prefix}_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nvocabulary and statistics written to {meta_path}")

    # ---- self-check: id range must be legal ----
    print("\nself-check:")
    for split in ("train", "valid"):
        s = np.memmap(out_dir / f"{args.prefix}_{split}.bin", dtype=np.uint16, mode="r")
        mx = int(s.max())
        ok = mx < vocab_size
        print(f"  {split}: length {len(s):,} | max id {mx} | vocab_size {vocab_size} "
              f"-> {'OK' if ok else '!! out of range'}")

    # ---- round-trip check ----
    itos = {BOS_ID: "<begin>", EOS_ID: "<|endoftext|>", UNK_ID: "<unk>"}
    itos.update({i: c for c, i in stoi.items()})
    stream = np.memmap(out_dir / f"{args.prefix}_train.bin", dtype=np.uint16, mode="r")
    mid = len(stream) // 2
    text = "".join(itos.get(int(t), "?") for t in stream[mid:mid + 220])
    print("\nround-trip check (220 tokens from the middle of the training stream):")
    print("  " + text.replace("\n", "\\n")[:210])

    n = len(stream)
    print(f"\nwindows available: T=256 -> {n//256:,} | with batch=32 that is "
          f"~{n//(256*32):,} steps per epoch")


if __name__ == "__main__":
    main()

"""Streamlit demo for tiny-decoder (runs on Streamlit Community Cloud, free tier).

The checkpoint is not stored in git; it is downloaded once from the GitHub
release at startup (33 MB) and cached for the lifetime of the session.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from tokenizers import Tokenizer

from model import GPT, generate

CKPT_URL = "https://github.com/yankai-wu-lmu/tiny-decoder/releases/download/v1.0/best.pt"
CKPT_SHA = "4e800e52379d897739c3c9060d8d976e240f5419438c577a47d250fb23962148"
BOS_ID = 0
CACHE = Path("/tmp/tiny-decoder")


@st.cache_resource(show_spinner="loading the model (33 MB) …")
def load_model():
    CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / "best.pt"
    if not ckpt.exists():
        urllib.request.urlretrieve(CKPT_URL, ckpt)
    got = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if got != CKPT_SHA:
        raise RuntimeError(f"checkpoint hash mismatch: {got}")

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = GPT(**ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file("data/bpe8k.json")
    return model, tok, ck.get("val_loss"), ck.get("step")


st.set_page_config(page_title="tiny-decoder", page_icon="📖", layout="centered")
st.title("tiny-decoder")
st.caption(
    "A decoder-only Transformer (8.56 M parameters) written from scratch in PyTorch "
    "and trained on TinyStories. It writes short children's stories in English."
)

try:
    model, tok, val_loss, step = load_model()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the model: {type(e).__name__}: {e}")
    st.stop()

st.markdown(
    f"**8.56 M parameters** · validation loss **{val_loss:.3f}** "
    f"(ppl {2.718281828 ** val_loss:.1f}) · checkpoint step {step:,} · runs on CPU"
)

with st.sidebar:
    st.header("settings")
    temperature = st.slider("temperature", 0.4, 1.2, 0.8, 0.05,
                            help="0.6 = safe and repetitive, 1.1 = wild")
    length = st.slider("length (tokens)", 80, 400, 220, 20)
    seed = st.number_input("seed (0 = random)", value=0, step=1)

if st.button("Write a story", type="primary"):
    if seed:
        torch.manual_seed(int(seed))
    idx = torch.full((1, 1), BOS_ID, dtype=torch.long)
    with st.spinner("generating …"):
        out = generate(model, idx, int(length), temperature=float(temperature),
                       top_k=50, device_type="cpu")
    text = tok.decode(out[0, 1:].tolist(), skip_special_tokens=True).strip()
    st.write(text)

st.divider()
st.caption(
    "Source: [github.com/yankai-wu-lmu/tiny-decoder](https://github.com/yankai-wu-lmu/tiny-decoder) · "
    "MIT licence · no pretrained weights were used. "
    "Limitations: 3 layers, 0.38 epoch of TinyStories, English only."
)

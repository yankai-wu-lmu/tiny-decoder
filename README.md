# tiny-decoder

A decoder-only Transformer language model written from scratch in PyTorch and
trained end to end on a laptop. No `transformers`, no pretrained weights, no
training framework — just the architecture, a tokenizer, a training loop and a
small web demo.

Trained on [TinyStoriesV2](https://huggingface.co/datasets/roneneldan/TinyStories)
with a self-trained 8k BPE vocabulary, on an Apple M5 (MPS, bf16) in under an hour.

## Results

| | |
|---|---|
| Validation loss | **1.555** (perplexity **4.7**) |
| Parameters | **8,563,584** (~8.56 M; vocab 8192, weight tying) |
| Training | 20,000 steps · batch 32 · context 256 → **≈164 M tokens** (≈0.38 epoch) |
| Throughput | ≈46 k tokens/s (forward + backward + optimizer step) |
| Wall clock | **58.6 min** on Apple M5, 10-core GPU, 32 GB unified memory |
| Tokenizer | self-trained BPE, 8192-entry vocabulary, 4.13 chars/token, never OOV |

![loss](docs/loss.png)

The curve flattens around step 12k: 1.672 at step 12,000 → **1.555** at step
19,999, i.e. ~0.12 nats over the last 8k steps. No overfitting is visible — the
run stopped at 0.38 epoch, so more data would have helped more than more steps.

### Sample output

Prompt: `<begin>` (i.e. unconditional generation, temperature 0.8, top-k 50)

```
Tom and Lily are friends. They like to play in the park. One day, they see a
big tree with a hole in it. They think it is a good place to hide. "Let's go
inside the hole," Tom says. "Maybe there is something fun inside."
```

Grammatical, coherent over several sentences, consistent entities. Logic and
world knowledge are those of a 5-minute training run on children's stories —
which is exactly the point of the exercise.

## Architecture

| Component | Choice |
|---|---|
| Blocks | 3 × (Pre-LN attention + Pre-LN MLP), GELU, expansion 4× |
| Width / heads | d_model 384, 6 heads, d_head 64 |
| Positions | learned embedding (not RoPE) |
| Attention | `F.scaled_dot_product_attention(..., is_causal=True)` |
| Output | weight-tied with the token embedding |
| Init | N(0, 0.02), residual projections scaled by 1/√(2·n_layer) |
| Dropout | 0.0 (underfitting regime, not overfitting) |

The implementation is deliberately explicit: attention is computed on
`(B, H, T, d_head)` tensors with a single fused `qkv` projection, and the
causal mask is delegated to PyTorch's fused kernel instead of materialising a
T×T matrix.

## Repository layout

```
model.py          GPT, CausalSelfAttention, Dense/Random Synthesizer, sampling
train.py          training loop: cosine schedule, warmup, bf16 autocast, eval
sample.py         load a checkpoint, generate text
prepare_bpe.py    train the 8k BPE tokenizer, encode the corpus to uint16
prepare_data.py   alternative char-level pipeline (kept for comparison)
ablation.py       same-seed comparison: sdpa / Dense / Random Synthesizer
app.py            stdlib-HTTP dashboard for interactive generation (CPU)
test_attention.py numerical parity check against PyTorch's reference
SETUP.md          hardware/software requirements, full hyperparameters, FAQ

ablation/         the full ablation: 4 tasks, 3 widths, 3 seeds
  synth_bench.py     synthetic task definitions + evaluation protocol
  run_matrix.py      main matrix (resumable)
  scale_test.py      width sweep
  story_bench.py     TinyStories comparison
  make_report.py     rebuild the tables from the raw JSONL/JSON
  results/           runs.jsonl (69 runs), summary.csv
```

## Try it without training

The trained checkpoint (33 MB, val loss 1.555) is attached to the
[v1.0 release](https://github.com/yankai-wu-lmu/tiny-decoder/releases/tag/v1.0),
so you can generate stories without reproducing the training run.

**macOS** — double-click `start.command` in Finder. On the very first run it
creates a virtual environment, installs the dependencies, downloads the
checkpoint and opens the dashboard. Every later run skips straight to the
dashboard.

**Linux** — `./start.sh`
**Windows** — double-click `start.bat`

All three scripts do the same thing; the only requirement is Python 3.10+.
The dashboard runs at <http://127.0.0.1:8765> and generates on CPU, so it works
without an Apple GPU.

> First run needs ~2 GB of Python wheels (PyTorch) and a 33 MB checkpoint.
> `start.command` / `start.bat` may need a right-click → "Open" the first time,
> because macOS/Windows quarantine freshly downloaded scripts.

## Quickstart (train it yourself)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. tokenizer + token stream (needs the raw TinyStoriesV2 text in data/)
python prepare_bpe.py

# 2. train (~1 h on an M-series laptop)
python train.py --d 384 --n-head 6 --n-layer 3 --block-size 256 \
                --batch-size 32 --max-steps 20000

# 3. generate
python sample.py --prompt "Once upon a time" --tokens 200

# 4. optional: interactive dashboard
python app.py          # http://127.0.0.1:8765

# 5. numerical check of the attention implementation
pytest test_attention.py -v

# 6. held-out test perplexity of a checkpoint
python eval_test.py
```

## Attention ablation: attention vs. Synthesizer

`model.py` exposes `--attn {sdpa,dense_synth,random_synth}`: the same decoder with
the token-to-token interaction replaced by a Dense or Random Synthesizer
(Tay et al., 2021). The full experiment — four tasks, three widths, three seeds,
and a control for parameter count — is in
**[docs/ablation.md](docs/ablation.md)**.

![ablation](docs/ablation_main.png)

Headline result: **what breaks is the ability to address, not the ability to
aggregate.**

| task | standard | Random Synth. | gap scales away? |
|---|---|---|---|
| majority (aggregate) | 100 % | 100 % | — (no gap) |
| contains (scalar matching) | 100 % | 66 % → 99.9 % (d=128 → 512) | **yes**, a capacity issue |
| induction (exact addressing) | 96 % → 98 % | 77 % → 85 % | **no**, plateaus at ~12 pp |
| TinyStories (val loss) | 1.724 | 2.099 | — (0.375 nats, ppl 5.6 vs 8.2) |

The most useful observation is not the mean but the spread: on `contains` (d=128)
the Dense Synthesizer's five seeds are 100 / 100 / 66 / 100 / 53 %, i.e. bimodal —
it either learns or stalls near chance. A single run would have "proven" either
conclusion.

## Engineering notes

- **fp16 diverges, bf16 does not.** Pure fp16 produced NaN loss within a few
  hundred steps on MPS; bf16 matched fp32 exactly and was ~1.8× faster.
- **`scaled_dot_product_attention` with `is_causal=True`** avoids both the
  T×T mask allocation and the dtype pitfalls of hand-built masks.
- **The token stream is a `uint16` memmap** (~860 MB for the training split).
  Cast to `int64` only when feeding `nn.Embedding`; `x` and `y` must be sliced
  from the same stream with `y = stream[i+1 : i+1+T]`.
- **Measured MPS throughput** (bf16, forward+backward): 3.2 M params ≈47 k tok/s,
  11 M ≈18 k tok/s, 26 M ≈9.3 k tok/s, 86 M ≈3 k tok/s. Time, not memory, is
  the constraint on this hardware.

## Limitations

- 3 layers and 0.38 epoch: this is a study of the pipeline, not a capable LM.
- English only, children's-story domain, no instruction tuning.
- No KV cache — generation recomputes the prefix each step (fast enough at this
  size, would be the first thing to fix for longer contexts).

## AI disclosure

The architecture follows the original GPT paper and is informed by Karpathy's
nanoGPT; the implementation, the data pipeline, the training runs and the
analysis are my own. Language-model assistance was used for code review and
documentation.

## License

MIT — see [LICENSE](LICENSE).

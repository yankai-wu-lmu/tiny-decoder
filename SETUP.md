# Setup & reproduction notes

A decoder-only Transformer trained **from scratch** (no pretrained weights) on
TinyStories. Vocabulary, data pipeline, training loop and sampler are all in this
repository; the only external input is the raw text corpus.

| | |
|---|---|
| Parameters | 8.56 M |
| Vocabulary | self-trained 8k BPE (ByteLevel) |
| Context | 256 tokens |
| Training | 20,000 steps / 164 M tokens |
| **Validation loss** | **1.555 nats (ppl 4.7)** |
| Runtime | 58.6 min on an Apple M5 (on battery); ~40 min plugged in |

---

## 1. Hardware

| | Requirement | Notes |
|---|---|---|
| Recommended | Apple Silicon (M1 or newer) | Metal / MPS backend |
| Minimum | any x86 CPU | works, 3–5× slower; ~3 h training |
| Memory | ≥ 16 GB (32 GB recommended) | token stream ≈ 1.0 GB resident, model < 1 GB |
| Disk | ≥ 10 GB free | data 3.8 GB + venv 0.7 GB + checkpoint 0.1 GB |

The MPS allocator can address about 84 % of physical memory (26.8 GB of 32 GB
measured). This model needs roughly 2 GB, so memory is never the bottleneck.

To run on CUDA: change the device selection in `train.py` to
`torch.device("cuda")` and pass `device_type="cuda"` to `generate()`. Nothing
else changes.

---

## 2. Software

- Python 3.10+ (tested on 3.12.16)
- macOS 13+ or Linux (Windows untested)
- Four direct dependencies:

```bash
pip install -r requirements.txt
# torch==2.15.0  numpy==2.5.5  tokenizers==0.23.3  tiktoken==0.14.0
```

The full transitive set (28 packages with pinned versions) is in
`requirements.lock`.

Verify the environment:

```bash
python check_env.py
```

Expected: `mps avail : True` plus one line with the measured bf16 matmul TFLOPS.

Optional environment variables:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1   # fall back to CPU for missing MPS kernels
export TIKTOKEN_CACHE_DIR="$PWD/.cache/tiktoken"   # char-level pipeline only
```

---

## 3. Data

### 3.1 Download TinyStories V2

```bash
mkdir -p data
curl -sSL -C - -o data/TinyStoriesV2-train.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
curl -sSL -C - -o data/TinyStoriesV2-valid.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
```

Check the byte counts (`ls -l data/`):

| File | Bytes |
|---|---|
| `TinyStoriesV2-train.txt` | 2,227,753,162 |
| `TinyStoriesV2-valid.txt` | 22,502,601 |

The dataset was published by Ronen Eldan and Yuanzhi Li; check its licence
before use.

### 3.2 Train the BPE tokenizer and encode the corpus

```bash
python prepare_bpe.py
```

Outputs in `data/`:

| File | Size | Contents |
|---|---|---|
| `bpe8k.json` | — | 8192-entry vocabulary (including 3 special tokens) |
| `bpe_train.bin` | 822 MB | 430,880,856 tokens / 2,173,223 stories |
| `bpe_val.bin` | 103 MB | 53,867,253 tokens / 271,293 stories |
| `bpe_test.bin` | 103 MB | 54,189,818 tokens / 272,979 stories |
| `bpe_meta.json` | — | statistics |

Runtime: ~6 s to train the vocabulary, ~115 s to encode everything
(≈4.7 M tokens/s).

**Splitting is done per story, not per token** — a random 80/10/10 split with
`seed=1234`. Cutting at a token offset would place the boundary in the middle of
a story and leak validation text into training.

**Format**: a flat `uint16` array; stories are concatenated, each one stored as
`[<begin>] + bpe ids + [<|endoftext|>]`.

Special tokens: `<begin>=0`, `<|endoftext|>=1`, `<unk>=2` (ByteLevel never
produces `<unk>`).

### 3.3 (Optional) character-level variant

```bash
python prepare_data.py      # produces data/ts_char_*.bin for comparison
```

---

## 4. Model and hyperparameters

```python
GPT(
    vocab_size = 8192,      # self-trained BPE
    d          = 384,       # hidden size
    n_head     = 6,         # heads; d_head = 384/6 = 64
    n_layer    = 3,         # blocks
    block_size = 256,       # context length
    dropout    = 0.0,       # large data, no overfitting yet
    attn_type  = "sdpa",    # sdpa / dense_synth / random_synth
)
```

### Structural details

- **Pre-LN**: `h = h + attn(ln1(h))`, `h = h + mlp(ln2(h))`, then `ln_f`.
- **Both sub-layers have a residual path** — omitting one breaks the gradient path.
- **Attention**: `softmax(QKᵀ/√d_head + M) V` with `M` an upper-triangular
  `-inf` mask, implemented as `F.scaled_dot_product_attention(is_causal=True)`.
- **FFN**: `d → 4d → d`, GELU.
- **Output**: `lm_head` weight-tied with `tok_emb`.
- **Init**: `normal(0, 0.02)`; residual projections additionally scaled by `1/√(2L)`.

### Parameter breakdown

The table separates the closed-form estimate (what the architectural formulas
give) from the exact count that `model.num_params()` prints.

| Part | Exact calculation | Parameters |
|---|---|---|
| Attention per block | `4d²` (qkv 3d² + out-proj d², no biases) | 589,824 |
| FFN per block | `8d² + 5d` (two matrices plus the two biases) | 1,181,568 |
| LayerNorms per block | `2 × 2d` (ln1 + ln2, weight and bias) | 1,536 |
| **per block** | | **1,772,928** |
| × 3 blocks | | 5,318,784 |
| Token embedding (tied with `lm_head`) | `V·d` | 3,145,728 |
| Position embedding | `T·d` | 98,304 |
| Final LayerNorm | `2d` | 768 |
| **Total** | | **8,563,584** |

The commonly quoted shortcut `12·L·d² + V·d + T·d` gives 8,552,448 — it ignores
the FFN biases and all LayerNorm parameters, i.e. it is 11,136 parameters
(0.13 %) low. Both numbers round to 8.56 M, which is what the training log
prints. Without weight tying the model would have 11,709,312 parameters
(+3.15 M for the untied output projection).

---

## 5. Training

```bash
python train.py
```

| Argument | Value | Note |
|---|---|---|
| `batch_size` | 32 | sequences per step |
| `block_size` | 256 | context length |
| tokens per step | 8,192 | 32 × 256 |
| `max_steps` | 20,000 | ≈164 M tokens |
| `lr` | 1e-3 | peak learning rate |
| `min_lr` | 1e-4 | end of cosine decay |
| `warmup` | 200 | linear warmup steps |
| schedule | cosine | after warmup |
| optimiser | AdamW | `betas=(0.9, 0.95)` |
| `weight_decay` | 0.1 | applied to tensors with ndim ≥ 2 only |
| `grad_clip` | 1.0 | gradient-norm clipping |
| precision | **bf16 autocast** | fp16 diverges to NaN |
| `eval_interval` | 500 | validation every 500 steps |
| `eval_groups` | 32 | fixed batches = 262 k tokens |
| `log_interval` | 50 | |
| `seed` | 1234 | |

### Why these settings

- **bf16, not fp16.** Pure fp16 produced NaN within a few hundred steps (no loss
  scaling); bf16 matches fp32 loss exactly and is ≈1.8× faster than fp32.
- **Fixed validation batches.** The `eval_groups` indices are drawn once at the
  start and reused, so run-to-run noise cannot masquerade as progress.
- **Cosine with warmup.** Warmup protects the initialisation from large early
  steps; cosine does the fine-tuning at the end.

---

## 6. Expected training trajectory

| step | val loss | ppl |
|---|---|---|
| 0 | 9.016 | 8231.8 |
| 500 | 2.723 | 15.2 |
| 1,000 | 2.366 | 10.7 |
| 3,000 | 2.008 | 7.5 |
| 5,000 | 1.881 | 6.6 |
| 10,000 | 1.720 | 5.6 |
| 15,000 | 1.608 | 5.0 |
| **19,999** | **1.555** | **4.7** |

Baselines measured on a 20 M-token slice of the validation set:

| Model | val loss | ppl |
|---|---|---|
| uniform | 9.011 | 8192 |
| unigram | 5.840 | 344 |
| bigram | 3.713 | 41 |
| **this model** | **1.555** | **4.7** |

If your curve is still above 3.7 nats at step 3,000, the attention is not
working correctly — run the overfitting self-check below before anything else.

---

## 7. Sanity checks

### Overfitting check (do this first)

```bash
python train.py --overfit
```

Trains on a single fixed batch for 300 steps. **Loss must fall from ~9.0 to
below 0.01.** If it does not, the usual causes are:

1. the causal mask is inverted (the model sees the future),
2. the target shift is wrong (`y` not shifted by one),
3. a shape or loss bug.

### Causality check

```bash
python model.py
```

Prints parameter count (expect 8.55 M), logits shape, and verifies that changing
the last token does not change any earlier output (difference must be exactly 0).

---

## 8. Generation

### Command line

```bash
python sample.py                        # three samples from checkpoints/best.pt
python sample.py --temperature 0.7 --top-k 40 -n 5
```

### Web dashboard

```bash
python app.py
# open http://127.0.0.1:8765
```

Shows training progress (reads `train.log`) and generates stories on demand.
Generation runs on **CPU** so it does not compete with training for the GPU; each
generation is appended to `stories.jsonl`.

### Sampling temperature

| Temperature | Effect |
|---|---|
| 0.5–0.7 | nearly always starts with "Once upon a time"; stable but repetitive |
| 0.8 | balanced (recommended) |
| 1.0–1.1 | clearly more diverse, occasional broken sentence |
| > 1.2 | grammar starts to fall apart |

Temperature does not reorder tokens, only how much probability mass leaks into
the tail: `p ∝ exp(z/T)`. Measured probability of starting with "Once": 98.4 % at
T=0.4, 55.4 % at T=1.2.

---

## 9. FAQ

**Loss becomes NaN** — you are using fp16. Switch to
`torch.autocast(device_type="mps", dtype=torch.bfloat16)`.

**`not implemented for 'MPS'`** — `export PYTORCH_ENABLE_MPS_FALLBACK=1`; that
operator falls back to CPU.

**Can training be resumed?** Not currently. The checkpoint stores only weights
(33 MB); no optimiser state, and `train.py` has no `--resume`. Resuming would
require `optimizer.state_dict()` plus the step counter (≈100 MB).

**Bigger model?** Change `--n-layer` / `--d`. Measured M5 throughput:

| Config | Parameters | Throughput |
|---|---|---|
| d=384 L=3 | 8.56 M | 38–58 k tok/s |
| d=384 L=6 | 13.9 M | ≈30 k tok/s |
| d=512 L=8 | 26.0 M | ≈9.3 k tok/s |

**Does the machine sleep during long runs?** `caffeinate -i` prevents idle
sleep but not lid-close sleep. Closing the lid freezes the process; it usually
continues after wake, but the MPS context can be lost.

**Is the checkpoint overwritten?** `best.pt` is rewritten whenever validation
loss improves; only the latest version is kept. Copy it if you want an archive.

---

## 10. File overview

| File | Purpose |
|---|---|
| `model.py` | model definition (attention / FFN / block / GPT) + sampling; includes the two Synthesizer variants |
| `train.py` | training loop, LR schedule, validation, sampling, checkpointing |
| `sample.py` | generate stories from a checkpoint |
| `app.py` | web dashboard + generator (stdlib HTTP server, CPU inference) |
| `prepare_bpe.py` | train the 8k BPE vocabulary and encode the corpus |
| `prepare_data.py` | character-level data pipeline (kept for comparison) |
| `ablation.py` | attention ablation (standard / Dense / Random Synthesizer) |
| `check_env.py` | environment self-check |
| `test_attention.py` | numerical parity against PyTorch's fused attention |
| `requirements.txt` | direct dependencies |
| `requirements.lock` | full dependency set (transitive versions) |

---

## 11. Shortest reproduction path

```bash
# 1. environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check_env.py

# 2. data (~2.3 GB download + ~2 min processing)
mkdir -p data
curl -sSL -C - -o data/TinyStoriesV2-train.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
curl -sSL -C - -o data/TinyStoriesV2-valid.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
python prepare_bpe.py

# 3. self-checks (both must pass)
python model.py
python train.py --overfit

# 4. training (40–60 min on an M5)
caffeinate -i python train.py --max-steps 20000

# 5. generation
python sample.py
python app.py        # or the dashboard
```

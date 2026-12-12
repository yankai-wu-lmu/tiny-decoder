# Attention vs. Synthesizer: a controlled ablation

Can a decoder do without token-to-token interaction? This experiment replaces the
attention weights in the same decoder with three alternatives and measures what
breaks — and what merely needs more capacity.

| variant | attention weights | depends on the input? |
|---|---|---|
| standard attention | `softmax(QKᵀ/√d_head + M)` | yes — every token pair interacts |
| Dense Synthesizer | `softmax(W₂·gelu(W₁x) + M)` | yes, but each token only sees itself |
| Random Synthesizer | `softmax(R + M)`, `R` learned | no |

All three use a causal mask and identical everything else (Pre-LN, FFN 4d, GELU,
tied embeddings, 3 layers, `n_head = d/64`).

**Training** — AdamW (β = 0.9/0.95, weight decay 0.01), lr 1e-3 with 100 warmup
steps then cosine decay to 1e-4, gradient clipping 1.0, batch 64, bf16 autocast
on Apple MPS.

**Evaluation** — every task has a fixed evaluation set (seed 12345, 4 batches ×
100 items) shared by all variants and seeds, so comparison noise is removed.
Loss is computed only at the answer position.

**Seeds** — each seed controls both weight initialisation and data order. `±` is
the sample standard deviation (ddof = 1).

> Every number in this document was produced by `make_report.py` from
> `results/runs.jsonl`, `scale_results.json` and `story_results.json`; nothing was
> transcribed by hand.

![main](ablation_main.png)

## Tasks

| task | sequence | what it tests | chance |
|---|---|---|---|
| TinyStories | real stories, next-token prediction | language modelling on real text | — |
| induction | `[BOS] + filler + key + key + [EOS]` | retrieve the earlier copy and predict its successor | 6.25 % |
| contains | `[BOS] + set + [Q] + q + answer` | is `q` in the set? (binary) | 50 % |
| majority | `[BOS] + tokens + [ANS] + answer` | which token occurs most often | 12.5 % |

For `induction`, the key length `L ∈ [8,16]` and the prefix length `F ∈ [0,8]` are
randomised per example: with a fixed `L` the two copies are always at the same
offset, and with a fixed `F` the first copy is always at the same absolute
position — either would let a purely position-based model cheat, and the task
would stop measuring content matching.

## Results

### induction — exact addressing

| config | standard attention | Dense | Random |
|---|---|---|---|
| d=128 · 1500 steps | 96.1 % ± 0.5 | 85.7 % ± 0.6 | 77.0 % ± 0.4 |
| d=256 · 3000 steps | 97.1 % ± 0.1 | 95.0 % ± 0.4 | 86.1 % ± 0.1 |
| d=512 · 3000 steps | 97.6 % ± 0.2 | 94.2 % ± 1.0 | 85.2 % ± 0.4 |

### contains — scalar matching

| config | standard attention | Dense | Random |
|---|---|---|---|
| d=128 · 3000 steps | 100.0 % ± 0.0 | 83.9 % ± 22.6 | 66.0 % ± 20.4 |
| d=256 · 3000 steps | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 |
| d=512 · 3000 steps | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 99.9 % ± 0.1 |

### majority — pure aggregation

| config | standard attention | Dense | Random |
|---|---|---|---|
| d=128 · 1500 steps | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 |

### length sweep (induction, d=128, 1500 steps)

| information to remember | seeds | standard | Dense | Random |
|---|---|---|---|---|
| L ∈ [4,6] (20 bit) | 1 | 98.7 % | 99.1 % | 96.9 % |
| L ∈ [8,16] (48 bit) | 5 | 96.1 % | 85.7 % | 77.0 % |
| L ∈ [20,28] (96 bit) | 1 | 92.8 % | 87.0 % | 64.8 % |

The middle row is the main configuration and reuses its five seeds; the other two
have a single seed each and only show a trend.

### TinyStories — real text (d=384, 6000 steps, 3 seeds)

| variant | validation loss | perplexity | individual runs |
|---|---|---|---|
| standard attention | 1.7238 ± 0.0038 | 5.61 | 1.7275 / 1.7240 / 1.7200 |
| Dense Synthesizer | 1.8808 ± 0.0023 | 6.56 | 1.8806 / 1.8786 / 1.8832 |
| Random Synthesizer | 2.0990 ± 0.0029 | 8.16 | 2.0956 / 2.1008 / 2.1005 |

Attention is 0.375 nats better than Random (perplexity 5.61 vs 8.16).

![stories](ablation_stories.png)

## Reading the scaling

Putting the same task at different widths side by side separates *capacity* from
*structural* limits:

| task | d=128 | d=256 | d=512 | trend |
|---|---|---|---|---|
| contains (scalar matching) | 100.0 / 66.0 | 100.0 / 100.0 | 100.0 / 99.9 | gap closes |
| induction (exact addressing) | 96.1 / 77.0 | 97.1 / 86.1 | 97.6 / 85.2 | gap narrows, then plateaus |

(cells: standard attention / Random.)

## Conclusion

What decides whether a Synthesizer can catch up is **not** whether the task is
sequential, but whether it needs *scalar matching* or *exact addressing*.

- **Pure aggregation** — all three are equivalent. Summing tokens and comparing
  magnitudes needs no pairwise interaction.
- **Scalar matching** — "is `q` in the set?" can be scored with a dot product
  between a running average and `q`. With enough width this is expressible, so the
  gap is a **capacity** issue.
- **Exact addressing** — "find the successor of the token that appeared earlier"
  cannot be recovered from a running average: the positional resolution lost in
  the average is not restored by more dimensions. The gap **does not vanish with
  capacity**.

A second, independent finding concerns **training reliability**: on `contains`
(d=128) the five Dense seeds are 100.0 / 100.0 / 66.0 / 100.0 / 53.2 % — a bimodal
distribution, either it learns or it stalls near chance, while standard attention
is at 100 % every time. **A single run would have supported the opposite
conclusion.**

## Limitations

1. Synthetic tasks are 3 layers, d = 128–512 (0.5 M – 9.5 M parameters); the
   conclusions should not be extrapolated to much larger models.
2. The story task has a single scale (d=384, 6000 steps) and no sweep.
3. The d=512 induction run for standard attention has only 2 seeds (97.8 / 97.5);
   everything else has 3.
4. Parameter counts are not strictly matched: Dense has more parameters at d=128,
   Random has 8–16 % fewer at every size. Part of Random's deficit may therefore be
   a parameter effect — but the gap does not shrink at d=512, so it is not the main
   cause.
5. Single hardware backend (Apple M5, MPS).
6. The seed controls initialisation and data order together; their contributions
   are not separated.
7. An earlier `bag` task (find the duplicated token) was too hard and was dropped:
   all three variants stayed at chance.

## Reproducing

```bash
# synthetic task matrix -> results/runs.jsonl
python ablation/run_matrix.py

# d=512 scaling -> scale_results.json
python ablation/scale_test.py --d 512 --steps 3000 --seeds 3 \
    --tasks induction --variants dense_synth,random_synth

# TinyStories -> story_results.json
python ablation/story_bench.py --steps 6000 --seeds 3

# regenerate this document and results/summary.csv
python ablation/make_report.py
```

Raw data: `ablation/results/runs.jsonl`, `ablation/results/summary.csv`,
`ablation/scale_results.json`, `ablation/story_results.json`.
Only `numpy`, `torch` and `tokenizers` are needed to rebuild the tables; no GPU
and no training data required.

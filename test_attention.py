"""Numerical parity check for the hand-written causal attention.

A language model can train and still be subtly wrong — reversed mask, missing
1/sqrt(d_head) scaling, wrong head reshaping. Comparing against PyTorch's fused
reference (F.scaled_dot_product_attention) catches that class of bug in under a
second, without needing a single training step.

Run:
    pytest test_attention.py -v
    python test_attention.py          # prints the error report for the README
"""

import math

import pytest
import torch
import torch.nn.functional as F

from model import CausalSelfAttention

D_MODEL = 384
N_HEAD = 6
BLOCK = 32
BATCH = 2
TOL = 1e-5


def reference(attn: CausalSelfAttention, x: torch.Tensor) -> torch.Tensor:
    """Same computation as CausalSelfAttention.forward, but written out by hand."""
    b, t, c = x.shape
    q, k, v = attn.qkv(x).split(c, dim=-1)

    def heads(z):
        return z.view(b, t, attn.n_head, attn.d_head).transpose(1, 2)

    q, k, v = heads(q), heads(k), heads(v)

    # Explicit mask instead of relying on the fused kernel.
    scores = (q @ k.transpose(-2, -1)) * attn.scale
    mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)
    weights = torch.softmax(scores + mask, dim=-1)
    y = weights @ v

    y = y.transpose(1, 2).contiguous().view(b, t, c)
    return attn.proj(y)


@pytest.mark.parametrize("t", [1, 8, BLOCK])
def test_matches_manual_implementation(t):
    torch.manual_seed(0)
    attn = CausalSelfAttention(D_MODEL, N_HEAD).eval()
    x = torch.randn(BATCH, t, D_MODEL)

    with torch.no_grad():
        got = attn(x)
        want = reference(attn, x)

    max_abs = (got - want).abs().max().item()
    print(f"T={t:>3}  max |Δ| = {max_abs:.3e}")
    assert max_abs < TOL, f"attention deviates by {max_abs:.3e} at T={t}"


def test_fused_reference_agrees():
    """Cross-check the hand-written path against PyTorch's fused kernel."""
    torch.manual_seed(1)
    attn = CausalSelfAttention(D_MODEL, N_HEAD).eval()
    x = torch.randn(BATCH, BLOCK, D_MODEL)

    b, t, c = x.shape
    q, k, v = attn.qkv(x).split(c, dim=-1)
    shape = lambda z: z.view(b, t, attn.n_head, attn.d_head).transpose(1, 2)

    with torch.no_grad():
        fused = F.scaled_dot_product_attention(
            shape(q), shape(k), shape(v), is_causal=True, scale=attn.scale
        )
        fused = attn.proj(fused.transpose(1, 2).contiguous().view(b, t, c))
        manual = reference(attn, x)

    max_abs = (fused - manual).abs().max().item()
    print(f"fused vs manual: max |Δ| = {max_abs:.3e}")
    assert max_abs < 1e-4


def test_no_future_leak():
    """Changing the last token must not change any earlier output."""
    torch.manual_seed(2)
    attn = CausalSelfAttention(D_MODEL, N_HEAD).eval()
    x = torch.randn(1, BLOCK, D_MODEL)
    x2 = x.clone()
    x2[:, -1, :] += 5.0

    with torch.no_grad():
        a = attn(x)
        b = attn(x2)

    delta = (a[:, :-1] - b[:, :-1]).abs().max().item()
    print(f"causality: max |Δ| on past positions = {delta:.3e}")
    assert delta < 1e-6, "information from the future leaked into the past"


def test_scaling_factor_uses_head_dim():
    """1/sqrt(d_head), not 1/sqrt(d_model) — a silent but common mistake."""
    attn = CausalSelfAttention(D_MODEL, N_HEAD)
    expected = 1.0 / math.sqrt(D_MODEL // N_HEAD)
    assert abs(attn.scale - expected) < 1e-12


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = CausalSelfAttention(D_MODEL, N_HEAD).eval()
    x = torch.randn(BATCH, BLOCK, D_MODEL)
    with torch.no_grad():
        got, want = attn(x), reference(attn, x)
    print(f"d_model={D_MODEL} n_head={N_HEAD} d_head={D_MODEL // N_HEAD} T={BLOCK}")
    print(f"max |Δ| = {(got - want).abs().max().item():.3e}")

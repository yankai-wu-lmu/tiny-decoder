"""Decoder-only Transformer (Pre-LN).

Conventions
-----------
* Layout: **rows are tokens, columns are features**. x: (B, T, d)
* Every sub-layer maps (B, T, d) -> (B, T, d), so residuals add directly.
* Pre-LN:  h = h + attn(ln1(h))
           h = h + mlp (ln2(h))
           out = ln_f(h)
* Attention: softmax(Q Kᵀ / sqrt(d_head) + M) V, with M = -inf above the diagonal.

On the mask: we use F.scaled_dot_product_attention(is_causal=True), which builds
exactly that -inf upper-triangular mask internally. It is numerically equivalent
to writing it out by hand:

    M = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    attn = torch.softmax(Q @ K.transpose(-2, -1) * scale + M, dim=-1) @ V
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    x:  (B, T, d)
    ->  (B, T, d)   same shape as the input, so the residual adds directly
    """

    def __init__(self, d: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert d % n_head == 0, f"d({d}) must be divisible by n_head({n_head})"
        self.n_head = n_head
        self.d_head = d // n_head

        # one projection for q/k/v together -- equivalent to three Linear(d, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)   # attention output projection W_o
        self.dropout_p = dropout

        # scaling factor: 1/sqrt(d_head), not 1/sqrt(d)
        self.scale = 1.0 / math.sqrt(self.d_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=-1)          # each (B, T, d)

        # split heads: (B, T, d) -> (B, H, T, d_head)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        # internally: softmax(q kᵀ * scale + M) v, with M = -inf above the diagonal
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout_p if self.training else 0.0,
            scale=self.scale,
        )                                                # (B, H, T, d_head)

        # back to (B, T, d): transpose then contiguous before view
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class DenseSynthesizer(nn.Module):
    """Dense Synthesizer (Tay et al. 2020).

    Replaces softmax(QKᵀ/sqrt(d)) with softmax(W2 . gelu(W1 x)): every token
    computes its own row of T attention weights **independently**, without
    looking at any other token.

    Note: the causal mask must be applied by hand -- A is synthesised and does
    not carry the lower-triangular structure of QKᵀ.
    """

    def __init__(self, d: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.n_head = n_head
        self.d_head = d // n_head
        self.block_size = block_size

        self.value = nn.Linear(d, d, bias=False)     # replaces the V projection
        self.proj = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, d)
        self.w2 = nn.Linear(d, n_head * block_size, bias=False)
        self.drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), 1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        v = self.value(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)

        a = self.w2(F.gelu(self.w1(x)))                            # (B, T, H*T)
        a = a.view(B, T, self.n_head, self.block_size).permute(0, 2, 1, 3)  # (B,H,T,Tmax)
        a = a[:, :, :, :T]
        a = a.masked_fill(self.mask[:T, :T], float("-inf"))        # must hide the future
        a = self.drop(F.softmax(a, dim=-1))

        y = (a @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class RandomSynthesizer(nn.Module):
    """Random Synthesizer (Tay et al. 2020).

    A = softmax(R), where R is a learnable T x T matrix per head, independent of
    the input. What it can learn is a kernel that assigns attention by relative
    position -- convolution-like, with no content comparison.
    """

    def __init__(self, d: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.n_head = n_head
        self.d_head = d // n_head
        self.block_size = block_size

        self.value = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.r = nn.Parameter(torch.zeros(1, n_head, block_size, block_size))
        nn.init.normal_(self.r, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), 1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        v = self.value(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)

        a = self.r[:, :, :T, :T].masked_fill(self.mask[:T, :T], float("-inf"))
        a = self.drop(F.softmax(a, dim=-1))                        # (1,H,T,T) broadcast over batch

        y = (a @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


def build_attn(kind: str, d: int, n_head: int, block_size: int, dropout: float) -> nn.Module:
    if kind == "sdpa":
        return CausalSelfAttention(d, n_head, dropout)
    if kind == "dense_synth":
        return DenseSynthesizer(d, n_head, block_size, dropout)
    if kind == "random_synth":
        return RandomSynthesizer(d, n_head, block_size, dropout)
    raise ValueError(f"unknown attention type: {kind}")


class MLP(nn.Module):
    """Position-wise feed-forward network: d -> 4d -> d."""

    def __init__(self, d: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d)
        self.proj = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN block: two sub-layers, each with its own residual path."""

    def __init__(self, d: int, n_head: int, dropout: float = 0.0,
                 block_size: int = 256, attn_type: str = "sdpa"):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = build_attn(attn_type, d, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d: int = 384,
        n_head: int = 6,
        n_layer: int = 3,
        block_size: int = 256,
        dropout: float = 0.0,
        attn_type: str = "sdpa",
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size, d=d, n_head=n_head,
            n_layer=n_layer, block_size=block_size, dropout=dropout,
            attn_type=attn_type,
        )
        self.block_size = block_size

        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList([
            Block(d, n_head, dropout, block_size, attn_type) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)

        # 1) standard init
        self.apply(self._init_weights)
        # 2) residual-projection scaling: 2L residual writes accumulate variance
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        # 3) weight tying: input embedding and output projection share parameters
        self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) int64. Returns (logits, loss)."""
        B, T = idx.shape
        assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"

        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)        # (B, T, d)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)                            # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 50,
    eos_id: int | None = 1,
    device_type: str = "mps",
) -> torch.Tensor:
    """Autoregressive generation from idx. Recomputes the prefix each step
    (fast enough at this size; no KV cache)."""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]            # drop the left side past the context
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16,
                            enabled=device_type in ("mps", "cuda")):
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float() / max(temperature, 1e-6)

        if top_k is not None:
            k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)    # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)

        if eos_id is not None and bool((nxt == eos_id).all()):
            break
    return idx


if __name__ == "__main__":
    # self-check: shapes + parameter count + causality
    V, d, H, L, T = 8192, 384, 6, 3, 256
    m = GPT(V, d, H, L, T)
    print(f"parameters: {m.num_params()/1e6:.2f}M  (expected ~8.55M)")
    x = torch.randint(0, V, (2, T))
    logits, loss = m(x, x)
    print(f"logits: {tuple(logits.shape)}  (expected (2, {T}, {V}))")
    print(f"loss: {loss.item():.3f}  (random init should be near ln({V})={math.log(V):.3f})")

    # changing the last token must not affect any earlier position
    m.eval()
    with torch.no_grad():
        a = m(x)[0]
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % V
        b = m(x2)[0]
    diff = (a[:, :-1] - b[:, :-1]).abs().max().item()
    print(f"causality: max difference on earlier positions = {diff:.2e}  (expected 0)")

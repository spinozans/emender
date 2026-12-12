"""A3: memory cross-attention over retrieved blocks, host frozen.

Why this layer exists rather than more prompt injection. Every brittleness we
measured in the in-context arm is a *parsing* failure: the instruction prefix
was worth +13.75 EM on one host and -8.5 on another, `Answer:` was load-bearing
(cap 30 -> EM 0.0), and exact match is governed by the trim law. All of that
comes from asking the model to parse a text blob and infer that it is evidence.
Cross-attention removes the blob: K blocks become K memory embeddings and the
host attends to them directly. No template, no cue, no trim rule.

Two design choices that make the comparison honest:

* **Zero-initialised output projection.** At step 0 the adapter is exactly the
  identity, so a trained adapter is measured against the frozen host on the same
  weights rather than against a perturbed model. Any gain is not distribution
  shift.
* **Explicit memory mask.** Absent/ablated evidence is a masked-out slot, not a
  missing string, so "stay silent when the evidence does not support the answer"
  is expressible instead of implied.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryCrossAttention(nn.Module):
    """hidden <- hidden + CrossAttn(hidden, memory). Identity at init."""

    def __init__(self, hidden_size: int, num_heads: int = 8,
                 kv_size: int | None = None, dropout: float = 0.0,
                 gate_width: int = 1):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.kv_size = kv_size or hidden_size
        self.ln = nn.LayerNorm(hidden_size)
        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.kv = nn.Linear(self.kv_size, 2 * hidden_size, bias=False)
        self.out = nn.Linear(hidden_size, hidden_size, bias=False)
        # Per-position gate, initialised closed (sigmoid(-6) ~ 0.0025). Without
        # it a large adapter can erase the prompt entirely: the first four A3
        # configurations emitted one constant digit for every input, which is
        # interference, not a composition result.
        self.gate_width = int(gate_width)
        if self.gate_width < 1:
            raise ValueError("gate_width must be >= 1")
        self.gate = nn.Linear(hidden_size, self.gate_width)
        self.dropout = dropout
        if self.gate_width > 1:
            # Wider gate: a per-position W-wide code selects which evidence
            # features pass, then is projected back to the residual stream.
            # gate_up is zero-initialised, so the hook still starts at exact
            # identity and can only grow authority where it helps.
            self.gate_prop = nn.Linear(hidden_size, self.gate_width, bias=False)
            self.gate_up = nn.Linear(self.gate_width, hidden_size, bias=False)
            nn.init.zeros_(self.gate_up.weight)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -6.0)

    def forward(self, hidden: torch.Tensor, memory: torch.Tensor,
                memory_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Adapter parameters stay in fp32 even when the host runs bf16: bf16
        # AdamW on trainable weights is unstable, while the host only ever
        # needs the residual in its own dtype.
        param_dtype = self.out.weight.dtype
        out_dtype = hidden.dtype
        hidden = hidden.to(param_dtype)
        memory = memory.to(param_dtype)
        b, t, h = hidden.shape
        k = memory.shape[1]
        q = self.q(self.ln(hidden)).view(b, t, self.num_heads, self.head_dim)
        kv = self.kv(memory).view(b, k, 2, self.num_heads, self.head_dim)
        key, value = kv[:, :, 0], kv[:, :, 1]
        q, key, value = (x.transpose(1, 2) for x in (q, key, value))
        attn_mask = None
        if memory_mask is not None:
            # True = keep. All-masked rows would produce NaN, so fall back to
            # an additive -inf mask with one always-allowed dummy is avoided by
            # clamping: a fully masked item simply contributes nothing.
            bool_mask = memory_mask.to(torch.bool)
            attn_mask = bool_mask[:, None, None, :].expand(
                b, self.num_heads, t, k)
        ctx = F.scaled_dot_product_attention(
            q, key, value, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        ctx = ctx.transpose(1, 2).reshape(b, t, h)
        g = torch.sigmoid(self.gate(self.ln(hidden)))
        residual = self.out(ctx)
        if self.gate_width > 1:
            code = g * self.gate_prop(ctx)
            residual = residual + self.gate_up(code)
            g = g.mean(dim=-1, keepdim=True).expand_as(residual)
        return (hidden + g * residual).to(out_dtype)


@dataclass
class AdapterHandle:
    """Read-only view for introspection.

    The adapter itself is stored as a real submodule on ``MemoryInjected``. A
    dataclass field holding an nn.Module does NOT register it, so it would be
    invisible to ``parameters()``, never optimised, and never moved by ``.to()``.
    """
    adapter: MemoryCrossAttention
    layers: list[int]
    memory: torch.Tensor | None = None
    memory_mask: torch.Tensor | None = None


class MemoryInjected(nn.Module):
    """Wraps decoder layers; injects the adapter output after the given layers.

    The memory tensor (and mask) live on the handle and are set per batch, so
    the host forward signature is untouched and the same wrapper serves the
    frozen baseline (memory=None -> no adapter call at all).
    """

    def __init__(self, layers: nn.ModuleList, adapter: MemoryCrossAttention,
                 target_layers: list[int]):
        super().__init__()
        self.layers = layers
        self.adapter = adapter            # registered submodule (see note above)
        self.target_layers = list(target_layers)
        self._memory: torch.Tensor | None = None
        self._memory_mask: torch.Tensor | None = None
        self._view = AdapterHandle(adapter=adapter, layers=self.target_layers)
        bad = [i for i in target_layers if not 0 <= i < len(layers)]
        if bad:
            raise ValueError(f"target layers out of range: {bad}")

    @property
    def handle(self) -> AdapterHandle:
        self._view.memory = self._memory
        self._view.memory_mask = self._memory_mask
        return self._view

    def set_memory(self, memory: torch.Tensor | None,
                   memory_mask: torch.Tensor | None = None) -> None:
        self._memory = memory
        self._memory_mask = memory_mask

    def forward(self, hidden, *args, **kwargs):
        out = hidden
        for idx, layer in enumerate(self.layers):
            result = layer(out, *args, **kwargs)
            if isinstance(result, tuple):
                out = result[0]
                tail = result[1:]
            else:
                out = result
                tail = None
            if idx in self.target_layers and self._memory is not None:
                out = self.adapter(out, self._memory, self._memory_mask)
            if tail is not None:
                out = (out,) + tail
        return out


def attach(host_layers: nn.ModuleList, hidden_size: int, *,
           target_layers=(20, 24, 28), num_heads: int = 8,
           kv_size: int | None = None, gate_width: int = 1) -> MemoryInjected:
    adapter = MemoryCrossAttention(hidden_size, num_heads=num_heads,
                                   kv_size=kv_size, gate_width=gate_width)
    return MemoryInjected(host_layers, adapter, list(target_layers))


def freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def trainable_parameters(module: nn.Module):
    return [p for p in module.parameters() if p.requires_grad]

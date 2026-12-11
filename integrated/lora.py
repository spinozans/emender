"""lora.py -- a minimal LoRA (no peft in this box; written out, small, testable).

LoRALinear wraps a frozen base nn.Linear with a rank-r residual path
``y += dropout(x) @ A^T @ B^T * alpha/r``. A is Kaiming-initialized, B starts at
zero (the standard init: the adapter is a no-op at step 0). The adapter
parameters stay fp32 masters; the forward casts them to the activation dtype so
a bf16 host trains against fp32 adapters. `merge_into` folds the adapter into the
base weight (for the merged inference copy) and `unwrap` restores the base.
"""

from __future__ import annotations

import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
ALL_TARGETS = TARGETS + MLP_TARGETS


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features,
                                                dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r,
                                               dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dt = x.dtype
        a = self.drop(x) @ self.lora_A.to(dt).transpose(0, 1)
        return out + (a @ self.lora_B.to(dt).transpose(0, 1)) * self.scale

    def delta(self, dtype=torch.bfloat16) -> torch.Tensor:
        return (self.lora_B @ self.lora_A * self.scale).to(dtype)


def wrap(model: nn.Module, r: int, alpha: float, dropout: float,
         targets=TARGETS) -> list[LoRALinear]:
    """Wrap projections in `targets` across all layers.

    Attention targets live on `layer.self_attn`; MLP targets on `layer.mlp`, so
    a target name is looked up in both places. This is what lets the host itself
    be trained (--lora-targets all) instead of only bolting a residual on a
    frozen model.
    """
    wrapped = []
    for layer in model.model.layers:
        for holder_name in ("self_attn", "mlp"):
            holder = getattr(layer, holder_name, None)
            if holder is None:
                continue
            for name in targets:
                base = getattr(holder, name, None)
                if isinstance(base, nn.Linear):
                    mod = LoRALinear(base, r, alpha, dropout)
                    # NOTE: never store the parent module on the wrapper.
                    # nn.Module attribute assignment registers submodules, so a
                    # back-reference to the holder creates a cycle and any tree
                    # walk (transformers hooks, .to(), state_dict) recurses
                    # forever. Names only.
                    mod.target_name = name
                    setattr(holder, name, mod)
                    wrapped.append(mod)
    return wrapped


def unwrap(model: nn.Module, wrapped: list[LoRALinear]) -> None:
    """Restore every base linear in place (after merge_into)."""
    for m in wrapped:
        setattr(m.owner_attn, m.name, m.base)


def adapter_state(wrapped: list[LoRALinear]) -> dict:
    return {f"lora.{i}.{k}": v.detach().cpu().clone()
            for i, m in enumerate(wrapped)
            for k, v in (("A", m.lora_A), ("B", m.lora_B))}


def load_adapter_state(wrapped: list[LoRALinear], state: dict) -> None:
    for i, m in enumerate(wrapped):
        m.lora_A.data.copy_(state[f"lora.{i}.A"])
        m.lora_B.data.copy_(state[f"lora.{i}.B"])


def merge_into(wrapped: list[LoRALinear]) -> None:
    """Fold every adapter into its base weight in place (bf16 host weights)."""
    for m in wrapped:
        w = m.base.weight
        w.data += m.delta(w.dtype)

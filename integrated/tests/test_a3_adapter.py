"""A3 adapter contract tests (CPU, tiny stubs, no host weights)."""
from __future__ import annotations

import torch
import torch.nn as nn

from integrated.a3_memory_attention import (MemoryCrossAttention,
                                           MemoryInjected, attach, freeze,
                                           trainable_parameters)

H = 32
K = 3
T = 5
B = 2


def _mem():
    return torch.randn(B, K, H)


def test_zero_init_is_identity():
    """At step 0 the adapter must be exactly the frozen host."""
    torch.manual_seed(0)
    ad = MemoryCrossAttention(H, num_heads=4)
    h = torch.randn(B, T, H)
    out = ad(h, _mem())
    assert torch.equal(out, h), "zero-init output projection must be a no-op"


def test_memory_changes_output_once_trained():
    torch.manual_seed(0)
    ad = MemoryCrossAttention(H, num_heads=4)
    with torch.no_grad():
        ad.out.weight.normal_(0, 0.1)
    h = torch.randn(B, T, H)
    assert not torch.allclose(ad(h, _mem()), h)


def test_shapes_and_mask():
    ad = MemoryCrossAttention(H, num_heads=4)
    with torch.no_grad():
        ad.out.weight.uniform_(-0.1, 0.1)
    h = torch.randn(B, T, H)
    assert ad(h, _mem()).shape == h.shape
    mask = torch.tensor([[True, True, False], [True, False, False]])
    masked = ad(h, _mem(), mask)
    assert masked.shape == h.shape
    assert torch.isfinite(masked).all(), "masked memory must not produce NaN"


def test_only_adapter_is_trainable():
    layers = nn.ModuleList([nn.Linear(H, H) for _ in range(6)])
    wrapped = attach(layers, H, target_layers=(2, 4), num_heads=4)
    freeze(wrapped.layers)
    trainable = trainable_parameters(wrapped)
    assert trainable, "adapter must expose trainable parameters"
    # Every trainable tensor belongs to the adapter, not the host.
    adapter_ids = {id(p) for p in wrapped.adapter.parameters()}
    assert all(id(p) in adapter_ids for p in trainable)
    assert all(not p.requires_grad for p in wrapped.layers.parameters())


def test_frozen_baseline_bypasses_adapter_entirely():
    layers = nn.ModuleList([nn.Linear(H, H) for _ in range(4)])
    wrapped = attach(layers, H, target_layers=(2,), num_heads=4)
    with torch.no_grad():
        wrapped.adapter.out.weight.normal_(0, 0.5)
    x = torch.randn(B, T, H)
    wrapped.set_memory(_mem())
    with_memory = wrapped(x)
    wrapped.set_memory(None)
    without_memory = wrapped(x)
    assert with_memory.shape == without_memory.shape
    assert not torch.allclose(with_memory, without_memory)


def test_gradient_flows_to_adapter_only():
    layers = nn.ModuleList([nn.Linear(H, H) for _ in range(4)])
    wrapped = attach(layers, H, target_layers=(2,), num_heads=4)
    freeze(wrapped.layers)
    with torch.no_grad():
        wrapped.adapter.out.weight.normal_(0, 0.1)
    wrapped.set_memory(_mem())
    out = wrapped(torch.randn(B, T, H))
    out.pow(2).mean().backward()
    assert wrapped.adapter.out.weight.grad is not None
    assert wrapped.adapter.out.weight.grad.abs().sum() > 0
    assert all(l.weight.grad is None for l in wrapped.layers)


def test_bad_layer_index_refused():
    layers = nn.ModuleList([nn.Linear(H, H) for _ in range(3)])
    try:
        attach(layers, H, target_layers=(3,), num_heads=4)
    except ValueError as exc:
        assert "out of range" in str(exc)
    else:
        raise AssertionError("out-of-range target layer must be refused")


def test_wide_gate_is_identity_at_init_and_trains():
    torch.manual_seed(0)
    ad = MemoryCrossAttention(H, num_heads=4, gate_width=8)
    h = torch.randn(B, T, H)
    assert torch.equal(ad(h, _mem()), h)
    assert ad.gate.out_features == 8
    opt = torch.optim.AdamW(ad.parameters(), lr=1e-2)
    base = ad(h, _mem())
    loss = (base - torch.randn(B, T, H)).pow(2).mean()
    loss.backward()
    opt.step()
    assert any(p.grad is not None and torch.any(p.grad != 0)
               for p in (ad.gate_prop.weight, ad.gate_up.weight))
    assert not torch.allclose(ad(h, _mem()), h)

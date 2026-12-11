"""A3 wiring test with a tiny randomly-initialised Qwen3 on CPU.

Checks the three mechanics that a real run depends on, none of which the
adapter unit tests can cover: the hook actually fires, memory actually changes
the output, and gradient reaches the adapter while the host stays frozen.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from integrated.a3_memory_attention import MemoryCrossAttention
from integrated.a3_run import A3Config, InjectedHost, encode_memory, decoder_layers


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128)
    model = Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    a3 = A3Config(host_path="tiny", device="cpu", dtype="float32",
                  target_layers=(1, 3), num_heads=4, block_max_tokens=24)
    return model, a3


def _ids(n=10, vocab=64):
    return torch.randint(0, vocab, (1, n))


def test_hook_fires_and_memory_changes_output(tiny):
    model, cfg = tiny
    host = InjectedHost(model, cfg)
    assert len(host.adapters) == len(cfg.target_layers)
    # Random (non-zero) adapter output so memory has an effect.
    with torch.no_grad():
        for ad in host.adapters.values():
            ad.out.weight.normal_(0, 0.5)
    ids = _ids()
    base = host(input_ids=ids).logits
    assert host._memory is None
    # Build a fake memory bundle of the right width and attach it.
    bundle = type("B", (), {})()
    bundle.per_layer = {layer: torch.randn(1, 5, host.hidden_size)
                        for layer in cfg.target_layers}
    bundle.tokens = 5
    host.set_memory(bundle)
    assert host._memory is not None
    with_mem = host(input_ids=ids).logits
    assert with_mem.shape == base.shape
    assert not torch.allclose(with_mem, base), "memory must change the logits"


def test_identity_at_init_equals_frozen_host(tiny):
    model, cfg = tiny
    host = InjectedHost(model, cfg)  # zero-init adapters
    ids = _ids()
    with torch.no_grad():
        plain = model(input_ids=ids).logits
        bundle = type("B", (), {})()
        bundle.per_layer = {layer: torch.randn(1, 4, host.hidden_size)
                            for layer in cfg.target_layers}
        host.set_memory(bundle)
        injected = host(input_ids=ids).logits
    assert torch.allclose(plain, injected, atol=1e-6), \
        "zero-init adapter must be bit-equivalent to the frozen host"


def test_gradient_reaches_adapter_only(tiny):
    model, cfg = tiny
    host = InjectedHost(model, cfg)
    with torch.no_grad():
        for ad in host.adapters.values():
            ad.out.weight.normal_(0, 0.3)
    bundle = type("B", (), {})()
    bundle.per_layer = {layer: torch.randn(1, 4, host.hidden_size)
                        for layer in cfg.target_layers}
    host.set_memory(bundle)
    inputs = _ids(12)
    labels = inputs.clone()
    labels[:, :6] = -100
    out = host(input_ids=inputs, labels=labels)
    out.loss.backward()
    grads = [p.grad for p in host.trainable_parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in grads), \
        "adapter must receive gradient"
    assert all(p.grad is None for p in host.model.parameters()), \
        "host must stay frozen"


def test_decode_layers_is_located(tiny):
    model, _cfg = tiny
    layers = decoder_layers(model)
    assert len(layers) == 4


def test_memory_bundle_detached():
    from integrated.a3_run import MemoryBundle
    t = torch.ones(1, 3, 8, requires_grad=True)
    b = MemoryBundle(per_layer={0: t.detach()}, tokens=3)
    assert not b.per_layer[0].requires_grad

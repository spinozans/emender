"""A3-1 wiring: frozen host, memory encoded from blocks, adapter injected.

Mechanics that must be right before any training number is worth looking at:

* host **parameters** are frozen, but the prompt forward runs with grad enabled,
  so activations carry gradient into the adapter (Amendment A1);
* **memory** K/V come from a `no_grad` pass over the blocks and are detached —
  evidence is fixed input;
* blocks are never in the prompt, so the in-context comparator is a different
  channel over the same bytes rather than the same channel twice;
* injection is a forward hook on the decoder layer, so the host's own attention
  never sees the memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .a3_memory_attention import MemoryCrossAttention


@dataclass
class A3Config:
    host_path: str
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    target_layers: tuple[int, ...] = (20, 24, 28)
    num_heads: int = 8
    # Six match-local blocks can exceed 384 tokens. Truncating the memory
    # while the prompt arm sees everything is a silent evidence advantage for
    # the prompt arm (and would have invalidated a G1/G2 comparison).
    block_max_tokens: int = 1024
    gate_width: int = 1
    task_instruction: str = ""
    chat_template: bool = False


@dataclass
class MemoryBundle:
    """Per-layer detached key/value tensors: {layer: (1, K, H)}."""
    per_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    tokens: int = 0

    def to(self, device, dtype):
        self.per_layer = {k: v.to(device=device, dtype=dtype)
                          for k, v in self.per_layer.items()}
        return self


def load_host(cfg: A3Config):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, cfg.dtype)
    tok = AutoTokenizer.from_pretrained(cfg.host_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.host_path, dtype=dtype, low_cpu_mem_usage=True)
    model.to(cfg.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def decoder_layers(model):
    for attr in ("model.layers", "transformer.h", "layers"):
        node = model
        try:
            for part in attr.split("."):
                node = getattr(node, part)
            return node
        except AttributeError:
            continue
    raise ValueError("cannot locate decoder layers on this host")


def encode_memory(model, tok, blocks: list[str], cfg: A3Config) -> MemoryBundle:
    """One no-grad pass over the block text; capture hidden states per layer."""
    text = "\n".join(blocks)
    enc = tok(text, return_tensors="pt", truncation=True,
              max_length=cfg.block_max_tokens, add_special_tokens=False)
    ids = enc["input_ids"].to(cfg.device)
    bundle = MemoryBundle()
    if ids.numel() == 0:
        return bundle
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
    for layer in cfg.target_layers:
        # hidden_states[0] is the embedding output, so layer index maps to
        # hidden_states[layer + 1] for a decoder layer's *output*.
        h = out.hidden_states[layer + 1]
        bundle.per_layer[layer] = h.detach()
    bundle.tokens = int(ids.shape[1])
    return bundle


class InjectedHost(nn.Module):
    """Frozen host + per-layer memory cross-attention, injected by forward hooks."""

    def __init__(self, model, cfg: A3Config):
        super().__init__()
        self.model = model
        self.cfg = cfg
        hidden = int(getattr(model.config, "hidden_size", 0)) or None
        if hidden is None:  # some configs nest it
            hidden = int(model.config.text_config.hidden_size)
        self.hidden_size = hidden
        self.adapters = nn.ModuleDict()
        for layer in cfg.target_layers:
            self.adapters[str(layer)] = MemoryCrossAttention(
                hidden, num_heads=cfg.num_heads,
                gate_width=getattr(cfg, "gate_width", 1))
        self.adapters.to(cfg.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._memory: MemoryBundle | None = None
        self._prefill_len: int | None = None
        self._handles = []
        self._install()

    def _install(self):
        layers = decoder_layers(self.model)
        for layer_idx in self.cfg.target_layers:
            if not 0 <= layer_idx < len(layers):
                raise ValueError(f"target layer {layer_idx} out of range")
            handle = layers[layer_idx].register_forward_hook(
                self._make_hook(layer_idx))
            self._handles.append(handle)

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            if self._memory is None:
                return output
            if self._prefill_len is not None:
                tdim = output[0].shape[1] if isinstance(output, tuple) else output.shape[1]
                if tdim != self._prefill_len:
                    return output
            mem = self._memory.per_layer.get(layer_idx)
            if mem is None:
                return output
            adapter = self.adapters[str(layer_idx)]
            if isinstance(output, tuple):
                h = output[0]
                h = h + adapter(h, mem.to(h.dtype)) - h
                return (h,) + output[1:]
            return output + adapter(output, mem.to(output.dtype)) - output
        return hook

    def set_memory(self, bundle: MemoryBundle | None):
        self._memory = bundle

    def set_prefill_only(self, prompt_len: int | None):
        """Inject the adapter only when the forward pass covers the prompt.

        Diagnosis: injected at every decoding step, the adapter sees the
        model's own (sometimes degenerate) prefix and amplifies it — exposure
        bias with a feedback loop. Teacher-forced NLL improves while greedy
        generation collapses to repeated digits. Restricting injection to the
        prefill step removes the loop without changing the trained weights.
        """
        self._prefill_len = prompt_len

    def trainable_parameters(self):
        return [p for p in self.adapters.parameters() if p.requires_grad]

    def forward(self, **kwargs):
        return self.model(**kwargs)


def score_teacher_forced(host: InjectedHost, tok, prompt: str, target: str,
                         cfg: A3Config) -> dict:
    """NLL (bits) and token count for the target, given prompt as context."""
    p_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    t_ids = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = torch.cat([p_ids, t_ids], dim=1).to(cfg.device)
    labels = ids.clone()
    labels[:, :p_ids.shape[1]] = -100
    out = host(input_ids=ids, labels=labels)
    n_tok = int((labels != -100).sum().item())
    return {"nll_bits": float(out.loss) / torch.log(torch.tensor(2.0)) * max(n_tok, 1),
            "tokens": n_tok, "loss": float(out.loss)}

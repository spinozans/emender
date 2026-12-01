# EMENDMENT CONTRACT — the token/byte dichotomy, the loader, the training system

Every host lane implements **this file**. The host differs per lane; the contract does
not. A lane that deviates has produced a number that cannot be compared to its siblings.

## 1. The dichotomy: XSA is per byte, hosts are per token

The index answers one question: *given the `d` bytes before this position, what byte
follows, and how often?* A host predicts one **token** at a time. The two must be joined
in exactly one place, so that both sides stay honest.

### 1.1 The observation (one per byte position)

```python
ConsultObservation = dict(
    hist_topk = [(byte, count), ...],   # up to 8 pairs, descending count
    width     = int,                    # distinct continuations
    winner    = int,                    # count of the most frequent continuation
    margin    = int,                    # winner - runner_up  (0 if width < 2)
    eof       = int,                    # end-of-document occurrences in the class
    depth     = int,                    # 1024/32/16/8/4, the ladder depth that answered
    exact     = bool,                   # boundary-exact row (flag bit 4 clear)
    answered  = bool,                   # width > 0 and exact
)
```

Produced by `xsa consult` row streams and the SAL-5 ladder (`sal5.telescope`), which is
already the registered backoff. **No lane invents its own consultation.**

### 1.2 Byte host (transformer over bytes)

One observation per predicted byte, one target per position. Nothing to reconcile.

### 1.3 Token host — two mappings, both required, neither approximate

For a token covering bytes `[s, e)` at byte length `L = e - s`:

* **features -> token.** Pool the observations of its bytes into a fixed vector:
  mean and max of `log1p(width)`, `log1p(winner)`, `log1p(margin)`, the answered
  fraction, the *deepest* depth used, and the top-k histogram of the **first** byte of
  the token (the token's own prefix context). Pool by mean, max and last-of-token; the
  block sees all three concatenated.
* **probability -> token.** `p_consult(token) = prod_i p_consult(b_i | b_<i)`, computed
  exactly from the per-byte conditional distribution, never from a token-level count
  (token-level counts would be a different, unregistered quantity).
* **bits/byte.** `token_bits = -log2 p(token)`; `bits_per_byte = token_bits / L`. Report
  **both** bits/token and bits/byte, and always denominator-normalise by bytes for
  cross-host comparison.

### 1.4 Byte-completeness preflight (fail closed, per lane)

Bits/byte is only defined if the tokenizer is byte-complete. A lane must prove, on its
own corpus sample, that:

1. `decode(encode(text)) == text` for every window, byte for byte; and
2. every token's UTF-8 byte length is well defined and non-zero, so `L` exists.

A tokenizer with lossy normalisation (NFKC folding, whitespace stripping) fails (1) and
the lane stops and reports it. **This is exactly the kind of check that would otherwise
produce a beautiful number for a broken quantity.**

## 2. The emendment block (identical for every host)

```python
class EmendBlock(nn.Module):
    """Identity at init; reads the consultation; adds to the frozen residual stream."""
    def __init__(self, d_model, obs_dim, k=8):
        ...  # projection obs -> k, projection h -> k, W_out: k -> d_model
        self.gate = nn.Parameter(torch.zeros(1))      # zero-init: output is exactly 0
    def forward(self, h, obs):                        # h: (B,T,d)  obs: (B,T,obs_dim)
        return h + self.gate * self.W_out(gelu(self.q(obs) + self.k(h)))
```

Requirements, all receipted per lane:

* **identity at step 0** -- measured, not inferred: frozen-host NLL and step-0 amended NLL
  per position, maximum absolute difference printed and stored;
* **frozen host** -- `state_dict` sha before and after training, and an assertion that no
  optimizer parameter group contains a frozen tensor;
* **sites** -- arm `end` (one block after the last layer) and arm `every4` (one after every
  4th block), same block class, same init, so the arms differ only in placement.

## 3. Loader

* Document-packed **byte** windows; a window never spans a document boundary and no model
  state carries across windows (AGENTS.md's C14 discipline).
* Roles are document-disjoint: **fit 512 / cal 128 / test 128** documents, fixed by the
  registered salt. A lane may not reshuffle them.
* Tokenisation is computed **per window with byte offsets**, then aligned to the window's
  bytes. Never tokenise the concatenated corpus (that would merge documents).
* Deterministic: same salt, same windows, same order, on every lane.

## 4. Training system

* Frozen-host forward+backward with **activation checkpointing**; bf16 autocast; only the
  blocks' parameters in the optimizer.
* `torch.compile` and Triton only where they are measured to help: the lane reports
  tokens/s with and without, and keeps the faster one. Do not report a speedup that was
  not measured on that host.
* Budget per lane: fit on 512 documents, a handful of epochs, early stop on cal.
* **Lease and pinning**: the lane's GPU index is given in its task. Set
  `CUDA_VISIBLE_DEVICES` to exactly that index, verify with
  `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv` that no other
  process shares it, and release at the end. If `scripts/gpu_lease.sh` needs the `wg`
  service, do not start it (AGENTS.md forbids it): use an exclusive lock file per GPU
  index instead and report which path was used.

## 5. What a lane must report (all of it, or the lane is incomplete)

| field | why |
|---|---|
| `bits_per_byte` for frozen, `end`, `every4` on cal and test | the result |
| paired bootstrap CI over documents | the error bar |
| delta by host surprisal decile | the mechanism signature |
| identity delta at step 0 (max abs) | the block really is identity |
| frozen `state_dict` sha before/after | the host really is frozen |
| tokens/s, peak VRAM, wall time, trainable param count | the cost claim |
| byte-completeness preflight output | bits/byte is defined |
| `nvidia-smi` compute-apps evidence at start and end | the GPU really was exclusive |
| arm `gate` (logit mixture, SAL-5 mechanism) | the corrector baseline, same corpus |

A lane that cannot load its host, or whose tokenizer fails §1.4, **stops and reports the
verbatim error** rather than substituting a different host. The menu was chosen for the
axes it spans; an unplanned substitution destroys the comparison.

---

## Amendment 1 — §1.4 criterion corrected (found by the `fla_gdn` lane, before any bpb number)

§1.4 as written made full round-trip the pass/fail test and told a lane to stop on failure.
A lane measured, on 768 registered windows: byte-tiling identity holds **768/768** (869,594
tokens, 3,145,494 bytes, 0 gaps, 0 overlaps, every `L >= 1`, exact over every scored
position 1..4096), while `decode(encode(text)) == text` fails on **9/768** — each failure
exactly one byte, always window byte 0, caused by the tokenizer decoder's `Strip(start=1)`
eating a leading space.

Byte 0 belongs to token 0, which is context only and is never predicted, so the criterion
was measuring a byte that never enters `bits/byte`. Corrected criteria:

1. **Required:** exact byte tiling of the scored positions, plus a defined `L >= 1` for
   every token, plus a declared statement of every byte the tokenizer discards.
2. **Diagnostic:** full round-trip, reported verbatim with its window ids and the total byte
   loss against the total scored bytes. A failure confined to unscored bytes does not stop a
   lane; a failure anywhere in the scored range does.

This is the third defect found in this document by the lanes that implemented it (after the
token-host observation anchoring and the pre-split stack assumption). The pattern is worth
naming: **a criterion written before the data arrives is a hypothesis about the data**, and
it must be measured against the data before it is used to reject a lane.

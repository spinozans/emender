# PROTOCOL-SAL7: frozen host amendment — identity-equivalent blocks that can reach the XSA

**Registered before any measurement.** Corrections go in an Amendment; the decision
rule, arms and reporting below are fixed now.

## The concept

Take a network that already works. Do not retrain it and do not touch its weights.
**Insert blocks that are identity at initialisation** — routed around it in the usual
residual sense — whose internals can read the XSA. Training changes only those blocks,
so the model is not replaced, it is **amended**: it begins to learn how to consult an
archive, and everything it knew before is preserved exactly at step 0.

```
h' = h + g(h, xsa_features)        with g initialised to produce exactly 0
```

`h` is the frozen residual stream; `g` is the inserted block; the residual is what makes
`g = 0` the identity and therefore makes "amendment" measurable as a pure difference.

## What the inserted block reads

Not a scalar. The block gets the consultation as a structured observation at its
position in the sequence:

* the continuation class — top-k (byte, count) pairs, or an embedding of the full histogram;
* `depth` the ladder settled on (1024 / 32 / 16 / 8 / 4), and whether it is exact;
* `width`, `eof`, winner count, runner-up margin;
* optionally K/V built from the continuations the index actually returns, so the block is
  a suffix-attention read rather than an MLP over scalars (the `x47_xsa_attention` B1/B2
  mounted-read work is the prior art).

## Arms (same frozen host, same corpus, same roles)

| arm | inserted blocks | what it isolates |
|---|---|---|
| `gate` | none — logit-level mixture (the SAL-5 mechanism) | the corrector baseline |
| `end` | one, after the last block | can a *late* amendment help? |
| `every4` | one after every 4th block | can the model **condition its computation** on the archive? |

Trainable parameters, optimizer state and wall time are reported per arm; the frozen
parameter count is identical across arms and is asserted unchanged (sha of the frozen
`state_dict` before and after training).

## The identity requirement — measured, not assumed

At step 0, before any gradient, the amended model's loss must equal the frozen host's
loss **to within floating-point noise on every evaluated position**, and the frozen
weights must be bit-identical before and after training. Both are receipts, not claims:

1. `identity-nll.json` — frozen-host NLL and step-0 amended NLL, per arm, with the
   maximum per-position absolute difference.
2. `frozen-sha.json` — the frozen `state_dict` sha before and after training, plus an
   assertion that no optimizer parameter group contains a frozen tensor.

This is registered because of the SAL-5 lesson: a `np.where` that writes a literal zero
made an arm's impossible behaviour look like a measurement. Here, `g = 0` makes identity
true *by construction* too — so the protocol demands that identity be **observed** on
real data at step 0, not inferred from the initialisation.

## Data and contamination

The lift is only meaningful if the evaluation text is **in the index but not in the
host's training data**. That is a precondition, not an analysis choice:

* text published after the host's training cutoff, with the cutoff and the document dates
  receipted, or genuinely private text;
* roles document-disjoint (fit 512 / cal 128 / test 128) drawn from that text;
* the index either matched to the evaluation corpus or deliberately foreign — both arms —
  because the first sells "amend with your corpus" and the second sells "transfer".

Byte-level alignment throughout; for a subword host the consultation is aggregated per
token (the per-byte distribution marginalised over the token's byte prefix), and the
XSA features are pooled to the token that contains each byte.

## Reporting (fixed now)

* **bits/byte**, comparable across hosts and tokenizers; paired bootstrap over documents;
  two seeds where a seed exists, two model families otherwise (one transformer, one
  GDN-family linear-attention model).
* **Δ by the host's own surprisal decile.** The mechanism predicts a specific signature:
  lift concentrated where the host is uncertain and the index is confident, near-zero
  where the host is already certain. A flat Δ is a different phenomenon and must be said
  to be one.
* wall time, trainable parameter count, and the marginal inference cost per token.

## Decision rule (fixed now)

* **AMENDMENT** — `every4` beats the frozen host with a CI excluding zero, on text that is
  in the index and not in the host's training data, *and* `every4` beats `gate`. The model
  is using the archive, not merely being corrected by it.
* **CORRECTOR** — `gate` and `every4` are indistinguishable within CI. The archive is a
  corrector and the word "amendment" is not earned; the SAL-5 result stands as a codec
  result and nothing more.
* **NO LIFT** — no arm beats the frozen host. Then per-byte consultation does not transfer
  to a competent host, which is a result about the mechanism and must be published as one.

All three outcomes are reportable. The one that must never be published is a lift measured
on text the host had already memorised.

## Budget

One GPU, one 1B-class host per family, frozen forward+backward with activation
checkpointing over ~1M tokens per epoch, a handful of epochs. This is modulation of an
existing network: no pretraining, no corpus-scale training run. The failure mode to avoid
is a session-child training run — any long run uses the detached-launcher discipline.

---

## Name: emendment

**Emendment** — the act of correcting a text by inserting what was omitted.
`emendare`: to free a thing from fault, not to remake it.

This is the operation SAL-7 measures, and it is deliberately not called fine-tuning:

| operation | what changes | what it costs |
|---|---|---|
| pretraining | the model | months of compute, everything at once |
| fine-tuning | the model's weights | a corpus-scale run, unlearning risk |
| retrieval (RAG) | the prompt | context tokens per query, no learning |
| **emendment** | **an identity-equivalent block** | **hours on one GPU, host bit-preserved** |

Three properties define it, and all three are receipts rather than intentions:

1. **The host is preserved exactly.** Not "close" — the frozen `state_dict` sha is
   identical before and after, and identity is observed at step 0 on real data.
2. **The correction is additive and always available.** The block is identity-initialised,
   so at the outset the amended model *is* the frozen model, and any lift is attributable
   to the amendment alone.
3. **What it is amended with is a corpus, held in an index.** Not a dataset of gradients:
   a structure that can be addressed per position. Changing the corpus is an index build,
   not a training run — which is the entire reason this is worth doing.

So the sentence the programme is trying to earn the right to say is: **a frozen model,
emended with a corpus in hours, is better on that corpus than the frozen model alone.**

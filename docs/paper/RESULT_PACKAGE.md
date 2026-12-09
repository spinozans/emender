# emend_aug: the package, its parity, and an instruction that reverses by host
## (2026-12-09, three hosts, frozen scorer)

## What it is

`emend_aug` — retrieval augmentation for any HF causal LM at request time:
`Corpus` (sentence units with neighbour context, BM25 + Porter index), `Host`
(any HF causal LM), `Augmenter` (ask / continuous), `verify` (exact span check),
a CLI, and six test modules including the right-padding regression. No offline
embedding pass, no vector index, no second model, no training.

## Parity: it reproduces the reference pipeline

Config-parity run against the reference composed pipeline (the one measured at
53.25 EM):

| n | identical predictions | Δ EM | 95% CI |
|---|---:|---:|---|
| 400 | 376 / 400 | **-0.25** | [-2.00, +1.50] |
| 1,200 | 1,109 / 1,200 | **+0.08** | [-1.00, +1.17] |

So the package is a faithful implementation rather than a new result. (Its own
default config is better: **66.00 EM / 80.73 F1** on Qwen3-8B at n=400 — but that
is against the no-context frozen baseline of 16.75, and against the proper
baseline pipeline 41.38 the composed pipeline is +25 EM. Both numbers, so neither
is mistaken for the other.)

## The finding worth carrying: the instruction REVERSES by host

| host | spans without quote | with quote | EM without | EM with |
|---|---:|---:|---:|---:|
| Qwen3-8B | 5.37 words | 2.42 | 53.00 | **66.00** |
| Qwen3.5-2B | 2.17 | 1.77 | **76.50** | 68.00 |
| olmicro-2.7b | — | — | 35.50 | 24.50 |
| *(gold)* | *2.00* | — | — | — |

**Quote-then-answer is a span-length corrector, and its sign depends on whether
the host's native spans run too long.** It gains +13 EM on a host that writes
5.37-word spans (gold 2.00) and loses 8.5 on a host that already writes 2.17-word
spans — because it pushes the tight host *below* the gold length. This converts
law 3 (exact match measures span discipline) from a description into a
**prediction**: the instruction's benefit is proportional to the distance between
the host's native answer length and the gold length.

Practical consequence: **calibrate the instruction per host, do not inherit it.**

## Two negatives, confirmed in the package

- **Query expansion does not pay here**: 65.50 vs 69.00 EM paired (n=200); pool
  recall was already 0.945, so the recall@1 gain had nothing to buy and
  gold-in-kept slipped 0.895 -> 0.890. Ships opt-in, off.
- **Continuous/per-token memory reproduces exactly**: never / boundary (6 firings)
  / per-token (24 firings) = **32.0 / 32.0 / 32.0 EM** on 50 questions, against
  **82.0** for one-shot retrieval on the same items.

## The attribution control that underwrites every SQuAD number

Inserting passages from a **mismatched article** scores **2.00 EM**, against
70.00 for the correct passages and 23.00 for no context at all. So the pipeline is
reading the passages it is given; the gains are not a memory or leakage artefact.

## Host coverage

| host | template | EM | note |
|---|---|---:|---|
| Qwen3-8B | chat | **66.00** | default config |
| Qwen3.5-2B | chat | 68.00 | already spans tight; quote hurts |
| olmicro-2.7b-base | none | 24.50 | works without a chat template at all |

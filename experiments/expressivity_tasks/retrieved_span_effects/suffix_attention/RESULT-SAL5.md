# SAL-5 result: per-byte consultation with a backoff ladder, gated into a byte host

**Status:** scored and sealed on the in-container population.
Seal: `SEALED 42ffe7cab028f985e539a5208852be72f8cde4e201f94ca79aa9ec36bb597e23`.
This is a *codec-with-archive* measurement (see §7), not a general-language claim.

**Registration:** `PROTOCOL-SAL5.md`, committed `f4803941` before any measurement.
Amendments 1-5 are in that file; Amendment 5 records the four scoring defects fixed
here, all of them after the per-position losses had been written and before any
result number was published.

**Budget:** released as a CPU-only seal. Zero card-seconds. The campaign's spent
card-seconds are unchanged by this stage.

---

## 1. What was measured

Per-byte consultation through the XSA transport against the pinned 100 GB container,
mixed into a compact causal byte host by a calibrated gate, with an exact walk on
deterministic support. Four arms on **identical targets**:

| arm | what it is |
|---|---|
| `dense` | host only: 128-wide, 4-block causal byte transformer, CTX 2048, STRIDE 1024 |
| `consult` | consultation alone: index histogram normalised over bytes, no host |
| `gated` | `(1-λ)·p_host + λ·p_consult`, `λ = σ(w·[confidence, log1p(ctxlen), log1p(width)] + b)` fitted on `cal` only |
| `gated_x` | `gated` plus the exact singleton walk: copy on deterministic single-byte support, abstain to the mixture on empty support |

Roles are document-disjoint: **fit 512 / cal 128 / test 128** documents, salt
`sal5-in-container-v1:`. Targets are 128 test documents × 4096 positions = **524,288**
positions of real Pile text, boundary-exact at every position that contributes.

## 2. Headline

On the **paired set** — the positions where all four arms are finite — over 524,240
positions and 128 documents, two seeds:

| arm | bits/byte |
|---|---|
| `dense` | 3.8730 |
| `consult` | 3.5990 |
| `gated` | 1.4186 |
| `gated_x` | 1.1550 |

Primary contrast `dense − gated_x` = **2.7180 bits/byte**  [2.7123, 2.7239],
per-seed 2.7483 / 2.6877. Registered decision rule: **REPLICATED**.

All three registered contrasts, gain = `baseline − arm` (positive is better):

| contrast | gain | per seed | 95 % CI (documents) |
|---|---|---|---|
| `gated_x` over `dense` | **2.7180** | 2.7483 / 2.6877 | [2.7123, 2.7239] |
| `gated` over `dense` | **2.4544** | 2.4844 / 2.4243 | [2.4486, 2.4604] |
| `consult` over `dense` | **0.2740** | 0.3043 / 0.2436 | [0.2464, 0.3008] |

**The third row is the interesting one.** The index on its own is worth 0.274 bits/byte —
almost nothing. The same index, addressed per position and mixed in by the calibrated
gate, is worth 2.454. The consultation is not valuable as a standalone predictor; it is
valuable because a per-position gate can tell *where* to believe it, and the ladder (§4)
is what gives the gate a nonempty answer to weigh. Reporting only `gated` would hide that
the mechanism is the pair, and reporting only `consult` would have made the whole
programme look worthless — which, for a single depth, it is.

The `consult` arm is identical for both seeds by construction: it does not depend on the
host. The per-seed difference above is entirely the pairing with that seed's `dense`.

## 3. Denominators, and why they matter

The consulted arms abstain on **48 positions** where the index has no candidate at all
(`width == 0`). `dense` has no such positions, so a naive mean would score `dense` on
524,288 positions and the other arms on 524,240 — a 48-position difference in the
denominator that silently breaks the pairing. Every number above is computed on the
intersection, the abstention set is asserted to be exactly the empty-support set, and
each arm's own-support figure is kept separately for reference only.

Strata (exact counts): total 524,288; **singleton** 223,932 (the exact-walk stratum);
**fork** 443,317; **empty** 48; nonempty-zero-target 0.

| stratum | positions | `dense` | `consult` | `gated` | `gated_x` |
|---|---|---|---|---|---|
| singleton (`width == 1`) | 223,932 | 3.7682 | 2.9377 | 0.6179 | **0.0000** |
| fork (`width > 1`) | 443,317 | 3.8913 | 3.1807 | 1.4637 | 1.3658 |
| empty (`width == 0`) | 48 | null | null | null | null |

(The strata overlap: a position can be both singleton and, in another spelling, fork.
The `empty` stratum has members but no defined mean for any arm — it *is* the abstention
set — so it is reported as `null` with its denominator and listed by name in the seal,
not as `0.0` and not dropped.)

## 4. The depth ladder — the mechanism finding

A single deep consult is nearly silent. Support (the fraction of positions where the
spine-of-`d` answer has a nonempty class) and argmax accuracy among supported
positions, from `data/ladder.json` (`sal5ladder.py`, recomputed from the paid row
streams; boundary-inexact rows abstain per Amendment 2):

| depth | cal support | cal argmax | test support | test argmax | boundary-inexact (test) |
|---|---|---|---|---|---|
| 1024 | 6.77 % | 97.71 % | 6.77 % | **97.78 %** | 881 |
| 32 | 22.75 % | 91.27 % | 23.32 % | 90.85 % | 5,457 |
| 16 | 69.79 % | 75.44 % | 68.78 % | 75.68 % | 40,588 |
| 8 | 98.40 % | 66.04 % | 98.45 % | 66.72 % | 0 |
| 4 | 99.996 % | 53.93 % | 99.99 % | 54.98 % | 0 |

Support and accuracy trade off monotonically and in opposite directions: at depth 1024
the index answers 6.8 % of positions but is right 97.8 % of the time; at depth 4 it
answers everything and is a coin flip. **A ladder with backoff is therefore not an
optimisation, it is the mechanism** — a single-depth consultation discards 93 % of the
positions before the gate ever sees them. This is the explanation for why the earlier
protocols in this series (X43, SAL-3, SAL-5 v1) measured near-nothing.

Depth 16 boundary-inexact rows are 40,588 of the test population, so the earlier
figure of 75.7 % support at depth 16 counted them as answered; under the registered
abstention the honest figure is 68.8 %.

## 5. Reference codec on the same bytes

zstd level 3 on exactly the bytes the arms predict — 128 test documents, each
compressed so that no frame spans a document boundary — with and without the full
100 GB archive as a shared raw dictionary:

| codec | bits/byte | against `gated` | against `gated_x` |
|---|---|---|---|
| zstd-3, one frame per document | 3.5965 | −2.1779 | −2.4415 |
| zstd-3 + 100 GB shared dictionary | **3.2116** | **−1.7930** | **−2.0566** |
| zstd-3, whole probe as one frame | 3.0940 | −1.6754 | −1.9390 |
| zstd-3 + 100 GB dictionary, one frame | 3.0532 | −1.6346 | −1.8982 |

Read the comparison on the **per-document** rows: they respect the boundary
discipline every arm obeys. The single-frame rows are given because they are the
friendlier framing for the codec (it may carry context across documents) and the
result holds either way.

So the best same-archive codec available costs **3.2116** bits/byte on these bytes;
the gated mixture costs **1.4186**. Per-byte index addressing beats zstd with the
whole 100 GB archive as a dictionary by **1.79 bits/byte**, and the host alone
(`dense`, 3.8730) by 2.45.

An independent consistency check: SAL-4 measured zstd-3 at 3.58939 plain and 3.20160
with the dictionary on a *different* probe taken from the same archive. Those agree
with SAL-5's per-document rows to within 0.02 bits/byte, which is what two independent
draws of Pile text should do — the codec baseline is not moving under us.

## 6. What `gated_x` costs that the number does not show

`gated_x` assigns probability 1 to the singleton byte, so a correct copy costs zero
bits. The strata show exactly where its advantage comes from:

* on the **singleton** stratum (223,932 positions, 42.7 % of the population) `gated_x`
  is **0.0000** bits/byte by construction, against `gated`'s 0.6179;
* on the **fork** stratum its advantage over `gated` is **0.0980** (1.3658 vs 1.4637).

So essentially the whole 0.264 bits/byte that separates `gated_x` from `gated` is the
zero-bit copy on positions where the index offers exactly one continuation. That is a
real codec only if a mismatch is *priced*: the encoder must escape when the copy is
wrong, and the escape costs the mixture's cost plus a flag. The singleton argmax rate
in §4 (97.78 % at depth 1024, 54.98 % at depth 4) sets the size of that risk, and this
document does not claim the escape is free.

The defendable headline is therefore **`gated` = 1.4186**, the arm that pays for every
byte. `gated_x` = 1.1550 is the same measurement with an oracle copy channel; it is
reported beside the honest number, never instead of it.

## 7. Scope: what this number is, and what it is not

**It is** a measurement of *content placement inside an archive*, on text that is in
the index, with the host's own training documents held out from the test documents. In
this framing the archive's self-match is not leakage — it is the function under test,
exactly as a dictionary codec's dictionary is part of the codec.

**It is not** evidence about text the archive has never seen. Every position in the
test population is inside the 100 GB container, and the container's own journal
declares `population_text=in_index`. A query at or beyond byte 100,000,000,000 is
refused by a range guard (`outofindex` lane receipt), so the honest out-of-index test
requires querying a **different** corpus against this index — the domain swap — which
this document does not report.

Anyone quoting 1.4186 bpb must therefore quote the population with it.

## 8. Artefacts

Under `output/retrieved-span-effects/sal-5/` (not tracked; shas below are the seal):

| artefact | what it is |
|---|---|
| `device/document-losses.npz` | per-position losses, 8 arms x 128 docs x 4096 positions, sha `057d717e…` |
| `device/gate.json` | the frozen gate: `w`, `b`, standardisation `mu`/`sd`, cal row shas per depth, sha `c7270e1d…` |
| `device/complete.json` | this result, sealed |
| `device/seal3-receipt.json` | shas of every input and of `complete.json` |
| `device/host.5751.pt`, `host.5752.pt` | the two hosts |
| `data/consult-{role}-d{d}.rows` | the paid consultation row streams (d in 1024/32/16/8/4) |
| `data/ladder.json` | §4, recomputed from those streams |

Gate, seed 5751: `w = [1.1164, 1.2341, 3.5594]`, `b = 4.3122`, fitted on `cal` only
(`cal_nll` 0.9922), against standardisation `mu = [0.7882, 3.0371, 4.6266]`,
`sd = [0.2800, 1.1399, 3.7542]`. Seed 5752 differs only in the third decimal. The
largest weight is on `log1p(width)`: the gate leans hardest on *how much the index
has to say*, which is what the ladder in §4 makes available.

## 9. Reproduction

```
# score the stored losses and price the reference codec (CPU only, no roles reopened)
SAL5_STAGE=seal3 .venv/bin/python -m \
  experiments.expressivity_tasks.retrieved_span_effects.suffix_attention.sal5seal

# recompute the depth ladder from the paid row streams
.venv/bin/python -m \
  experiments.expressivity_tasks.retrieved_span_effects.suffix_attention.sal5ladder
```

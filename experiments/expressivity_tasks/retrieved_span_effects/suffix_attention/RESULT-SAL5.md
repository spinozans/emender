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
| `singleton` (`hist.max == width`) | 223,932 | 3.7682 | 2.9377 | 0.6179 | **0.0000** |
| `fork` (`width > 1`) | 443,317 | 3.8913 | 3.1807 | 1.4637 | 1.3658 |
| `empty` (`width == 0`) | 48 | null | null | null | null |

The strata overlap: `singleton` is *not* `width == 1`. Its condition is
`ok & (width > 0) & (eof == 0) & (hist.max(-1) == width)` — the most frequent
continuation occurs exactly as many times as the context has distinct continuations,
i.e. the winner dominates the class by a margin that cannot be closed. It is the
condition `gated_x` copies on, and `fork` (`width > 1`) can hold at the same position.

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

## 6. What `gated_x` is, exactly, and what it costs that the number does not show

`gated_x` copies at a position when the index's next-byte class is **dominated**:

```
singleton = ok & (width > 0) & (eof == 0) & (hist.max(-1) == width)
gated_x  = np.where(singleton, 0.0, gated)
```

(that is `sal5.arms_for` verbatim). Two consequences, one of which I got wrong the
first time I described it:

1. **The decision uses only the archive.** It reads `width`, `eof` and the histogram.
   It never looks at the target byte. So the copy is a *predictive claim* -- "the archive
   leaves one dominant continuation" -- not an oracle in the sense of peeking.
2. **The 0.0000 in the singleton column is a tautology, not a measurement.** By
   construction `gated_x` *is* 0 wherever `singleton` holds, whether or not the copy was
   right. So that column carries no accuracy information at all, and the accuracy that
   matters is in the depth table in §4.

What the arm therefore does *not* price is a **wrong copy**, and an earlier draft of this
section made an error worth recording: it argued that because the sealed artefact contains
no infinite loss, the copy must never have been wrong. That inference is invalid. The
`np.where(singleton, 0.0, gated)` above writes a literal `0.0` at every copy position, so
`gated_x` **cannot** produce an infinity there regardless of what the copy did; the absence
of infinities is guaranteed by the code, not measured by it. The copy's error rate is
measured separately in §6a.

So the defendable headline is **`gated` = 1.4186**, and `gated_x` = 1.1550 is the same
measurement with a free copy channel, reported beside the honest number rather than
instead of it. Adding the escape price is a small, well-defined next step (§10), not a
reason to discard the arm.

## 6a. The copy channel, measured and priced: it does not pay

`sal5copy.py` measures the copy itself, from the paid row streams, and prices an escape
per depth (`eps_d` = Laplace-smoothed copy error rate on `cal`, applied once to `test`).

**The copy is wrong 7.29 % of the time** (16,315 of 223,932 copy positions), and the
error rate is a steep function of the depth the ladder used:

| depth | copy positions | wrong | error rate |
|---|---|---|---|
| 1024 | 33,608 | 71 | **0.211 %** |
| 32 | 73,100 | 3,975 | 5.438 % |
| 16 | 102,831 | 10,362 | 10.077 % |
| 8 | 14,280 | 1,869 | 13.088 % |
| 4 | 113 | 38 | 33.628 % |

Priced, the copy loses to the mixture it was meant to replace -- at **every** depth:

| depth | `eps_d` from cal | escaped copy, bits/byte | `gated`, bits/byte |
|---|---|---|---|
| 1024 | 0.00237 | 0.0485 | **0.0336** |
| 32 | 0.05240 | 0.6705 | **0.5273** |
| 16 | 0.10114 | 1.0498 | **0.8134** |
| 8 | 0.12500 | 1.2920 | **1.0297** |
| 4 | 0.22222 | 3.5819 | **3.0053** |
| all copy positions | | 1.4935 | **1.4189** |

A single global escape rate is worse still (1.691 bpb at eps = 0.001, 1.430 at
eps = 0.5). The mechanism is arithmetic: at depth 1024 the mixture already spends
0.0336 bits on these positions -- it is all but certain -- while a wrong copy costs
about **21 bits** and one in 474 of them is wrong. The copy's apparent 0.264 bits/byte
advantage was the price of the risk, left uncharged.

**So the copy channel is not worth building as a separate head.** The mixture with
`lam -> 1` *is* the copy where copying is safe, and it degrades smoothly instead of
catastrophically. What looked like a reason to separate the channels is a reason to
trust the calibrated mixture and spend the effort on the fill positions instead.

### 6b. The actual copy error rate, calibrated per position

Per-depth `eps` was an approximation. `sal5copycal.py` fits
`P(copy wrong | log1p(depth), log1p(width), log1p(winner), log1p(runner_up), eof>0)`
on **cal** and applies it once to **test**.

**Actual error rate: 7.2857 %** (16,315 of 223,932 copies); mean predicted 8.85 %. The
estimate is monotone but compressed -- it under-predicts the safe tail and over-predicts
the risky one, so it orders positions well and prices them conservatively:

| decile | predicted | observed |
|---|---|---|
| safest | 1.22 % | **0.04 %** |
| 5 | 7.59 % | 1.21 % |
| 9 | 14.83 % | 18.06 % |
| riskiest | 17.20 % | **31.71 %** |

Operating points, copy permitted only where the estimate is below `tau`:

| `tau` | copies | realised error | bits/byte | versus `gated` |
|---|---|---|---|---|
| 0.005 | 1,961 | **0.00000** | 1.4189 | **0.0000** |
| 0.01 | 9,099 | 0.00011 | 1.4189 | 0.0000 |
| 0.05 | 77,553 | 0.00174 | 1.4194 | +0.0005 |
| 0.50 | 223,932 | 0.07286 | 1.4714 | +0.0524 |

**The best operating point gains exactly nothing, and it is reachable: 1,961 copies with
zero errors, and the bits/byte does not move.** The reason is not the escape price -- it
is that the copy carries no information the mixture does not already have. Both are
computed from the same histogram, so they are reliable in the same places: where the copy
is safe the mixture already spends 0.03 bits and there is nothing to win, and where the
mixture spends a bit the copy is 10-30 % wrong. Reliability and headroom are driven by
the same feature, and they run in opposite directions.

The ceiling confirms it. A *perfect, free* copy at all 223,932 copy positions would take
1.4189 to 1.1550 -- the 0.264 bits/byte in §6 -- and no reachable operating point gets
any part of it, because the positions that can afford the risk are the positions that
had nothing to save.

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

## 10. The next design: what survives of the copy/fill split

**Read together with §6a, which was measured after this section was first written and
refutes its first recommendation.** The copy channel is *not* worth separating: priced
per depth it loses to the mixture at every depth (1.4935 vs 1.4189 bits/byte), because a
1-in-474 wrong copy at depth 1024 costs ~21 bits while the mixture spends 0.0336. What
survives from the split is the *fill* half:

The measurement says the two jobs are different and should stop sharing a probability
distribution by construction:

* **copy channel** -- the index's dominant class, closed form, no neural parameters.
  223,932 of 524,288 positions (42.7 %) are in `singleton`, where `gated` still spends
  0.6179 bits/byte and `gated_x` spends 0. Nothing needs to be learned to emit these.
* **fill channel** -- the neural controller. 443,317 positions (84.6 %) are `fork`, where
  the archive offers many candidates and the controller does the work (`gated` 1.4637,
  and the exact walk buys only 0.0980 there). The 48 `empty` positions are pure fill.

Three things follow, in order of how cheap they are:

1. **Price the escape.** `p = (1-eps)*1[copy] + eps*p_mix`, with `eps` either fixed or
   fitted on `cal`. The cost of a copy is then `-log2(1-eps)` bits and a wrong copy costs
   `-log2(eps)-log2 p_mix`. On the current in-container population the copy is never
   wrong, so `eps` only costs; on a foreign corpus it is the difference between a codec
   and a hope. Report a sweep of `eps` rather than one value, because the right `eps` is
   a property of how well the index matches the corpus, which is precisely what the
   domain-swap experiment measures.
2. **Train the controller on the fill positions.** A model asked to predict every byte
   spends capacity where the archive already knows the answer. A model trained on the
   `fork` and `empty` positions -- given the consultation as an input rather than as a
   competitor in a mixture -- is the "controller that deeply exploits the domain" the
   result points at, and it is a much smaller training problem.
3. **Learn the copy/fill decision** instead of thresholding it. `hist.max == width` is a
   hand-written rule chosen before the measurement; the gate's fitted weight on
   `log1p(width)` (3.5594, the largest of the three) says the decision is learnable, and
   a controller with the histogram in hand should be allowed to make it.

The reason this is a separation and not a hack: a language model trained on a corpus is
already a memoriser of that corpus. The copy channel just does the memorisation exactly,
and charges nothing for it when the archive is authoritative. What must stay honest is
the label on the population -- which positions were inside the index -- and the price of
being wrong, which is `eps`.

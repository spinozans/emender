# The gate ships; showing beats injection; and the read-channel bet is closed

Two lanes of the product wave, held-out, paired ids, frozen Qwen3-8B. The `unify` lane
completes the end-to-end numbers; these are the component results that determine the
product's shape.

## 1. The presence gate passes both pre-registered criteria — it ships

A single inference-time feature — **entity coverage**: the share of the question's named
entities present in the retrieved block — at one dev-tuned threshold (full coverage;
the next lower observed value is 0.857):

| stratum | always-show vs no-store | **gate vs no-store** | criterion |
|---|---|---|---|
| present (n=150) | +3.33 | **+3.33 [−1.33, +8.67]** | keep the gain: **PASS** (point-identical) |
| absent (n=122) | **−8.20 [−14.75, −2.46]** | **+0.82 [0.0, +2.46]** | remove the harm: **PASS** (CI upper bound 0.0) |

The mechanism is exactly where the spec said to look: **refusals**. Always-show turns
2.46 % → 32.79 % refusals on absent items; the gate shows only 44/122 absent items and
their refusal rate is 9.84 %. All **12** EM-harmful flips (model had it from memory, the
passages made it decline) fall in the **silenced** 78; **zero** in the shown 44.

BM25 score was measured as a gate feature and is useless (dev cost identical to
always-show): retrieval score measures "did we find something", not "is it about the
question". Entity coverage measures the latter. **The product's safety property costs one
string-set intersection per question.**

## 2. Showing beats injection by +8.0 EM — and the read-channel bet is closed

On identical present-stratum items (n=75), same retrieved passages, same host:

| mechanism | EM | containment | F1 |
|---|---:|---:|---:|
| **SHOW** (passage in prompt, dev-selected template) | **12.0 [6.44, 21.26]** | **30.7** | 26.0 |
| COPY (verbatim commit, single-occurrence rule) | 5.3 | 6.7 | 15.4 |
| INJECT (learned writer, session-grounded evidence) | 4.0 | 6.7 | 15.6 |
| no delivery | 5.3 | 6.7 | 15.4 |

**SHOW beats INJECT +8.0 [+1.33, +16.0]** (CI excludes 0) and is the only mechanism that
moves containment (+24.0 points) — the only one that delivered the passage's *content*.

**COPY fired 0/75** for a measured structural reason: the model never produced a
passage-native tail over 32 bytes, and the commit rule needs half of a ≤1000-byte context.
Copying remains what it always was: perfect for long verbatim continuation, structurally
unreachable for short answers.

**INJECT is the important negative.** The writer trained properly — held-out passage-
transcription CE fell 2.2926 → 2.2213 (−3.1 %), gate-off bit-identical on 75/75 items,
262,338 parameters — **but the learned skill did not transfer to answering**: writes fired
on 36.6 % of steps, changed 26/75 trajectories, and changed **0.00 EM** against its own
gate-off baseline; the passage-shuffle control likewise moved nothing. Pre-registered
D3 ("INJECT lands between") is REFUTED — it landed at the no-delivery floor.

## What this closes

The programme's last open bet was: can the open residual-stream channel
(−0.14307 bpb oracle capacity) be filled with evidence from a possessed document? The
answer is no, for both evidence constructions tried:

| evidence source | delivered |
|---|---|
| Pile similarity votes (consult wave) | −0.00112 bpb, 0.8 % of capacity, unsafe OOD |
| session-grounded passage transcription (this wave) | writer learned transcription, **0.00 EM transfer** |

The channel is open, and nothing we know how to compute is worth carrying through it for
QA. Meanwhile SHOW — a passage in the prompt — moves content by +24 containment points.
**The prompt was the right interface all along; the residual stream was a research
question, and it has been answered.**

## The product that follows (unify lane completes the numbers)

retrieve (BM25, 0.15 ms) → gate (entity coverage, CPU) → SHOW (dev-selected template) →
answer. Expected end-to-end: ~3.2 s/question, present-stratum gain kept, absent-stratum
harm zero. What ships Monday is this pipeline; what does not ship is COPY and INJECT.

---

# UPDATE: the unified product, measured end-to-end — and the reviewer's correction

Lane `unify` ran the full pipeline fresh on all 272 paired ids, twice: **retrieve (BM25
top-3 over the possessed store) → verify (verbatim-in-store, exact index) → gate
(entity_cov ≥ 0.92855, decisions asserted equal to the gate lane's recorded run 272/272)
→ SHOW (len2 template)**. Latency **2.12 s median end-to-end** (CPU head 20 ms), A/A
272/272 identical, one fully traced worked example on disk.

## The honest pooled number — the reviewer caught the flattering comparator

The "+4.04 vs best single arm" headline used always-show as "best single", but pooled,
**the best single arm is no-store** (~12.1 EM; always-show's absent harm drags it to
~10.3). The honest comparison:

| comparison | delta | CI | CI-excluded? |
|---|---:|---|---|
| product vs always-show (pooled) | +4.04 | [+0.74, +7.35], p=0.027 | yes |
| **product vs no-store (pooled)** | **+2.21** | **[−0.74, +5.15], p=0.21** | **no** |

The pre-registered criterion still passes (CI lower −0.74 ≥ −1.0), so the verdict is
robust — but the product's pooled edge over simply answering from memory is **+2.2
points, not yet CI-excluded**. Its value is conditional, exactly as the design intends:

- **present stratum (you possess the material): +3.33 EM** [−1.33, +8.67], kept exactly;
- **absent stratum: the −8.20 harm of naive retrieval is gone** (+0.82 [0.0, +2.46]).

Since the product's premise is possession, the conditional gain is the product's value;
the pooled claim would need a second substrate to be CI-excluded.

## The weakest claim, and its falsifier (stated by the reviewer)

"Absent-stratum harm removed" rests on **1 win / 0 losses among the 44 shown absent
items** — the bootstrap CI is degenerate, landing exactly at 0.00, so the pass is one
criterion-width wide. **Exact falsifier:** any re-run in which ≥2 of those 44 lose EM vs
no-store — SC-2/C3 fail and the product falls back to always-show + warning. The
benign-shown-absent property is a **single-substrate measurement, not a law**.

## The composition test, honestly labelled

The original pre-registration (mechanism composition: SHOW+COPY+INJECT) was superseded
mid-run by the parent's steering, before any measured row existed, via an auditable
amendment. What shipped is a **policy-level composition provably identical to the gate
lane's arm (c) — 272/272 reproduction**. So the "good parts do not compose" law got no
fourth instance, but it was also never actually tested: the pooled win is entirely the
gate's absent-stratum fix re-measured end-to-end.

## What ships

**BM25 top-3 → verbatim verify → entity-coverage gate → SHOW**, 2.12 s/question, A/A
272/272, never-hurts property measured (fragile margin, see falsifier). What does not
ship: COPY and INJECT (measured out). Open margin: the pooled-vs-memory claim needs one
more substrate; the absent-harm claim needs a re-run to survive its own falsifier.

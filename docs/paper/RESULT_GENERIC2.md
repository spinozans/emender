# Generic, take two: the machinery is generic; the benefit is not uniform — and the wave itself failed its one-threshold premise

Pre-registered verdict rule applied exactly as written. The first line of the `dose`
receipt: **GENERICITY IS FALSE at these settings.** All three clauses failed: task
indicators beat coverage-only in LOTO (−4.62 vs −23.87); summary at matched coverage 1.0
harms (−0.058) where the other tasks' median is +0.104; and summary needed a retune that
the frozen threshold did not deliver. No cell was silently retuned to make a number work.

## The per-task table (one pipeline, no task words in any package source)

| task shape | with store (possessed) | mechanism of the outcome |
|---|---|---|
| **continuation** | **+0.757 bpb [+0.697, +0.818]**, 48/48 docs, p=7e−15; bpb 0.853 → **0.096** (−89 %) | retrieval top-1 right 119/120; COPY fires 120/120 present, **all byte-identical to store and truth, model never invoked** (evalx); 97/97 verbatim (dose) |
| **code** | +10.4 pass@1 [−2.1, +22.9] in dose; **0.0 in evalx** — 0 discordant, gate-silenced | the gate's block shape (head-1500 bytes) never carries a deep context's tail terms, so the gate stays closed **despite retrieval being right** — a representation failure, recorded as a genericity failure |
| **extraction** | EM **exactly 0.000 everywhere**; containment **+11.3 to +14.6 pp** | the knowledge arrives; EM is formatting-dead without the removed cue — the trim-law prediction, confirmed |
| **summary** | **harm** (−0.058) at coverage 1.0 | showing retrieved blocks before a compress-then-write request hurts; needs a different policy, not a different threshold |

Mismatch controls held: gate fires ~0, no harm.

## The wave's own uniformity failure (found by the reviewer)

The genericity test's premise was ONE threshold tuned once and frozen everywhere. The
reviewer found **three**: core 0.63965, evalx 0.54775, dose 0.400 (a containment fallback
after the EM curve came up flat) — plus a gate-function divergence (evalx fail-open on
empty tails, core and dose fail-closed). Core's "no second value exists anywhere" is
true in its lane and false at wave scope. The verdict's mechanisms are structural rather
than threshold artifacts (extraction's metric deadness and summary's harm do not move
with tau), but the claim "one policy, uniform across tasks" was not operationally
achieved, and this is recorded as a failure of the test itself, in the test's record.

## The per-document law that survived

Benefit is positively predicted by realized coverage per document: pooled
**r = +0.347 [+0.288, +0.402], n = 384** — the dose-response is real at the item level.
What coverage cannot explain is the *shape* of the response: the same delivery is an
89 % bit-reduction on continuation, a metric zero on extraction, and harm on summary.
**The task label is the missing variable, and it is not a nuisance covariate — it is the
finding.**

## What "generic" would take, stated as engineering, not hope

1. A block representation that carries deep-context tail terms (the code cell's gate
   closed because head-1500 never contains them — retrieval was right, the gate's view
   of the block was wrong).
2. Per-shape delivery policies, honestly named: SHOW for read-then-continue, the span
   cue as a documented formatting add-on for extraction, never-show for compress-then-
   write. One gate threshold cannot serve these; the test just proved it.
3. The machinery — index, retrieval, verification, copy rule, trace — is genuinely
   task-free (grep count 0, verified by the reviewer on every package source) and
   reusable as-is.

## The two numbers that matter

- **+0.757 bits/byte on continuing a document you possess** — the largest measured
  effect in this programme, from machinery with no task words in it.
- **Task label explains what coverage cannot** — the honest, final answer to "is it
  generic": the machinery yes, the single policy no, and now with the specific reason
  per task shape rather than an assertion.

# Task-level accuracy: the live archive on benchmarks — result (2026-12-06)

*Does attaching the archive change task accuracy? Lane `tasklift3` (closed).
Receipt: `/mnt/nvme2n1/erikg/emend/tasklift3/RECEIPT.md`. Companion:
`ladderacc` (in flight) extends to all five Olmicro rungs.*

## The verdict — not a null: active harm, format-masked

| arm | MMLU (4-way) | LAMBADA (open-vocab) |
|---|---|---|
| frozen | 0.5405 | 0.68698 |
| v2-gate (size-mismatched) | −0.5 pp, within noise | **−29.30 pp** [−30.58,−28.00], p≈0 |
| matched-scale gate | −0.75 pp, within noise | **−45.55 pp** [−46.92,−44.11], p≈0 |

Proper scaling fixes gate calibration; it does **not** make live-archive consult
safe. The matched gate is *worse* on LAMBADA than the degenerate one. bpb
explodes in every archive arm (1.24→119–227 on MMLU; 0.31→29–33 on LAMBADA).

## The errors, concretely — and what "witnessed" really meant (2026-12-06)

Direct container queries settle why the archive destroys LAMBADA. A sample
item (prompt ends "…his mouth curved in a confident grin, I don't care
about", gold " signs"):

| query (xsa --count on pile-head100.sxi2) | occurrences in 100 GB |
|---|---:|
| "his mouth curved in a confident grin" | **0** |
| "curved in a confident grin" | **0** |
| "I don't care about signs" | **0** |
| "care about signs" | 2 |
| "about signs" | 416 |
| "I don't care about" | **9,060** |

**The LAMBADA books are not in the head-100 GB of the Pile at all** — the
book components sit later in the 1.3 TB stream. What the archive "knows" at
these positions is the *cliché*, not the *book*: a generic 4–16 byte context
with thousands-to-millions of occurrences. The winner feature reads those
as deep witness; λ saturates; the mask commits to the corpus's modal
continuation of a common phrase ("I don't care about" → the mode is "it"/
"the", not the author's " signs"). The earlier "all 5,153 items witnessed"
was technically true and substantively empty: **witnessed ≠ known; the witness
criterion (any position answered) is satisfied by clichés alone.** This is
the worst possible configuration: enough common phrasing to trigger maximal
trust, no actual content to justify it.

## The mechanism, measured three ways

1. **λ saturation is the failure mode.** Benchmark text is the most-witnessed
   text in any web-scale archive: winner counts exceed anything in the
   calibration distribution, so any positively-weighted winner feature drives
   λ→1.0 at effectively every consult position — host-independently (the
   transferred matched gate saturates identically at 275M and 2.7B).
2. **The winner feature is unbounded; that is the law.** Corpus-transferable
   (ρ=+1.000 across corpora at matched size), NOT archive-size-transferable
   (fit coefficient halves at matched scale, 14.52→7.42 — prediction held —
   but halving cannot bound an unbounded feature). Deployment requires a
   bounded/normalized feature or an explicit λ ceiling.
3. **The MMLU "null" is a format artifact.** The saturated regime destroys
   gold probability (119–227 bpb) yet flips few 4-way verdicts: ranking
   survives when the distractor set is fixed. Open-vocabulary LAMBADA
   collapses on both axes. The scoring-vs-answering divergence is therefore
   **answer-format-dependent**, and the claim is scoped: constrained-choice
   tasks mask archive harm; they do not refute it.

## What could not be answered — reported as such

The witnessed×wrong 2×2 is **unanswerable at 100 GB**: all 5153/5153 LAMBADA
items are archive-witnessed, so there is no un-witnessed contrast. The P2
cell ("archive supplies the missing string") converted 52/1613 frozen-wrong
items while the mask destroyed 2399/3540 frozen-right ones.

## Controls

Gate-zero bit-exact in every arm (scored at every position, sha-verified
gate, 6496 abstentions, +0.000 pp, 0/0 discordant); archive fidelity 6/6 +
serve cross-checks; determinism and path-equivalence receipts throughout;
A/A re-batch floors per benchmark (MMLU MDE 0.83 pp; LAMBADA floor 0.28 pp).

## What the paper may claim (and may not)

MAY: the saturation mechanism and one-line law (unbounded winner feature);
both LAMBADA catastrophes (scaling does not rescue the regime); the
format-conditional divergence; the bit-exact controls. The decision-level
lift (top-1 +1–2 pp, net-right ~2:1, gentest) is a **product-regime**
result — gate fitted at deployment-archive scale — and must not be
conflated with fresh2-fit gates deployed on 100 GB.

MAY NOT: any positive live-archive task effect under the gates tested; any
claim that the MMLU noise refutes archive harm.

**Open, inherited by `ladderacc`:** whether a bounded-trust policy (constant
λ, the kNN-LM baseline; or the original Pile-cal-fitted product-regime gate)
recovers decision-level lift at 100 GB — and whether item-level lift appears
at small rungs where the host's residual is largest.

## The design law the failure implies (2026-12-06)

**Never build on short continuations: common patterns are precisely what the
host already has in hand.** The archive at shallow rungs (d4–8) is a smoothed
n-gram over clichés — millions of winners, a modal next byte — and the neural
host is a *better* generalizer over that same material (measured: Kotava host
0.765 vs archive 0.646; LAMBADA host 0.69 vs cliché mode). At deep rungs
(d≥32) the archive is a *pointer* (interval width 1, vocabgate) — the one
capability the host lacks. Therefore:

- **Mixture is well-posed only where the archive is a pointer.** Where it is
  a distribution (shallow), the mixture averages with a worse generalizer.
- **Winner count is anti-correlated with the archive's comparative
  advantage.** A 4-gram with 9,060 occurrences is a cliché; a 1024-byte
  context with one occurrence is a quotation. The gate's `log1p(winner)`
  feature fires hardest where it should fire least; the depth feature was
  too weak to veto it. The corrected feature is width-reciprocal (or a hard
  depth floor).
- **The generation side already obeys the law** (S3: silent below depth-1024
  + verifiable LCP); the scoring side does not. Same mechanism, opposite
  outcomes: in-corpus text (gentest, net-right 2:1) has plentiful deep
  support — mostly pointer-grade mixture; LAMBADA has zero deep support —
  all cliché-grade, all harm.

## The fix, measured at full n (clichefloor, 2026-12-06)

275M LAMBADA, depth-floored (lambda=0 below rung 32, gate unchanged above),
n=5153: **0.4097 -> 0.4174 = +0.78 pp, CI [+0.5,+1.0], p=1.8e-12; flip ledger
40 gained / 0 lost; bpb 0.630 -> 0.620 (improved).** The pre-registered
prediction was "returns to frozen within noise" -- the actual result exceeds
it: the pointer positions (1.66% of positions, d>=32) carry a genuinely
positive lift while the clich positions stay silent. **The complete arc:
-31.5 pp (saturating gate) -> +0.78 pp with a zero-loss ledger (depth floor),
from one policy line.** Confirmation at 2.7B (2026-12-06, landed): 0.6870 -> 0.6936 = **+0.66 pp**, CI [+0.4,+0.9], p=1.2e-10, **flips 34 gained / 0 lost**, bpb 0.313 -> 0.307 (improved). The law replicates at the top of the ladder: catastrophe (-45.6 pp) becomes a uniformly positive, zero-loss gain under the floor.

# Experiment plan — next set (2026-12-06)

*Gap-closing set following the 2026-12-05/06 session. Priority order; E1+E4
share a lane; E10 begins as soon as E1/E2/E5 land.*

## E1. Floor-keeps-value (completes the design law) — PRIORITY 1

**Question:** does the depth floor destroy the in-corpus compression value it
was meant to protect?
**Design:** Olmicro 275M + 2.7B on standard v2/Pile held-out text (the SAL
measurement setup). Arms: frozen / saturating-gate (banked) / depth-floored.
Report bpb lift and the per-rung value decomposition with the floor on.
**Pre-registered prediction:** the floor keeps the majority but not all —
lift falls from ~35% to ~22–26% (tailshape: d32+ carries 58–66% of savings;
the shallow-rung share is lost). If so, the honest statement is a tradeoff,
not a free win — which motivates E4.
**Cost:** one GPU-lane day; consult walks shared with E4.

## E2. Pile-fit product gate on benchmarks (removes the task-pillar confound)

**Question:** does the *product-regime* gate (Pile-cal-fitted — the gentest
net-right-2:1 configuration, never yet run on benchmarks) saturate on
LAMBADA/MMLU or behave?
**Design:** fit gate4 on Pile cal consulted against pile-head100 (matched
scale by construction); run LAMBADA + MMLU at 275M and 2.7B.
**Prediction:** winner weight small (fit at the archive's own scale) → no
λ≈1 catastrophe; outcome lands between the floor (+0.7 pp) and constant-λ
(−9 pp): within noise or mild harm — still unheld material, so the law says
silence is required regardless.
**Cost:** one cal-walk fit (~2 h) + four arms.

## E3. Pure-copy thinking config (the untested winning combination)

**Question:** pointer-commit + material-only scope, NO mask — does the regime
that wins everywhere else help thinking hosts?
**Design:** Qwen3-8B thinking mode; session archive = task material only;
S3 copy commits only (depth-1024 ∧ LCP≥16 ∧ λ≥½); no mask mixture anywhere.
Tasks 1 (dependency code) + 2 (long-doc QA), frozen vs copy-only.
**Prediction:** commits rare and concentrated at exact material-defined
names; final-answer accuracy no-harm with possible gains on those names;
chains reach answers (no degeneration — mask was the degenerate path).
**Cost:** ~4 h generation lane; frozen rows inherited.

## E4. Width-trust arm (the frequency/distinctiveness law)

**Question:** is width-reciprocal trust the precise law — trust width-1
anywhere (including shallow), not depth?
**Design:** λ = 1 at interval-width 1 (pointer), 0 elsewhere; run on LAMBADA
and on the in-corpus text of E1 (same walks).
**Prediction:** LAMBADA ≈ the floor's result (silence + small gain);
in-corpus: **recovers the shallow-rung value the floor loses** (rare
identifiers, deterministic boilerplate) → lift back toward the full ~35%.
If confirmed, width-trust supersedes the depth floor as the shipping policy,
and E6 tests it.
**Cost:** same lane as E1.

## E5. Coverage gate (witnessed-vs-known detector) — analysis-first

**Question:** can a per-document coverage statistic (share of d≥32-supported
positions) detect "the archive holds this domain" before any mixture?
**Design:** compute coverage from banked walk caches across all corpora
(Pile: high; fresh2: high; LAMBADA: ~0; Kotava: low); correlate with the
banked per-document help/hurt deltas; validate on one held-out arm.
**Prediction:** coverage separates helped from hurt documents nearly
perfectly — the moderator the whole 12-06 night implies.
**Cost:** banked-artifact analysis + one small arm.

## E6. Second-host task replication (Qwen3-8B)

Frozen vs depth-floored (or width-trust, per E4's verdict) vs Pile-fit gate
on LAMBADA/MMLU. **Prediction:** floor/width → within-noise-to-positive;
gates → saturation harm replicates. **Cost:** one lane day.

## E7. Elo confirmatory pass

Regenerate + re-judge genpath hybrids and freshgen-copyS3 at 1.4B (or Qwen),
n=30/config. **Prediction:** copyS3 replicates its win; the hybrid loss either
replicates (general claim) or reverses (scope to 2.7B). Decides how the
league's statement is scoped in the paper.

## E8. Lagged session (operator's past/current proposal)

Multi-turn tasks; archive indexes COMPLETED turns (as frozen documents) +
material; never the current chain; copy-commit only (E3's regime).
**Prediction:** multi-turn recall improves; capture impossible by
construction (completed turns cannot feed back into their own generation).

## E9. Redundant-but-correcting stratum

From banked fresh2/Pile arms: items where the frozen host's top-1 is wrong
but the target is archive-witnessed; split by host near-miss (rank 2–5) vs
far. **Prediction:** lift concentrates in witnessed near-misses — the
"archive makes the model exact about what it half-knows" deployment story.

## E10. Assemble the manuscript

Draft the paper from the `RESULT_*` docs once E1/E2/E5 land (they complete
the law's figures). Includes the honest limitations ledger: single-host
cells, two-judge-only evaluation, prefix-not-sample control, small-n Elo.

## Order and dependencies

E1+E4 (one lane) → E2 → E3 → E5 (analysis) → E6 + E7 (replication, E6 tests
the policy E4 selects) → E8 → E9 → E10 continuously. Nothing blocked except
the beyond-100 GB curve (operator indexes).

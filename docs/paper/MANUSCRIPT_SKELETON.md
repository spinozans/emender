# Manuscript skeleton — every claim wired to its evidence

Working title:

> **The interface between a corpus and a frozen model: a measured map of
> retrieval augmentation, and the ceilings that are not the reader's**

Mechanism is prior art (infini-gram, kNN-LM, RETRO, Bakhtin/He); what is claimed
is the *measurements* and the *map*: where the interface pays, where it fails,
and what the failure is made of. `RELATED_WORK.md` carries the credits.

## Abstract (draft, numbers as measured)

> Retrieval augmentation is usually evaluated on a benchmark and reported as a
> score. We instead mapped the interface between a corpus and a frozen language
> model as a physical system: five task families, seven independent optimization
> lanes, and a control for every claim. Four findings organise the results.
> (1) **Placement, not capacity, is the constraint**: an oracle passage is worth
> 3–8× any pipeline we can build, and a frozen model handed the right text at the
> right location performs near that oracle. (2) **Retrieval saturates immediately**:
> raising recall@1 by 12.3 points on SQuAD moved end-to-end accuracy by 0.25.
> (3) **Exact-match metrics measure span discipline, not knowledge** — a 2B model
> beats an 8B one by 23.5 EM while differing by 8 F1, and an instruction that
> improves answer shape by 13 EM on one host *costs* 8.5 on another that already
> spans correctly. (4) **A frozen model cannot verify itself, but an external
> verifier can** — execution lifts code pass@1 from 0.689 to 0.872 on identical
> candidates, yet ranks without creating, so the gain is exactly the pool's
> headroom. We close with the one component the map shows to be missing: a cheap,
> reliable placement function that ranks *sets* rather than passages.

## Contributions

1. **A law with a control**: at the logits an archive *confirms*, through
   retrieval it *informs* (gate fired 0/12 on archive-held gold; 20/20 via
   retrieval). A frozen model cannot be its own verifier (1/12 entropy, 5/12
   logprob, 4/12 majority against 9/12 external).
2. **A metric warning with a mechanism**: exact match is span discipline. Includes
   the reversal — one instruction, opposite signs on two hosts, explained by
   distance from gold span length.
3. **A map of the ceilings** across four task families, each with the identity of
   the limiting component and the size of the prize.
4. **A budget law for context**: retrieval vs stuffing is a curve, not a winner
   (45× accuracy-per-token; stuffing wins accuracy at 39× the tokens; position
   worth +3.7 EM at fixed length).
5. **A general negative**: k is not a set-assembly mechanism. Multi-hop fails from
   *both* directions — present-unread when info is present, absent when it is not.

## Section plan

| § | content | evidence documents |
|---|---|---|
| 1 | Introduction: the score-is-not-a-mechanism problem | this skeleton, `REPORT_2026-12-09_*` |
| 2 | Setup: hosts, corpora, one frozen scorer, paired protocol | `RESULT_SQUAD.md` §1, `AUDIT_TOKEN_MASK_DEFECT.md` |
| 3 | **What the interface is**: confirm vs inform; gate behaviour | `RESULT_INFORM.md`, `RESULT_RETRIEVAL_VS_VERIFICATION.md` |
| 4 | **Reading**: what limits a task model — span discipline | `RESULT_SQUAD_OPT.md`, `RESULT_PACKAGE.md` |
| 5 | **Selecting**: saturation, and the 100 GB collapse | `RESULT_SCALE.md`, `RESULT_SQUAD_OPT.md` §retrieval |
| 6 | **Verifying**: external verifiers, and where they stop | `RESULT_CODE_VERIFIER.md` |
| 7 | **Budgeting context**: retrieval vs stuffing, position, sets | `RESULT_LONGDOC.md`, `RESULT_MULTIHOP.md` |
| 8 | **Generation**: what continuity requires, and the rule that ships | `RESULT_GENERATION.md`, `GENERATION_FIX.md` |
| 9 | **Compression**: the archive as a prior over bytes | `PAPER_CORE.md`, `RESULT_POSTCUT.md` |
| 10 | Threats to validity, and twelve corrections we made to ourselves | every `RESULT_*` correction block |
| 11 | What the map says to build next | `PLAN_MEM_ATTENTION.md`, `PLAN_NEXT_EXPERIMENTS.md` |

## The four laws, with their falsifying controls

| law | headline | control that could break it | status |
|---|---|---|---|
| **Confirm ≠ inform** | archive at the logits fires 0 times on gold it holds; through retrieval, 20/20 | gold *in* archive vs gold *retrievable* — arms byte-identical | holds |
| **No self-verification** | entropy 1/12, logprob 5/12, majority 4/12 | external execution 9/12, then +18.3 on code | holds |
| **EM = span discipline** | 2B (76.5) > 8B (53.0) at 8 F1 apart | instruction reverses sign by host span length | holds, sharpened |
| **Saturation then collapse** | +12.3 recall@1 → +0.25 EM; at 100 GB recall@3 → 0.03 | larger corpus, second recall ladder, held-out pool | holds |

## Figures (each already has its numbers)

1. **The EM budget** — 41 of 47 missing SQuAD points are span production, 1.3 retrieval, 1.2 ranking. (Waterfall, from `RESULT_SQUAD_OPT.md`.)
2. **Retrieval saturation** — recall@k curves for 10 variants; e2e flat line overlaid. (`RESULT_SQUAD_OPT.md`.)
3. **The 100 GB collapse** — `accuracy = 0.247 × recall@3`, points over four index tiers; locate-budget line at 10.5 h/query. (`RESULT_SCALE.md`.)
4. **Context budget curve** — EM vs tokens for stuffing/retrieval/hybrid/oracle, with the gold-anchored point. (`RESULT_LONGDOC.md`.)
5. **Instruction reversal** — EM change vs host's native span length, three hosts, gold line at 2.00. (`RESULT_PACKAGE.md`.)
6. **Verifier boundary** — pass@1 vs pool diversity, instruct vs base protocol. (`RESULT_CODE_VERIFIER.md`.)
7. **Ladder capability law** — `rel = 28.44 + 7.61·bpb`, R² 0.9998, five sizes. (`RESULT_OLMICRO_SCALING.md`.)
8. **Compression across the cutoff** — lift doubling post-cutoff, Pile control. (`RESULT_POSTCUT.md`.)

## What must be added before submission

- **One clean thinking-model result** — the only route closed by a defect rather than a measurement; needs the corrected token interface.
- **A real global index at >100 GB** — turns law 4's collapse into a fix, and is the concrete form of "build a placement function."
- **MuSiQue at full n** with hop-stratified CIs (400 done; the 4-hop cell is small).
- **A per-host instruction calibration table** generalised beyond three hosts (the reversal needs \(n \ge 6\) hosts before it is a law rather than a pattern).

## Standing rule for the writing

Every claim in this paper is stated with **the control that would falsify it** and
**the correction it forced**. Twelve of our own claims were wrong during this
programme; they are in the record, and the paper is stronger for being the kind of
document that can be wrong out loud.

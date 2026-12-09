# Why the copy gate never fired: the rule was wrong, not the idea

The generation work earlier in this programme kept reporting that the archive gate
"fired zero times" on material the archive held. The conclusion drawn at the time was
that an exact-match archive **confirms but cannot inform**. That conclusion was too
strong, and this measurement shows why.

## What was measured

Lane `agreement`. Held-out text, **document-disjoint from the index**, 14,040 cut
points per window size, identical positions across windows (paired design). The index
holds 72 MB of the same collection. A cut point is scored correct when the archive's
plurality continuation matches the true continuation over 32 bytes.

| context W | **uniqueness** rule (`occ == 1`) | **agreement** rule (`occ >= 2`, all agree) |
|---|---|---|
| 64 B | 0.70% coverage, **73.5%** precision (72/98) | **3.32%** coverage, **99.14%** precision (462/466) |
| 256 B | 0.21% coverage, 82.8% precision (24/29) | **2.76%** coverage, **99.74%** precision (386/387) |
| 1024 B | 0.10% coverage, 92.9% precision (13/14) | **1.47%** coverage, **100.00%** precision (207/207) |

Paired coverage difference at W=64 on identical cut points: **+2.62 pp, 95% CI
[1.90, 3.39]** (bootstrap over held-out documents, 2,000 resamples).

## The finding that matters

**The uniqueness rule never reaches 99% precision at any window.** At the bar where
copying is safe, it has *no operating point at all* — and at its own operating point it
is both rarer (0.70% vs 3.32%) and wrong **four times as often** (26.5% vs 0.86%).

So the earlier "the gate fired zero times" results were not evidence that a verbatim
archive cannot inform. They were evidence that **the rule being used was the wrong
rule.** Requiring a passage to appear in exactly one place across an entire corpus is
a property almost nothing has; requiring many appearances to *agree* is a property
ordinary text has often.

## Honest bounds

- 462/466 gives a 99% lower bound well below "perfect"; the measured precision is
  99.14%, not 100%, except at W=1024 (207/207, whose Clopper-Pearson lower bound is
  about 98.2%).
- **97% of cut points find nothing at all** at W=64 even in-distribution. Silence
  dominates, which is the safety property working — and also the ceiling on how much
  copying can ever help.
- A fast production judge was **not** built. The precision result does not depend on it,
  and the slow reference judge is what produced the curve.

## What it changes in the design

The copy-or-write switch should be **agreement-based**, and the decision boundary is
now a measured curve rather than an intuition. Combined with
`RESULT_ARCHIVE_INTERFACE.md` (an instruction literal at the prompt tail makes the copy
path unreachable) , the two constraints on the copy path are:

1. **end prompts in archive-native text** — 0% vs 96.8% reachability;
2. **fire on agreement, not uniqueness** — 0.70% vs 3.32% coverage at 99% precision,
   with the uniqueness rule having no point at that bar.

## The structural limit on short answers (found while building the five-task rig)

**303 of 400 QA items cannot use the copy path at all**, because the gold answer is
shorter than the 16-byte minimum copy length. A two-word answer is ~12 characters; the
copy floor exists so that a copy cannot be a lucky two-word coincidence.

This is arithmetic, not a defect, and it has a consequence for any genericity claim:

> **Copying serves long-form continuation. It cannot serve short-answer extraction.**
> Those tasks fall to the write path, where a *different* mechanism applies — output
> shaping (the reply cue and framing sentence are worth +31 EM there).

So the programme has **two mechanisms, not one**:

| mechanism | serves | evidence |
|---|---|---|
| copy-or-write over an archive | continuation: prose, code, long-form | 96.8% reachable with archive-native tails; 3.32% of cut points copied at 99.14% precision |
| output shaping | short-form extraction | 40 -> 71 EM from template wording alone; trim law r = 0.991 |
| both fail | short answers with no archive tail | the interface severing in `RESULT_ARCHIVE_INTERFACE.md` |

Any pre-registered claim of the form "benefit tracks archive coverage across all tasks"
must be restricted to tasks **where the copy path is reachable**, or it will be refuted
by a task whose answers are simply too short to copy. That restriction is stated here
before the five-task run reports.

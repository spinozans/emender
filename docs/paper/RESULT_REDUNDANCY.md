# Copying needs redundancy, not coverage — and real text has almost none

The non-circular replacement for the invalidated v1 dose-response. Real document pairs,
real store, coverage computed **without seeing the answer**. 7 cells, 78 items over 27
real document pairs, cluster-bootstrapped CIs, 13,696 copied bytes with 0 verbatim
failures.

## The table

| task | condition | coverage | **fire** | gain [95% CI] |
|---|---|---:|---:|---|
| continuation | material in store | 1.000 | 1.000 | **+1.000 [+1.000, +1.000]** |
| continuation | 50% withheld | 0.569 | 0.549 | +0.549 [+0.353, +0.731] |
| continuation | nothing in store | 0.000 | 0.000 | +0.000 |
| **continuation** | **fully present, but appears only ONCE** | **1.000** | **0.000** | **+0.000** |
| short-answer | 100% / 50% / 0% | 1.000 / 0.519 / 0.000 | **0.000** | **+0.000 in all three** |

## Coverage is refuted; firing is the mechanism

Two cells sit at identical coverage of 1.000 and deliver **+1.000** and **+0.000**. The
only difference is whether the material appears in **two agreeing places**. So:

| predictor | result |
|---|---|
| coverage | r = +0.379 [-0.295, +0.921]; LOCO R² **-0.589** |
| **firing** | **r = +1.000**; LOCO R² **+1.000** |
| task identity | LOCO R² **-0.361** |

And this is not merely a restatement of the treatment, because the control cell breaks the
identity: every item that did not fire gained exactly **0.000** and is **byte-identical to
the no-store run (205/205 rows)**. Firing is not where the gain is measured; it is where
the gain *is*.

## Why it is a structural ceiling, not a tuning problem

The corpus's own redundancy was measured directly:

| quantity | value |
|---|---:|
| documents sharing >=1,128 verified repeated bytes | **0.42%** |
| documents carrying any repeated 64-byte phrase | 13% |
| document pairs that are byte-identical (unusable by a content-idempotent archive) | **63 of 528** |

**Real text almost never repeats itself at the length a verbatim copy needs.** The
continuation pool that could be tested at all was skewed to GitHub boilerplate, and the
lane said so unprompted.

## Short answers have no channel at all

The short-answer prompt tail occurs **0 times across all 54 store documents in all five
conditions**. Fire is zero by structure, not by threshold. This is the same result as
`RESULT_COPY_RULE.md` (answers below the 16-byte floor) and
`RESULT_ARCHIVE_INTERFACE.md` (instruction literals sever the tail), now reproduced on a
real store.

## The claim this supports

> **Verbatim copying is not a general-purpose augmentation. It is a mechanism for corpora
> made of boilerplate — code templates, licences, logs, repeated passages — where the
> same long string appears in more than one place. Ordinary prose does not qualify.**

So the two mechanisms separate cleanly:

| mechanism | requires | generality |
|---|---|---|
| copy verbatim | corpus repetition (~0.4% of real documents) | narrow; perfect where it applies |
| retrieve + read + shape the output | a passage and a well-shaped prompt | general; 40 -> 71 from shaping alone |

The v1 claim ("benefit tracks coverage") is dead. The truthful claim is narrower and
survives its own control: **the copy path is exactly as useful as the corpus's redundancy,
and that is measurable before you deploy it.**

## Honest limits

27 document pairs, one host, one seed, a 495 KB in-process store rather than the 1 GB
index route, and a selected continuation pool. The lane refuted its own P4 as worded
(13% of documents carry a repeated 64-byte phrase, not the predicted <5%). These are
enough to kill the coverage claim, which is what they were needed for; they are not
enough to size the effect precisely.

## What is left open

**Whether retrieve-and-read can use single-occurrence real documents** — i.e. the general
mechanism. That is a different mechanism and must be pre-registered as such.

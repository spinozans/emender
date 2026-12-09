# Multi-hop does not transfer: wider context REVERSES

## MuSiQue cross-check: the same shape, the OPPOSITE cause

`dgslibisey/MuSiQue` validation, stride sample (every 6th row) -> 400 questions,
hop mix **209 two-hop / 124 three-hop / 67 four-hop** (the first 400 rows of that
release are 100% two-hop, so a head slice would have hidden the 3- and 4-hop
questions — measured, then avoided). 20 candidate paragraphs, **2.65 supporting
paragraphs on average**, 76.8 sentences per question.

| arm | EM | F1 | support P | support R |
|---|---:|---:|---:|---:|
| frozen | 4.00 | 11.96 | - | - |
| **top-1** | 12.75 | 22.53 | 0.595 | 0.225 |
| labelled top-3 | **13.75** | 23.25 | 0.407 | 0.390 |
| labelled top-5 | 11.75 | 22.19 | 0.334 | 0.502 |
| oracle | 33.00 | 49.14 | 1.00 | 1.00 |

Paired: top1 -> top3 **+1.00** [-2.32, +4.32] p=0.66 (a wash); top3 -> top5 **-2.00**
[-4.59, +0.59]; frozen -> oracle **+29.00** [+24.19, +33.81].

**The shape replicates; the mechanism inverts.** In HotpotQA, k=3 failures are
**70% present-unread** — the answer is in the context and extra passages distract
from it (a reading problem *created* by width). In MuSiQue, k=3 failures are
**66% absent** — the answer is not in the context at all, because you must place
2.65 paragraphs among 20, and BM25 + pointwise rerank puts *all* golds in the
top-3 for only **25.5%** of questions (any gold: 76.7%). And k=5 does not fix it
(-2.00 EM against k=3).

### The general statement

> **k is not a set-assembly mechanism.** The recipe's only tool for assembling a
> required *set* of passages is a wider top-k, and a pointwise "does this passage
> contain the answer?" reranker cannot rank a set. Where the needed information is
> present, width buys distractors; where it is absent, width fails to buy the
> complement. Either way width never wins on multi-hop.

This supersedes the earlier "distractor similarity" reading recorded above: that is
the HotpotQA half of the story only. **Multi-hop needs a coverage-aware or
set-scoring retrieval step, not a larger k.** The enormous oracle gaps (+19 to +21
EM above top-3 in both datasets) are the size of the prize for whoever builds it.


## (2026-12-08, HotpotQA distractor, Qwen3-8B frozen, n=400)

## Why this test

SQuAD left an offhand generalisation: labelled multi-passage context helps
(5 passages beat 1). Multi-hop QA is where that claim should be strongest — the
answer needs two passages. It is where the claim breaks.

## Result

| arm | EM | F1 |
|---|---:|---:|
| frozen (question only) | **13.75** | 23.23 |
| **top-1 passage (reranked)** | **38.75** | 51.32 |
| top-3, labelled | 35.25 | 51.59 |
| top-3, numbered differently | 34.50 | 53.28 |
| top-5 | 34.00 | 50.34 |
| oracle: both gold paragraphs | 49.00 | 66.00 |
| oracle + wider surrounding context | 58.75 | 73.64 |

Replication block on a disjoint sample (n=36): frozen 11.11, top-1 36.11,
top-3 22.22 — same ordering.

## Three findings

1. **Retrieval helps enormously**: 13.75 -> 38.75 EM, **+25 points**. Consistent
   with the law that retrieval informs where the model lacks the content.
2. **Wider context HURTS, in exact reversal of SQuAD.** On SQuAD five passages
   beat one (35.75 vs 27.50); on HotpotQA one beats three beats five
   (38.75 > 35.25 > 34.00). The mechanism is in the task construction: distractor
   paragraphs are topically SIMILAR, so each added passage is another
   plausible-looking wrong answer rather than another chance at the right one. On
   SQuAD, extra passages were additional chances; here they are additional traps.
3. **The reader ceiling is much lower.** Both gold paragraphs in hand gives only
   **49.0 EM** (58.75 with wider context), against SQuAD's `EM|kept` of 56-58 on a
   far easier question style. Multi-hop composition is harder for the reader, not
   just harder for retrieval.

## What this means for the recipe

**"Show the top 3 labelled passages" is not a general rule — it is a
retrieval-precision-dependent rule.** It pays when candidate passages are mostly
independent (SQuAD) and costs when candidates are adversarial near-misses
(HotpotQA distractors). A deployment should measure the *distractor similarity*
of its own corpus before widening context; when near-misses are likely, prefer
one passage and a higher-precision reranker.

This also explains why the SQuAD fan-out found "listwise selection over 8
passages" only modestly better than pointwise: the selector is doing the work
that extra context would otherwise undo.

## CLOSE (n=400 + replication, five probes): the break is localised

Width harm is now **significant on a proper replication**: pooled over two disjoint
400-question blocks, top-1 -> top-5 = **-4.88 EM [-8.43, -1.32], p=0.009**.

| arm | EM | F1 | s/q |
|---|---:|---:|---:|
| frozen | 13.75 | 23.23 | 2.61 |
| **top-1 reranked unit** | **38.75** | 51.32 | 2.75 |
| labelled top-3 | 35.25 | 51.59 | 3.45 |
| labelled top-5 | 34.00 | 50.34 | 3.90 |
| oracle (2 gold paragraphs) | 49.00 | 66.00 | 3.14 |
| probe: gold **sentences** only | **49.25** | 66.97 | 2.28 |
| probe: 2 gold + **1 distractor** paragraph | **42.50** | 61.03 | 2.48 |
| probe: top-1 + 110-token budget + yes/no line | **43.25** | 55.66 | 2.67 |

**Where exactly it breaks, measured:**

- BM25 hands the reranker **both** gold paragraphs for **96.5%** of questions — the
  candidate pool is not the problem.
- The pointwise "does this passage contain the answer?" probe **saturates: it ties on
  47% of questions**, so only **42% of gold PAIRS** reach top-3. A pointwise scorer
  cannot order a set.
- **One extra distractor paragraph costs -6.50 EM even with both golds present.**

**Width converts a retrieval problem into a reading problem**: k=1 failures are 68%
*absent*, k=3 failures are 70% *present-but-unread*.

**The sentence units are innocent** — gold sentences alone reach 49.25 against the
gold-paragraph oracle's 49.00 (p=1.0). The recipe's units transfer; its width does not.

## Two free wins

1. **A 110-token budget**: +9.75 EM at ceiling here and +13.5 on MuSiQue.
2. **The span-only convention scored 29 yes/no questions at 0.00**; admitting yes/no
   in the wording takes them to **89.66%**. Twenty-nine questions were answered
   correctly and the metric could not see it — the fourth independent instance of
   "EM measures the convention, not the knowledge."

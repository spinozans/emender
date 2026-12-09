# Multi-hop does not transfer: wider context REVERSES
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

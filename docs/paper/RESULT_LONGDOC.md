# Long documents: stuffing wins on accuracy, retrieval wins on efficiency
## (2026-12-08, NarrativeQA, Qwen3-8B frozen, n=165 partial of 300)

## The trade, measured

| arm | EM | F1 | context tokens | EM per 1k ctx tokens | s/q |
|---|---:|---:|---:|---:|---:|
| frozen (question only) | 1.21 | 10.12 | 0 | — | 2.67 |
| stuff 256 | 3.64 | 12.87 | 259 | **14.0** | 3.33 |
| stuff 2048 | 5.45 | 14.51 | 2,051 | 2.7 | 3.72 |
| stuff 8192 | 9.09 | 22.88 | 8,108 | 1.1 | 5.23 |
| stuff 8192 from the MIDDLE | 3.77 | 15.67 | 8,195 | 0.5 | 5.05 |
| **stuff 32768** | **10.30** | 27.82 | 30,316 | 0.34 | 11.04 |
| **retrieve (sentence units)** | 4.85 | 16.08 | **319** | **15.2** | 3.40 |
| hybrid (chunk then sentences) | 6.06 | 21.26 | 2,278 | 2.7 | 3.91 |
| oracle passage (n=74) | 27.03 | 42.30 | 185 | 146 | 2.26 |

On the 74 questions whose answer is locatable in the document: frozen 2.70 EM,
stuff 8192 **18.92**, stuff 8192-middle 7.04 — the same position effect.

## Four findings

1. **Stuffing is NOT monotone (corrected at full n=300).** An earlier n=165 read
   suggested 32k (10.30) beat 8k (9.09); at full n it reverses: **8k = 9.67 vs
   32k = 8.67**. Stuffing saturates around 8k and then slightly degrades. Small-n
   again.
2. **Retrieval is ~45x more token-efficient** (15.2 vs 0.34 EM per 1k context
   tokens) and reaches 47% of 32k-stuffing's accuracy with 1% of the context.
3. **Position matters as much as quantity**: the same 8k taken from the middle
   scores 4.47 against 9.67 from the start.
4. **THE PLACEMENT EXPERIMENT (n=134, answer locatable).** Asked "can stuffing do
   placement's job if handed the location?":

   | strategy | EM | context tokens |
   |---|---:|---:|
   | oracle passage | 28.36 | 210 |
   | **8k anchored at the gold location** | **24.63** | 8,130 |
   | 8k from the document head | 20.90 | 8,130 |
   | retrieval | 6.33 | 327 |

   **Anchoring buys +3.7 EM over head-stuffing** — placement is a real accuracy
   signal. But expressing it by stuffing costs **39x the tokens** for 87% of the
   oracle's accuracy, while retrieval obtains placement for 327 tokens and scores
   only 6.33 because its SELECTION fails. Placement is the valuable signal;
   stuffing can express it expensively, retrieval obtains it cheaply but
   unreliably.
4. **The reader ceiling is low on this task** (oracle 27 EM at n=74), consistent
   with multi-hop: compositional/hard tasks lower the reader's ceiling faster
   than anything retrieval does.

## What this means

There is no general winner between retrieval and stuffing; there is a **budget
curve**, and the right answer depends on how many context tokens you can afford:
- tight budget -> retrieval (45x more value per token);
- generous budget and a long context window -> stuffing, but **start from the
  beginning**, and note that 32k tokens buy 10.3 EM where 8k buys 9.1.

Both are far below the oracle, so on genuinely long-document tasks the binding
constraint is again the reader, not the retriever — the same conclusion reached
independently on SQuAD (41 of 47 missing points are span production) and on
multi-hop (oracle 49 EM).

## Caveat

n=165 of a planned 300 (partial, arms run in one pass over the same questions, so
within-arm comparisons are paired); the lane continues. Population: NarrativeQA
long-document QA; answers are spans.

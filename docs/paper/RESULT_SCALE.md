# Corpus scale: recall collapses from 95% to 0-3%
## (2026-12-08, 100 GB Pile, 292 self-generated questions, gold document known)

## The measurement

Questions were generated from sampled Pile passages (so each has a known gold
document), then retrieval was measured against the **100 GB** corpus:

| retriever | recall@20 of the gold document |
|---|---:|
| BM25 over a 1 GB subsample | **0.000** |
| exact-phrase via suffix index (full 100 GB container) | **0.027** |
| fused (BM25 + phrase) | 0.021 |
| *reference: the same methods on a 1.6 MB corpus (SQuAD)* | *~0.95* |

**The recipe's 95% recall was a small-corpus figure. At 100 GB it is 0-3%.**

## Two distinct failure modes, both structural

1. **Subsampling deletes rather than degrades.** A 1 GB sample of a 100 GB corpus
   contains any given document with probability ~1%, so "BM25 over a sample" is
   not a cheaper retriever — it is a retriever that has removed the answer. Any
   sample-then-search design fails at scale by construction.
2. **Exact phrase matching stops identifying documents.** The suffix index *does*
   see all 100 GB and still reaches only 2.7% recall@20: a matched phrase no
   longer localises a document when millions of documents contain that phrasing.
   This is the distinctiveness law again at corpus scale — multiplicity rises with
   corpus size, so placement becomes non-unique, and a phrase hit stops meaning
   "this document".

## What this means

- **The honest answer to "does this work on 100 TB of text?" is no, not with these
  methods.** Scale requires a real inverted index over the whole corpus (or dense
  retrieval), not a sample and not phrase matching.
- It does not undermine the small/medium-corpus results: deployment corpora
  (152 MB fresh2, a codebase, a document set) sit in the regime where BM25 recall
  is genuinely high, and that is where every positive result in this programme was
  measured.
- It reframes the operator's original intuition correctly: **more corpus buys
  coverage only if you can index and rank it** — and the ranking problem gets
  harder, not easier, as the store grows, for the same reason the cliché trap
  appears: distinctiveness falls with size.

## Caveat

Population: **self-generated questions from Pile head-100GB** (a question written
by the model from a passage, whose answer is a span of that passage). This is not
a standard open-domain QA set; the gold *document* is known exactly, which is what
makes recall measurable at this scale. n=292 questions answered at rung depth.

## The decomposition (final, lane-complete)

| arm | EM | contains | n |
|---|---:|---:|---:|
| ORACLE (gold passage in hand) | **0.247** | 0.767 | 292 |
| RAG (deployed retriever, 3 passages) | **0.003** | — | 292 |
| **RAG conditioned on the gold being among the 3 shown** | **0.241** | 0.793 | 87 |

**Conditioned on the right passage being present, RAG equals ORACLE** (0.241 vs
0.247). The relation `accuracy = 0.247 x recall@3` reproduces every arm, so
**100% of the loss at 100 GB is selection** — the reader is untouched, exactly as
on SQuAD at 60,000x smaller corpus.

`contains 0.767` against `EM 0.247` is the span-discipline law again: the answers
usually contain the right content and miss the exact span.

## The mechanism, quantified

- **Presence was never the problem.** Gold answer strings occur a median of **39
  times** in 100 GB (p90 52,429; max 7.5 million). "Is the answer in the corpus"
  is trivially true; "which document" is the question.
- **Exact phrases rarely reach the gold document.** Only **19.9%** of questions
  share a >=3-token verbatim run with their gold document, and only **9.9%**
  contain a matching seed affordable to locate.
- **The binding resource is the LOCATE BUDGET.** Locating costs 0.174 s per
  occurrence; serving 51% of questions needs ~218,000 locates ~ **10.5 h per
  query.** No sampling or phrase-matching strategy survives that arithmetic.

## Recommendation (the lane's, which I endorse)

**Fixed-cost global index for selection + suffix array for verification.** A
document-level inverted index over the 16.1 M documents (or dense/ANN retrieval),
with the suffix array demoted to exact verification of a handful of finalists.
That split is exactly what this programme's measurements point at from three
directions: retrieval saturates on small corpora, fails on huge ones for
distinctiveness reasons, and the suffix index is a verifier rather than a
retriever.

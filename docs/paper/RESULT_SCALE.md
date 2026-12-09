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

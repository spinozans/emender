# SQuAD v1.1: the substrate, standard metrics, and a working verifier
## (2026-12-08, Qwen3-8B frozen, 8-GPU sharded)

## Why this replaced the 12 invented questions

Every earlier retrieval number was n=12 on a corpus built here with a private
"substance" scorer. SQuAD dev gives 10,570 questions over 2,067 paragraphs,
standard EM/F1, and published baselines — so results are comparable to the
literature instead of only to each other.

## Results (n = 400 questions, sampled by stride)

| arm | EM | F1 |
|---|---:|---:|
| frozen (question only, no context) | 15.8% | 25.2% |
| BM25 top-1 paragraph | 26.8% | 43.8% |
| **BM25 top-20 → model rerank → top-1** | **33.0%** | **54.0%** |

Diagnostics on the same items:

| | rate |
|---|---:|
| gold paragraph in BM25 top-20 (recall) | **95.5%** |
| gold paragraph kept after rerank | **70.2%** |

The same shape as the small-corpus experiments, now with a benchmark behind it:
**retrieval almost always finds the answering paragraph; ranking loses a quarter
of them; reranking recovers about half of that loss.**

## The verifier exists here, and it discriminates 10×

After answering, check whether the produced answer is an exact span of the
passage it was drawn from (whitespace/punctuation-normalised containment):

| | n | EM |
|---|---:|---:|
| answer IS an exact span of its passage ("cited") | 371 | **35.3%** |
| answer is NOT ("uncited") | 29 | **3.4%** |

**10× separation.** This is the reverse of the 12-question result, where every
answer was a single digit occurring thousands of times and confirmation gave
zero signal. The law holds in both directions: **exact confirmation discriminates
in proportion to the distinctiveness of the string.** Numeric answers over a
homogeneous corpus: useless. Spans over a diverse corpus: a real verifier.

Consequence: the answer-fork experiment, which failed because the model could not
grade itself, can now be run with an EXTERNAL verifier — keep the fork whose
answer is actually a span of its own passage. That is the one selection rule we
have evidence should work.

## Reproduce

- corpus/questions: `data/squad-corpus.json`, `data/squad-questions.json` (dev)
- runner: `thinkhost/run_squad.py`, sharded `SHARD`/`NSHARD`; one GPU each
- 8 shards, ~22 GB VRAM per card, 400 questions in ≈4 minutes

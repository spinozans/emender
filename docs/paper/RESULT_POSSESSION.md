# Possession before selection: a 10 GB Pile slice does not contain the material

Measured while building the real-corpus QA test, on the 1/64 container
`c10g-k6.sxi2` (7.8 GB) over `pf-10gb.txt` (10,000,000,000 bytes, verified
byte-identical to the slice the container was built from; 1,606,584 documents).

## The finding

**0 of 2,067 SQuAD source paragraphs are present in the store at >=90% coverage.
Best observed coverage: 0.81.**

| quantity | value |
|---|---:|
| paragraphs with no probe gap, tested | 2,067 |
| paragraphs present at **>=90%** coverage | **0** |
| maximum coverage observed anywhere | **0.81** |
| paragraphs with *any* located text | 18 (100 questions) |
| paragraphs at >=50% coverage | 3 (25 questions) |
| paragraphs effectively absent | 1,970 (9,824 questions) |

Robustness variant (48-byte probes, 8 spread fractions, 11,223 patterns): 43
paragraphs get any hit, and still **0 at >=90%**. A probe-density gap for 79 short
paragraphs is being closed so the zero cannot be attacked on methodology.

## The explanation, and why it is not a bug

Wikipedia (en) is about **4% of this store** — roughly 410 MB, about 133K of the
1,606,584 documents. SQuAD's 2,067 paragraphs come from only about **442 articles**.
Expected overlap of a 10 GB Pile slice with those articles is about **2% of articles**,
which is what is measured.

So the store is behaving exactly as a 10 GB slice of the Pile should behave. A
question whose answer lives in one specific Wikipedia article is a question that a
random 10 GB slice of the Pile almost certainly cannot answer — not because the
retriever is bad, but because **the article is not in the store**.

## Why this reframes the 100 GB claim

`RESULT_SCALE.md` concluded that at 100 GB "100% of the loss is selection", with
recall@3 = 0.027 attributed to ranking and locate budget. This measurement puts
something upstream of that:

> **Possession comes before selection.** You cannot select a passage you never stored.

For SQuAD-shaped questions against a Pile slice, the loss is not primarily ranking. It
is that the collection does not hold the source document. Any claim of the form
"retrieval fails at scale" must first report **what fraction of the test set the store
could answer at all**; without that denominator, a ranking failure and an ownership
failure are indistinguishable.

## A pre-registered prediction, refuted

The lane pre-registered presence of **0.3-5%**. Measured: **0.0%**. Recorded as
**REFUTED**, not re-worded. Presence is an order of magnitude rarer than the most
pessimistic guess.

## Method notes

Presence is computed **without ever searching for the answer**: 64-byte probes are taken
at five spread fractions of each paragraph, and any probe containing a gold answer
string is discarded. A hit counts only if the located bytes equal the probe and the
contiguous match covers >=90% of the paragraph. This satisfies the coverage rule that
invalidated the previous genericity test: **the coverage number never sees the gold.**

## Consequence for the test design

The QA test cannot be run on SQuAD against a Pile slice, because there is no PRESENT
stratum to measure. It is instead run on document collections that genuinely hold the
source documents — HotpotQA / MuSiQue / 2Wiki / NarrativeQA ship their own paragraphs and
stories — with answers appearing as prose inside documents rather than as stored
prompt+gold pairs, and with whole documents withheld to create the absent stratum. The
10 GB Pile is retained as the **hostile store** for the same questions, where the
prediction is no gain and no harm.

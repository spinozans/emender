# The archive informs — through retrieval, not through the logits
## (2026-12-08, Qwen3-8B, corrected stack)

## Result

Same corpus, same model, same 20 questions; only the *interface* differs.

| arm | what it does | exact reproduction |
|---|---|---:|
| frozen | question only | **0 / 33** (paired baseline, 33 rows) |
| logits consult | pointer-gated mixture/commit at the output | **0** — gate fired **0 times** in every chain |
| **retrieve → insert → copy** | suffix index finds the span, span goes in the prompt, instruction says *copy exactly* | **20 / 20 exact, 20 / 20 normalised** |

Item-level: every one of 20 items, across 10 modules, reproduced the requested
definition character-for-character (8-122 output tokens; medians: 8 tokens for a
constant, ~100 for a class body).

## Comprehension, not transcription (paired, 20 items)

Same modules, same invented constants, but the question now requires **reading a
value and computing** it: *"using the value defined in the excerpt, what is
`NAME * 3 + 1`?"* The answer appears nowhere in the material, so copying is
impossible.

| arm | exact answers |
|---|---:|
| frozen (no excerpt) | **0 / 20** — guesses: 4879, 43, 1000, 43, 43, 49 … |
| **retrieve → insert** | **18 / 20** (3-4 output tokens each) |

The two misses are arithmetic slips, not retrieval failures: `dep06` answered 69
for `3*23+1` (dropped the +1), `dep14` answered 30 for `3*59+1`. Both had the
constant in front of them.

**This is the strongest result in the programme on a task metric**: a frozen host
that cannot know these constants at all moves to 90% correct when the archive
supplies the passage — and the mechanism is retrieval plus reading, not
transcription.

## What this establishes

**The archive can inform.** The earlier claim — "an exact-match archive confirms
but cannot inform" — is true only of the *logits-level consult*, whose gate is
anchored on bytes the model has already produced. Routed through retrieval into
the prompt, the same index supplies facts the host does not have, and the host
transcribes them exactly where it previously confabulated (`BRAID_SEED = 1024`
with `= 7` in context, in the broken variant).

## Natural-language retrieval over a real corpus: the mechanism is perfect,
## retrieval is the bottleneck (corrected 2026-12-08, twice)

Same pipeline, prose questions, 2.5 MB of project receipts, 12 questions paired
against frozen. Scored on **substance** (every number/identifier of the gold must
appear in the answer), because the model paraphrases and a gold-substring test
scores correct answers as failures — that mistake produced two wrong tables
before it was caught, and both are recorded here rather than quietly replaced.

| arm | substance-correct | (gold-substring) |
|---|---:|---:|
| frozen | **0 / 12** | 0 / 12 |
| phrase retrieval (hand-rolled) | **3 / 12** | 2 / 12 |
| **BM25 retrieval** | **7 / 12** | 5 / 12 |
| **oracle retrieval** (chunk known to contain the gold) | **12 / 12** | 6 / 12 |

**Oracle retrieval answers every question correctly.** So the archive informs
perfectly when the passage is present; the entire loss is ranking. The gradient
across interfaces is then unambiguous:

| query given | corpus | correct |
|---|---|---:|
| exact identifier handed over | 1 KB module | **20 / 20** exact |
| exact identifier handed over | 1 KB module | **18 / 20** comprehension |
| prose question, BM25 retrieval | 2.5 MB receipts | **7 / 12** |
| prose question, ORACLE retrieval | 2.5 MB receipts | **12 / 12** |
| prose question, no archive | 2.5 MB receipts | **0 / 12** |

### Corrections on the record

1. First table said retrieval gets 2/12 → it was 3/12 on substance; the scorer
   was testing phrase containment.
2. Second reading concluded "reading/extraction is the bottleneck, not ranking"
   from an oracle score of 6/12 → that 6/12 was the same scorer artefact. The
   true oracle score is 12/12, which restores the original claim.

Moral, for the third time tonight: a metric that disagrees with the decoded text
is a broken metric. Every correction above came from reading the answers.

## What it does NOT establish (the honest caveats)

1. **The instruction says "copy, character for character."** This measures
   *transcription from retrieved context*, not comprehension. A model that can
   copy is not thereby a model that can *use* the fact.
2. **Retrieval used the exact identifier from the question** (`BRAID_SEED`) —
   an unusually strong query signal. Real questions are natural language, and
   the retrieval step is where those will fail.
3. **The window was tuned** (632 characters, preferring the definition line):
   retrieval quality, not the archive, is now the limiting factor.
4. 20 items, one host, one task family, greedy, no thinking. Population label:
   synthetic modules with invented API names, so no pretraining memory can
   help — which is what makes the 0/33 frozen baseline meaningful.

## Why the two earlier failures were ours, not the archive's

- **`pos[0]` in SA order, not document order** fetched a window that did not
  contain the definition at all; the model was asked to copy a line absent from
  its context and emitted the bare token.
- **Excerpt placed after the question** made the model continue the excerpt
  rather than answer it; it copied an unrelated docstring verbatim.

Both were assembly bugs. The model was capable of the task the whole time.

## The reframed claim for the paper

> A corpus archive attached at the output confirms; attached through retrieval
> it informs. The limiting resource is retrieval quality — not the index, not
> the mixture weight — and the observable consequence of good retrieval is
> exactness: 0/33 → 20/20 on spans the corpus holds.

## Next (in priority order)

1. **Comprehension, not transcription**: same material, questions whose answers
   require *using* a value (e.g. "what does `braid_delta(3, 10)` return given the
   module's constant?") — the model must read the constant and compute. If that
   holds, the mechanism is not mere copying.
2. **Natural-language retrieval**: query from the question text alone (no
   identifier handed over), so retrieval quality is measured rather than
   assumed.
3. **Scale**: the same pipeline against a GB-scale corpus in a domain the model
   half-knows, which is where retrieval quality and pointer density interact.

## Retriever comparison on prose questions (12 items, paired; oracle ceiling 12/12)

| retriever | correct | note |
|---|---:|---|
| frozen (no archive) | **0 / 12** | guesses; the constants/facts are invented |
| MEM-crib (maximal-exact-match, length²/count weighting, one batched query) | **2 / 12** | 89-113 ms/question, ~90 patterns, **real-time capable** |
| contiguous-phrase scoring (hand-rolled) | **3 / 12** | stopword-stripped "phrases" return nothing; fixed |
| **BM25** | **7 / 12** | ordinary lexical ranking, ~20 lines, no model |
| hybrid BM25 + Qwen3-8B mean-pooled embeddings | **7 / 12** | embeddings added **nothing** over BM25, and needed an offline pass |
| **oracle retrieval** | **12 / 12** | the passage is known to contain the answer |

### The structural limit of exact-pattern retrieval, measured

MEM-crib underperforms plain BM25 on *paraphrased* questions, and the per-item
counts say why: only **1-10 of 40-90 question patterns occur in the corpus at
all** (`qa04`: 1 pattern, 4 occurrences). A question written in prose shares
few contiguous 8-40 byte spans with the document that answers it. Exact patterns
are a precision instrument that fires when text repeats — which is precisely the
identifier/verbatim/quote regime (20/20 there), not prose search.

### Operational finding for the operator's constraint

Retrieval must be computed during generation, not from a precomputed vector pass.
Measured: MEM-crib is 89-113 ms per question as ONE batched suffix-index call
(~90 patterns, 90-103 occurrences), with no offline stage and no second index.
The embedding arm required embedding 2,500 chunks before any retrieval could
happen — disqualifying on the real-time requirement *and*, per the table above,
worthless on merit.

## Retrieval selection is the bottleneck: four retrievers, measured on gold-in-context

The decisive metric is not the final answer but **"did the inserted text contain
the gold span at all"** — it separates retrieval failure from reading failure,
and the model reads perfectly (oracle 12/12).

| retriever | gold-containing passage inserted | final answer correct |
|---|---:|---:|
| oracle (gold passage by construction) | 12 / 12 | **12 / 12** |
| BM25 over 1 kB chunks (flat) | **5 / 12** | 7 / 12 |
| BM25 + Qwen3-8B embeddings (hybrid) | — | 7 / 12 |
| struct-constrained BM25 (path-matched docs) | 4 / 12 | — |
| MEM-crib, patterns of the question | **0 / 12** | 2 / 12 |
| MEM-crib, patterns of the model's own 60-token seed | **0 / 12** | 2 / 12 |

### What this rules out, with numbers

- **Exact-pattern retrieval is not a general retriever.** It never once placed
  the gold passage in context, on either the question or the model's emerging
  text — even though the emerging-text variant *did* find more matches
  (13 vs 9 patterns hit on qa01). More matches, wrong regions: the patterns
  point at generic sections, not the answering one.
- **A general LLM's mean-pooled embeddings are worthless here** (7/12, identical
  to BM25) and require an offline pass over every chunk, violating the
  real-time requirement twice over.
- **Naive structural constraint is too permissive to help** (4/12): matching any
  long question token against a file path selected 61-66 of 234 documents.
- **The mechanism is not in question.** Give the model the right passage and it
  answers every item; the entire loss is selection.

### Where the frontier actually is

Getting one passage into the top 3 of 234 documents from a paraphrased prose
question is an ordinary information-retrieval problem, and none of the four
hand-rolled approaches above solves it. The honest statement for the paper is a
boundary, not a failure: **archive-conditioned generation is as good as its
retrieval, and retrieval over technical prose is a separate research problem
that must be solved with real IR machinery** (better chunking, query expansion,
learned reranking), not with exact-match cleverness.

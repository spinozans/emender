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

## Retrieve-then-rerank: 0/12 → 10/12, real-time, no offline index

Five lexical retrievers plateau at 4-5 of 12 (gold-in-context) against a 12/12
oracle, so the wall is SELECTION. The standard two-stage fix closes most of it,
with the reranker being the frozen host itself, evaluated at request time:

1. **Recall**: BM25 over section units, top 20 — cheap, no model.
2. **Rerank**: one forward per candidate, scoring P("YES") to *"does this
   passage contain the specific answer to the question?"*
3. **Answer** from the top 3.

| stage | measured |
|---|---:|
| gold passage present in BM25 top-20 (recall) | **10 / 12** |
| gold passage survives reranking into top-3 | **9 / 12** |
| **final answer correct** | **10 / 12** (oracle ceiling 12/12) |
| cost per question | **1.9-3.4 s**, 20 candidate forwards + the answer |

### Why this is the right architecture for the stated constraint

The operator's requirement is that retrieval be computed *during generation*,
never as an offline embedding pass. This pipeline satisfies it exactly: no
precomputed vectors, no second model, no separate index — the recall stage is
BM25 over text we already hold, and the precision stage is 20 short forwards of
the same frozen host. The offline-embedding arm (2,500 chunks embedded before any
retrieval) is both disqualified by that requirement and, measured, worth nothing
over BM25 (7/12).

### The diagnostic that made it possible

Recall 10/12 versus top-3 5/12 is the whole story: the right passage was already
in the cheap candidate set most of the time. Every attempt to improve the
*first* stage (MEM patterns, sections, structural constraints, embeddings) was
working on the wrong end of the problem. Measuring gold-in-context and
recall-versus-kept separately is what located the fix.

### Honest limits

n = 12 questions, one corpus (2.5 MB of technical receipts), one host, and a
crude YES/NO rerank prompt. The two residual failures are one recall miss (qa05:
gold never in the top 20) and one rerank miss (qa06). Cost is 2-3 s per question
in a single stream; batching the 20 candidates would cut it by an order of
magnitude.

## Batching the reranker (and one more self-inflicted bug)

20 candidates share the question prefix; only the passage differs, so the rerank
is one forward with a batch dimension, not 20 forwards.

| implementation | recall | kept | substance | latency/question |
|---|---:|---:|---:|---:|
| sequential (20 forwards) | 10/12 | 9/12 | 10/12 | 2,700 ms |
| **batched** (2 forwards of 10) | 10/12 | 9/12 | **10/12** | **2,108 ms** |

**Accuracy identical, 22% faster — so the rerank forwards were never the
bottleneck.** The remaining 2.1 s is elsewhere (tokenising ~14 k characters of
candidate passages per question, plus answer generation) and must be profiled
rather than assumed.

**Bug caught by the accuracy check (tenth of the programme, all ours):** with
right-padding, `logits[:, -1]` is the last PAD slot, not the final real token.
The batched version ran without error and scored `kept 1/12, substance 3/12`
versus 9/12 and 10/12 unbatted. Only re-measuring accuracy next to latency
exposed it; a "faster" implementation that silently reads the wrong position is
exactly how a working architecture gets declared broken.

## Continuous mode: retrieval firing during generation (v1)

The operator's architecture: a process that can consult the corpus at ANY token,
firing occasionally rather than once per question, with the firing rate tuned so
memory is accessed at a rate appropriate to the task. v1 keeps ONE trigger rule
so results are attributable to the *firing* idea rather than to task heuristics.

Per token we already have the logits, so "the model is unsure" is one softmax
away: fire when `p(top1) < 0.35` for 3 consecutive tokens, at most 3 times per
answer, with a 25-token cooldown. On firing: query with the question plus the
last 200 generated characters, BM25 → 20 candidates → batched rerank → append the
best 2 passages as context → continue. No backtracking (appending keeps the
context valid; earlier text stays in view, so the model can still self-correct).

### Result 1 — SURPRISE IS NOT A TRIGGER (clean negative)

| arm | firings across 12 questions | correct |
|---|---:|---:|
| surprise trigger | **1** | **5 / 12** |
| one-shot retrieval (context before answering) | 12 | **10 / 12** |

Across 12 questions the uncertainty trigger fired **once**. The model is
**confidently wrong**: `p(top1)` essentially never falls below 0.35, even while
inventing a value it does not have (`qa01` answered "8 bytes" with no retrieval
at all). Its own confidence carries no information about whether it knows the
fact — so any trigger must come from outside the model: question detection,
entity/number gaps, or structural position. That is a decisive finding for the
continuous-memory design, and it is the reason v1 needs a control arm.

### Result 2 — FIRING MORE OFTEN DOES NOT HELP (the decisive control)

Same generator, same retriever, only the firing rule differs. Periodic fires
every 12 tokens, up to 4 times per answer, regardless of confidence.

| trigger | firings | correct | tok/s | s/question |
|---|---:|---:|---:|---:|
| surprise (p(top1) < 0.35 × 3) | **1** | 5/12 | 14.3 | 8.6 |
| **periodic (every 12 tokens, ≤4)** | **48** | **11/12** | 3.3 | 37.1 |
| *one-shot: retrieve once before answering* | 12 | 10/12 | — | **2.1** |

**Four consultations per answer buy nothing over one.** 11/12 versus 10/12 is a
single item, on n=12, and costs **18× the wall clock** (37.1 s vs 2.1 s per
question) — the periodic arm re-forwards a growing context on every token,
which a KV-cache implementation would reduce, but the accuracy ceiling does not
move: the passage the model needs is either in context before it starts writing
or re-asking does not find it.

### What this settles about the continuous-memory design

- **Retrieval timing is not the lever; retrieval quality is.** Firing at every
  token, every 12 tokens, or once per request all land at the same accuracy,
  because they all depend on the same top-3 selection step (recall 10/12,
  kept 9/12). Re-consulting cannot rescue a passage the ranker never surfaced.
- **The model's confidence cannot schedule memory.** It never drops below 0.35
  while inventing absent facts.
- **The winning shape is therefore one-shot, well-ranked retrieval**, followed
  by generation — with the memory *available* continuously (sxgc's session
  protocol, 0.14 ms per append+query step) but *consulted* once, unless a
  trigger from outside the model (question detection, entity gaps) proves
  better than the periodic control tested here.
- Honest limits: n=12, one corpus, one host, v1 re-forwards without a KV cache
  so the tok/s figures are pessimistic for the firing arms; a cache-based
  implementation would narrow the speed gap but not the accuracy one.

## (A) Answer confirmation: a negative, with the mechanism identified

Idea: after answering, verify the answer against the source using exact matching
(40 us per query, no model) and use that as a trust signal — retrieval informs,
exact matching confirms.

Two formulations, both measured on the 12 prose questions:

| formulation | result |
|---|---|
| "does the answer string appear in the retrieved passage?" | **12/12 cited**, including both WRONG answers — no discrimination |
| "does the answer co-occur (within ±300 chars) with the question's distinctive terms anywhere in the corpus?" | correct mean **4.40** vs wrong mean **5.00** of 8 terms — **inverted, no signal** |

**Why it fails, and why that is informative:** every answer here is a bare number
(`8`, `2`, `32`, `1`, `0.9`, `61`). A single digit occurs thousands of times in a
2.5 MB homogeneous corpus (`8` occurs 13,052 times; `2` occurs 24,950), and the
questions' terms — lane names, "index", "protocol" — are ubiquitous by
construction. Exact confirmation can only discriminate when the matched string is
DISTINCTIVE.

That is the same law as three earlier results: the MEM-crib failing on prose
(patterns too common), the cliché trap in task-lift (winner counts high, meaning
low), and the verbatim 20/20 success (identifiers are unique). **Exact matching
has power in proportion to the distinctiveness of what is matched** — so
confirmation is the right tool for identifiers, code and quotes, and the wrong
tool for numeric answers over a single-domain corpus.

Consequence for design: do not gate numeric answers on exact presence. Use the
model's own likelihood over candidate answers instead (see the answer-fork
experiment).

## (B) Fork the answer, not the passage: a negative, and why

Idea: passage ranking is a proxy; rank the ANSWER instead. Generate an answer
from each of the top-5 passages (cheap, short), then choose among them.

| selection rule | correct |
|---|---:|
| single: answer from the reranker's top-1 passage | **9 / 12** |
| fork (k=5), pick by mean token logprob | 5 / 12 |
| fork (k=5), pick by **majority vote** (self-consistency) | **4 / 12** |
| gold passage present among the 5 forked sources | 9 / 12 |

**Forking is worse than not forking**, with the gold available nine times out of
twelve. Two independent reasons, both measured:

1. **Logprob selection picks the most confidently wrong answer.** `best_lp` was
   ≈ -0.001 — the model is near-certain of every answer it gives, including
   invented ones — so "most likely fork" selects the passage that best supports a
   plausible wrong value.
2. **The errors are CORRELATED, so voting cannot help.** `qa09` and `qa10`: all
   five forks agreed **5/5 on the wrong answer**. `qa08`: `0.7, 0.9, 0.7, …`
   with gold `0.9` — the majority is wrong. Different sources do not decorrelate
   the model's prior; it makes the same mistake with different text in front of
   it.

### The general law this completes

Three attempts to make the model grade itself have now failed, each for the same
underlying reason:

| attempt | result |
|---|---|
| uncertainty (entropy) as a retrieval trigger | fired once in 12 questions — confidently wrong |
| exact confirmation of the answer | no discrimination (single digits occur 13k-25k times) |
| likelihood / consensus to select among forked answers | 5/12 and 4/12 vs 9/12 for simply using the best source |

**A frozen model cannot serve as its own verifier.** Best-of-n is therefore only
sound where an EXTERNAL verifier exists — code that executes, an exact span that
must be reproduced, an identifier that must match. That is precisely the regime
where this programme measured its strongest results (verbatim 20/20, comprehension
18/20, S3 copy judged 0.94/0.96), and precisely why they worked.

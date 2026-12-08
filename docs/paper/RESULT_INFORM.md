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

## Natural-language retrieval over a real corpus: weak, and that is the diagnosis

Same pipeline, but the query is prose and the corpus is 2.5 MB of project
receipts (12 questions, paired):

| arm | correct answers |
|---|---:|
| frozen | 0 / 12 |
| retrieval (contiguous phrase + term scoring) | **2 / 12** |

Both hits were short numeric facts ("4 prompts", "61%"). One miss is diagnostic
rather than mysterious: the gold `K = 8` **is in the corpus**, but neither
retrieved passage contained it, and the model answered *"not specified in the
provided text"* — correct behaviour on wrong context.

Two retrieval bugs were fixed even to reach this number: stopword-stripped
"phrases" are not contiguous and returned **zero** hits; and taking the first
located position in suffix-array order fetched windows that did not contain the
target. The remaining failure is **ranking**: naive phrase + term-count scoring
leaves the right passage outside the top 3 of ~60-100 candidates.

The retrieval-quality gradient across the three families is therefore the
finding:

| query given | corpus | correct |
|---|---|---:|
| exact identifier handed over | 1 KB module | **20 / 20** exact |
| exact identifier handed over | 1 KB module | **18 / 20** (comprehension) |
| prose question | 2.5 MB receipts | **2 / 12** |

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

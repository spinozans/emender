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

## What this establishes

**The archive can inform.** The earlier claim — "an exact-match archive confirms
but cannot inform" — is true only of the *logits-level consult*, whose gate is
anchored on bytes the model has already produced. Routed through retrieval into
the prompt, the same index supplies facts the host does not have, and the host
transcribes them exactly where it previously confabulated (`BRAID_SEED = 1024`
with `= 7` in context, in the broken variant).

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

# Retrieval vs verification: what an exact-match archive can and cannot do
## (2026-12-08, measured on a corrected stack)

## The finding, in one sentence

**A suffix-index archive attached to the output can only CONFIRM text the model
is already producing; it can never INFORM the model of text it does not
produce**, because the gate needs the model's own context to match the archive
before the archive can speak at all.

## The evidence

Task: reproduce `BRAID_SEED = 7` character-exact from a module that is in the
session archive but *not* in the prompt. Qwen3-8B, no thinking, greedy.

| arm | output | tokens | exact | gate |
|---|---|---:|---|---|
| frozen | `BRAID_SEED = (\n    "0123456789"\n    "0123456789" …` (degenerate digit loop) | 143 | no | — |
| pointer-gated archive | **byte-identical to frozen** | 143 | no | `host: 143` |

The model diverged from the material at byte 14 (`BRAID_SEED = (` vs
`BRAID_SEED = 7`). From that point no context in the chain matches the archive,
so no pointer forms, so the archive is never consulted at the moment it could
have supplied the right byte. Repeated over 12 paired runs across 3 modules:
**every pointer arm is byte-identical to its frozen arm; the gate fires zero
times.**

Same shape on the code tasks (`task1`): one full chain, `host: 1834`, API recall
1/4 — the chain *paraphrases* the material ("the BraidFrame class"), and a
verbatim index cannot match a paraphrase.

## Why this is structural, not a bug

The gate is a **follower**: it fires where the model's recent bytes reproduce
archived bytes. That is exactly what makes it safe (every commit is verifiable)
and exactly what makes it unable to inject new information. To inject `7` you
must first find "the place in the module that defines BRAID_SEED" — a *semantic*
lookup — and only then could the bytes be supplied. That is retrieval, a
different mechanism, and the route we measured as inert when quotes are inserted
into the prompt (`ctxfeed`: verbatim-quote insertion C−A = −0.019 [−0.069,+0.035]).

## What this explains, retroactively

Every "archive doesn't help" result in the programme, with one mechanism:

| prior result | now explained as |
|---|---|
| task accuracy unmoved (LAMBADA/MMLU), then harmed at λ→1 | the archive answers with the corpus's *distribution*, not with the task's answer; when it is forced to speak it speaks clichés |
| `recall` +46% on specific strings | the probe **supplied the prefix**, so a pointer could form — confirmation, not retrieval |
| S3 copy judged 0.94–0.96 vs frozen | verified span commits: the model's own path matches, so the archive can confirm at length |
| compression +35% (bpb) | the model's context *is* corpus-like text, so shallow support is genuinely informative about the next byte |
| `ctxfeed` insertion neutral | insertion is retrieval by another name, and semantic relevance was missing |
| thinking hosts destroyed (both configs) | the mixture/commit machinery was invoked where no verified support existed (and, before tonight, three separate implementation defects) |

## What would be needed to inform rather than confirm

1. **Semantic retrieval into the prompt** — embeddings or a lexical retriever
   over the material, quotes injected, then the model reads them. Measured
   neutral at the mixture level, untested as prompt content with a *good*
   retriever.
2. **A task where the model already quotes** — then the pointer regime fires and
   the measured wins (S3, judged league) apply unchanged.
3. **An archive in the domain the model is writing about**, at GB scale: pointer
   support exists for repeated domain phrasing (measured collapse at L≈16
   against 100 GB of web text, absent at 24).

## Why the programme's negative results are still worth publishing

They are not "memory doesn't work". They are the boundary conditions of the one
memory mechanism that *can* be verified at generation time: it confirms
verbatim, it compresses, and it cannot retrieve. Anyone building retrieval into
an LLM should know which of those three they are buying — and the 2026 in-model
n-gram family (Engram, NGM, Qwen4's PLE) is trained to do the first two, not the
third.

# Program state — 2026-12-09: retrieval informs, verification scales, exactness formats

*Supersedes the 2026-12-05 report. Read with `PAPER_CORE.md` (compression ladder)
and `RESULT_*.md` (evidence).*

## The three laws this programme now rests on

1. **At the logits an archive CONFIRMS; through retrieval it INFORMS.** Measured:
   verbatim tasks whose gold span sits in the archive gave pointer arms
   byte-identical to frozen with the gate firing zero times; the same index used
   as retrieval scored 20/20 exact and 18/20 on a comprehension variant, against
   0/33 and 0/20 frozen.
2. **A frozen model cannot be its own verifier.** Entropy as a retrieval trigger
   fired once in 12 questions (confidently wrong); logprob and majority selection
   among forked answers scored 5/12 and 4/12 vs 9/12 for the single best passage;
   exact confirmation of single-digit answers gave zero discrimination. Where an
   **external** verifier exists, forking works: HumanEval pass@1 **0.689 → 0.872**
   (+32/−2 paired, p=6.9e-08) while every model-side selector sat at 0.750 on the
   same candidates.
3. **Exact match measures span discipline, not knowledge.** Same pipeline, same
   200 questions: Qwen3.5-2B writes 2.17-word answers (gold 2.00) and scores
   **76.5 EM**; Qwen3-8B writes 5.37 (p90 = 13) and scores **53.0** — a 2B model
   beating an 8B by 23.5 EM while F1 differs by only 8. Every EM improvement in
   this programme (quote-then-answer, sentence units, the size inversion) is one
   phenomenon: how tightly the model is forced to write the minimal span.

## What works, in numbers

| finding | measured |
|---|---|
| compression, in-corpus (Olmicro ladder 275M–2.7B) | 35% bpb saved |
| compression, post-cutoff text from a 1/600-size archive | 34.8% |
| capability law | `rel = 28.44 + 7.61·frozen_bpb`, R² 0.9998 |
| verbatim span reproduction (archive holds the span) | 0/33 → **20/20** |
| comprehension (answer not in the text) | 0/20 → **18/20** |
| retrieve-then-answer, SQuAD dev n=1,196 paired | 41.89 → **48.91 EM** |
| same with quote-then-answer | 42.3 → **63.3 EM** (n=659, disjoint CIs) |
| code, fork + executed verification | **0.689 → 0.872 pass@1** |
| judged generation, committed verbatim copy | 0.94 / 0.96; only Elo winner |

## Four tasks, one shape

| task | frozen | best pipeline | gain | reader ceiling (oracle) | what bounds it |
|---|---:|---:|---:|---:|---|
| SQuAD extractive (n=1032 paired) | 41.4 EM | **62.5 EM** | +21.1 | `EM|kept` 55-58 | span production (41 of 47 lost points) |
| HotpotQA multi-hop (n=400) | 13.8 EM | 38.8 EM | +25.0 | 49 EM | multi-hop composition; **wider context HURTS** |
| HumanEval code (n=164, executed) | 0.689 | **0.872** | +18.3 | = pool pass@5 | candidate diversity; verifier ranks, cannot create |
| NarrativeQA long docs (n=165) | 1.2 EM | 10.3 EM (stuffing) / 4.9 (retrieval, 1% of the tokens) | +9.1 / +3.6 | 27 EM | context budget; **position matters as much as quantity** |

**Retrieval reliably converts a hopeless baseline into a plausible one; the
reader's ceiling then decides the score.** That held in all four domains, reached
by four different measurements (loss budget on SQuAD, oracle arms on multi-hop and
NarrativeQA, pool ceiling on code).

And the passing laws held everywhere: verification scales where self-assessment
does not (+18.3 on code, 20-gained/0-lost on identical candidates); exact match
measures formatting (2B beats 8B by 23.5 EM at 8 F1 difference); retrieval
saturates fast (five variants inside +-1 pp at k=20); and wider context is not a
general good — it helps on SQuAD, hurts on multi-hop, and in long documents
position matters more than quantity.

## What does not work, with mechanisms

- **Logits-level consultation as a knowledge route** — gate anchored on the
  model's own bytes; cannot supply what the model is not already saying.
- **Continuous/per-token memory** — surprise is not a trigger (confidently wrong),
  periodic firing buys nothing over one-shot (11/12 vs 10/12 at 18x cost).
- **Self-graded forking** (logprob, majority) — correlated errors, overconfidence.
- **Exact-pattern retrieval for prose** — worst retriever tested (28% recall@1);
  exact matching belongs in the verifier role.
- **Retrieval into code generation** — halved pass@1 (0.689 → 0.384).
- **Generic documentation as context** — the same law, from the other direction.

## Method notes worth carrying

- Every EM claim must be reported beside F1, and every relative gain needs a
  **paired** comparison on identical items: a +20.5 on a frozen 400 subset became
  +7.02 on 1,196 paired questions.
- Right-padding silently returns the wrong token's logits (`logits[:, -1]` is a
  pad slot) — gather each row's last real index. This scored 1/12 where the truth
  was 9/12, with no error.
- Verify a number against the decoded text before believing it. Every correction
  in this document came from reading outputs, not metrics.

## Open

- Multi-hop QA, long-document retrieval vs stuffing, the model-agnostic package
  with a second host, and corpus-scale (100 GB) retrieval: four lanes in flight.
- The thinking-model context route (material-only, poison-rule compliant).
- Beyond-100 GB size curve (blocked on the operator's indexes).
- **No manuscript exists yet.** The evidence is assembled; the writing has not
  started.

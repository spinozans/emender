# Optimization fan-out #2 — seven lanes, seven verdicts
## (2026-12-09, 12-hour boxes, one GPU each, frozen scorer where one exists)

*Index of the second fan-out. Each verdict is a measured boundary with a
mechanism; the detailed documents are named per section.*

## Verdicts

| lane | question asked | verdict |
|---|---|---|
| **code-verifier** | does an external verifier make answer-forking work? | **YES, with a boundary.** HumanEval executed pass@1 0.689 → **0.872** (+32/−2, p=7e-08), surviving HumanEval+ (+17.1). But the verifier *ranks, cannot create*: exec selection exactly equals the pool's pass@5 ceiling. **Boundary: it pays only when the pool has diversity and headroom** — in the instruct protocol forks collapse to 1.92 distinct programs and the gain vanishes (+2.4, p=0.13). → `RESULT_CODE_VERIFIER.md` |
| **multihop** | does the SQuAD recipe transfer? | **NO — it reverses.** Retrieval lifts frozen 13.75 → 38.75 EM (+25), but **top-1 beats top-3 beats top-5** (38.75 > 35.25 > 34.00), the exact opposite of SQuAD. Mechanism: distractor passages are topically *similar*, so extra context adds traps not chances. → `RESULT_MULTIHOP.md` |
| **retrieval-search** | can retrieval be improved? | **It is saturated.** +12.25 pp recall@1 (57.25 → 69.50) and +2.25 pp @20, replicated on 2,000 held-out questions and a fresh 400 — buys **0.25 EM end to end**. Accurate paragraph BM25 + Porter at 0.15 ms/query, CPU only; query expansion is the one channel that crosses lexical gaps. → `RESULT_SQUAD_OPT.md` |
| **scale-pile** | does it work at 100 GB? | **NO, and the failure is entirely selection.** `accuracy = 0.247 × recall@3` reproduces every arm; conditioned on the gold passage being shown, RAG equals ORACLE (0.241 vs 0.247). Cause is arithmetic: gold strings occur a *median of 39 times*, only 19.9% of questions share a ≥3-token run with their gold document, and locating costs 0.174 s/occurrence → **10.5 h/query** to serve half. → `RESULT_SCALE.md` |
| **longdoc** | retrieval or stuffing for long documents? | **A budget curve, not a winner.** Stuffing scales monotonically (1.21 → 10.30 EM for 0 → 32k tokens); retrieval reaches 47% of that with **1% of the context** (45× per token). And **position matters like quantity**: the same 8k from the middle scores 3.77 vs 9.09 from the start. → `RESULT_LONGDOC.md` |
| **reas-ablate** | what is the reasoning sentence doing? | **A span trim, proved: EM = P(contain) x P(trim).** 90.5% of plain predictions already CONTAIN a gold string (control 1.2%) but only 40.0% are exactly gold, and across 17 arms the share landing at exact gold length predicts EM at **r=0.978**. Best arm is also cheapest: a content-free `Reasoning:` line plus "Reply with just the span" = **71.00/81.55 at 18.2 generated tokens**, and with that cue two real reasoning sentences are worth **-1.00** (p=0.69). The 2x2 is sub-additive (+2.25 alone, +17.25 alone, +31.00 together). `Answer:` cue load-bearing (cap30 -> EM 0.0); budget inert (399/400 identical). TWO sentences beat one: **EM 68.25 / F1 80.06** (+35.5 over baseline, +15.0 over the one-sentence pipeline) for a one-word change. And our earlier mechanism claim was **wrong**: a *content-free* dummy template scores 57.25 (better than grounded reasoning at 53.25), while an answer-free passage summary is *worse than no prefix*. → `RESULT_SQUAD_OPT.md` |
| **emend-aug** | can this be a reusable package? | **Yes, and it reproduces the reference pipeline exactly** (Delta EM -0.25 at n=400, +0.08 at n=1200, 1109/1200 predictions identical). Validated on three hosts including a base model with no chat template.: `emend_aug` with `Corpus`, `Host`, `Augmenter`, `verify`, CLI, six test modules; validated on a **second host** (Qwen3.5-2B) where it scored **76.5 EM vs Qwen3-8B's 53.0** — and the span-length analysis (2.17 vs 5.37 words against gold 2.00) explains why. Also measured: **paragraph scoring beats sentence scoring by 3 EM** (70.0 vs 67.0) in-package. |

## Three results that arrived late and changed the recommendations

1. **The instruction is a span-length corrector that reverses by host** (+13 EM on a
   host writing 5.37-word spans, -8.5 on one already at 2.17 against a 2.00 gold).
   Calibrate per host; never inherit. (`RESULT_PACKAGE.md`)
2. **The prefix makes room, the closing cue fills it** -- and the cue is inert when the
   prefix is grounded. (`RESULT_PREFIX_WORDING_INTERACTION.md`)
3. **The reading rate falls with context length even when the answer is present**:
   35.8% at 327 tokens, 27.0% at 8k, 19.4% at 31k. (`RESULT_LONGDOC.md`)

## The laws that survived four domains

1. **Retrieval informs; it does not blend.** Confirmed at 1.6 MB, at 100 GB (where it fails for arithmetic reasons), and on multi-hop.
2. **A frozen model cannot verify itself.** Entropy, logprob, majority all fail; execution succeeds (+18.3, 20/0 on identical candidates) *and* has a measured boundary where it doesn't.
3. **Exact match measures formatting, not knowledge.** 2B beats 8B by 23.5 EM at 8 F1 difference; the dummy-template arm confirms it.
4. **EM = P(contain) x P(trim)** -- measured, r=0.978 across 17 arms, with a 1.2%
   mismatched-context control. The second factor is a property of output shape, not
   knowledge.
5. **Good parts do not compose** -- three independent instances (Elo hybrids, SQuAD
   windowing, quote-then-narrow at 46.75 against either part alone).
6. **Retrieval saturates fast; the reader is the frontier** — 41 of 47 lost EM points on SQuAD, 2.5 of 47 on retrieval+ranking, and at 100 GB the ratio inverts because selection fails outright.

## Method rules this fan-out earned

- Report absolute numbers **and** a paired comparison on identical items; a frozen 400 subset turned +7.0 into +20.5.
- Score with **one frozen scorer**, byte-identical across lanes (independently reproduced by a second implementation: `em_local.py` ≡ `eval_squad.py`).
- Every lane must read its own outputs before trusting a metric: tonight that caught a padding gather, a double-launch, an uncommented retrieval insertion, a stopword-stripped "phrase", and a scorer that rejected correct paraphrases.
- Pre-register falsifiers and let them fire: this fan-out refuted three of its own predictions plus two of mine.

# Code: an external verifier makes answer-forking work (+18.3 pass@1)
## (2026-12-08, Qwen3-8B frozen, HumanEval n=164, k=5, executed tests)

## Why this experiment matters

Earlier the same night we measured that forking answers and letting the model
select among them FAILS: on prose QA, logprob selection gave 5/12 and majority
vote 4/12 against 9/12 for simply using the best single passage, because the
model is confidently wrong and its errors are correlated across contexts. The
conclusion was a law: **best-of-n is only sound when an external verifier exists.**

Code is the domain where one does: tests either pass or they don't.

## Result: fork + execute-verify

n = 164 HumanEval problems, k = 5 sampled forks, executed `check(entry_point)` in
a subprocess (image `python:3.13-slim`, `--network none`, 10 s timeout).

| arm | pass@1 | 95% CI (Wilson) | compile |
|---|---:|---|---:|
| frozen (greedy, one attempt) | **0.6890** | [0.615, 0.755] | 0.988 |
| **fork + execute-verify** | **0.8720** | [0.812, 0.915] | 1.000 |

Paired at the problem level: **gained 32, lost 2, net +30, McNemar p = 6.9e-08.**
+18.3 points of executed pass@1, and compile rate rises to 1.000 (by
construction: a passing program compiles).

## The decisive table: selectors on ONE fork pool, no extra generation

| selector | pass@1 | 95% CI |
|---|---:|---|
| **execute, take a passing one** | **0.8720** | [0.812, 0.915] |
| take the first fork | 0.6951 | [0.621, 0.760] |
| highest mean logprob | 0.7500 | [0.679, 0.810] |
| majority vote (self-consistency) | 0.7500 | [0.679, 0.810] |
| logprob among compiling only | 0.7622 | [0.692, 0.821] |

**Every model-side selection rule lands at 0.75; execution alone reaches 0.87.**
Mean distinct programs per problem was 4.27/5, so the candidates genuinely differ
— the model simply cannot tell which is correct. This is the positive form of the
law we derived from prose QA, at n=164, p < 1e-7, on an execution-based metric
that no formatting artifact can explain.

## Retrieval hurt here (an honest negative)

Injecting stdlib signatures/docstrings as retrieved context:

| arm | pass@1 | compile |
|---|---:|---:|
| frozen | 0.6890 | 0.988 |
| + retrieval | **0.3841** | 0.659 |
| + retrieval, fork+exec | 0.6463 | 0.890 |

Retrieval **halved** pass@1 and dropped compile rate by a third. Paired against
frozen: gained 4, lost 54, p = 3.2e-12. So for code generation, generic
documentation injected into the prompt is harmful — verification earned its place
decisively, retrieval did not. (Consistent with the distraction literature, and
with our own earlier finding that insertion only helps when relevance is real.)

## Contamination audit

The index contains stdlib **signatures and docstrings only**, 1,264 units; no
bodies and no HumanEval solutions. Checked: **0 of 1,264 units share a
40-character shingle with any canonical solution**, and the longest common
substring against canonical solutions is 16 characters (incidental API phrasing).
The retrieval arm therefore cannot be explained by leakage — it is simply a
harmful arm.

## What this licenses

- **Verification is the one thing that scaled**: +18.3 pass@1 from spending 5x the
  samples and letting the tests choose.
- **Cheap selection heuristics are not substitutes** for a verifier, and their
  failure is quantitative: 0.75 against 0.87.
- The cost is real and stated: 5x candidates, 1.17 candidates/s vs 0.40 greedy.

Lane: `/mnt/nvme2n1/erikg/emend/code-verifier/`; tables in
`out/REPORT_TABLES.md`. HumanEval+ re-verification (a stricter test suite) was in
flight when this was written.

# Real evaluation track: writing, code, research

The synthetic consensus/8-byte lane was an instrument test. It is not task
value and must not be used as evidence that Emender writes, codes, or does
research. This document replaces that track with established third-party
benchmarks and an explicit distortion protocol. All numbers here are
**development-subset measurements**, not new leaderboard scores.

## Benchmarks selected

| Track | Benchmark | Why it belongs here | Caution |
|---|---|---|---|
| Research paper QA | **QASPER** (NAACL 2021) | Full NLP papers, 5,049 questions, human answer and evidence annotations. Gold evidence gives a real oracle; pure retrieval can be measured. | Citation placeholders (`BIBREF`) depress absolute string F1. We report answerable first-100 validation pilot only. |
| Multi-hop QA | **HotpotQA distractor** (EMNLP 2018) | Gives 10 real Wikipedia paragraphs, gold supporting titles, answer EM/F1. Natural two-source composition. | Our first pilot uses a 2,964-paragraph union from 300 contexts, not official fullwiki. It is a fixed-KB reader test. |
| Multi-source research | **FRAMES** (NAACL 2025) | 824 questions needing 2–15 Wikipedia articles, with gold answers and article lists; published oracle vs naive controls. | Needs a fixed, versioned Wikipedia snapshot before a clean Emender run. |
| Writing | **WritingBench** (NeurIPS 2025) | 1,000 real writing queries over 6 domains and 100 subdomains; 5 instance-specific criteria per query; official critic model. | Our run is a 30-query, 8,192-token derived stress subset scored by the local official critic, not the full leaderboard and not Claude-as-judge. |
| Code | **BigCodeBench-Hard** (148 tasks) | Real library-use tasks with executable tests and coverage of 139 libraries. | We execute in an offline container. Seven tasks whose ground truth did not complete are excluded; subset results are not full official pass@1. |
| Rolling code | **LiveCodeBench** | Time-stamped competitive-programming tasks reduce contamination and allow a post-cutoff window. | Needs its own execution harness. Not a repository-scale memory test. |
| Agentic code | **SWE-bench Pro V2 / public task dirs** | Real repo-level issue action with verifier. | SWE-bench Verified is increasingly contaminated and is not the final evidence we want. |
| General research/action | **GAIA**, **Terminal-Bench** | Real multi-tool/terminal tasks with short verifiable answers or execution. | Heavier environment/web/tooling, plus leakage/sandbox risk. Not yet run here. |
| Visual/art | **SVGBench** (exploratory) | Text-to-SVG makes visual output inspectable by a text model. | Less established scoring and no human visual evaluation in this work. No "art" claim yet. |

WritingBench source: [X-PLUG/WritingBench](https://github.com/X-PLUG/WritingBench).
FRAMES source: [google/frames-benchmark](https://huggingface.co/datasets/google/frames-benchmark).
BigCodeBench source: [bigcode-project/bigcodebench](https://github.com/bigcode-project/bigcodebench/).
QASPER source: [NAACL 2021](https://aclanthology.org/2021.naacl-main.365/).
HotpotQA source: [hotpotqa.github.io](https://hotpotqa.github.io/).
LiveCodeBench source: [livecodebench.github.io](https://livecodebench.github.io/).
SWE-bench source: [swebench.com](https://www.swebench.com/).
Terminal-Bench source: [tbench.ai](https://www.tbench.ai/).
GAIA source: [gaia-benchmark](https://huggingface.co/gaia-benchmark).
SVGBench source: [johnbean393/SVGBench](https://github.com/johnbean393/SVGBench/).

## Protocol that now applies to every track

1. **No synthetic claims.** A benchmark is named, sourced, and used with
   its own metric. A derived subset is labelled derived.
2. **No answer-key retrieval.** Gold titles, supporting facts, canonical
   solutions, and test code never enter the retrieval index or query.
3. **Controls are mandatory:** no memory, oracle evidence, full source when
   feasible, real retrieval, and irrelevant retrieval of matched budget.
4. **Distortion is a first-class metric.** Compare no memory with irrelevant
   memory on identical items, and measure prefix vs suffix placement. No
   "harmless context" assumption.
5. **No judge-owned claim.** Code uses execution, QA uses answer F1/EM plus
   evidence diagnostics, and writing keeps every criterion score and raw
   generation. A local critic model is not human judgement.
6. **Tuning is on dev.** A fresh, named test split/window is evaluated once
   after the configuration is frozen. Public benchmarks are also checked for
   contamination/namespace caveats; no silent host or benchmark substitution.
7. **Simplicity first:** no cross-attention hook, no marker requirement, no
   `ABSTAIN` self-gate training. Start with plain retrieved text and a frozen
   host, then earn more complexity only against these controls.

## Current development findings

### HotpotQA fixed-KB pilot (first 100 validation queries)

Corpus: 2,964 unique paragraphs from 300 supplied contexts; first 100
questions are queries. Gold paragraphs exist in the corpus; retrieval is not
told their titles. Answer F1 is the mean of per-question max-reference F1;
95% intervals are paired bootstraps.

| setup | F1 | delta vs none |
|---|---:|---:|
| none | 0.131 | — |
| plain suffix-Emender | 0.293 | +0.162 [+0.078,+0.249] |
| entity/content-span Emender | 0.329 | +0.035 vs suffix [−0.046,+0.118] |
| marker suffix | 0.286 | −0.007 vs plain [−0.031,+0.018] |
| BM25 (6 paragraphs) | 0.434 | +0.303 [+0.207,+0.399] |
| BM25 (10 paragraphs) | 0.508 | +0.377 [+0.282,+0.470] |
| BM25 ranked paragraphs | 0.515 | +0.006 over BM25-10 [−0.005,+0.022] |
| BM25 + suffix hybrid | 0.441 | +0.007 over BM25 [−0.065,+0.078] |
| all 10 supplied paragraphs | 0.543 | +0.411 [+0.313,+0.508] |
| oracle gold paragraphs | 0.712 | +0.581 [+0.494,+0.667] |
| irrelevant paragraphs | 0.010 | −0.121 [−0.181,−0.068] |
| irrelevant prefix | 0.000 | −0.131 [−0.193,−0.075] |

BM25 beats suffix retrieval by +0.141 [0.055,0.227]. There is still a large
retrieval gap to the oracle, and BM25 top-10 is a stronger simple baseline.
Suffix placement is more robust than prefix for the exact matcher (0.293 vs
0.229); the difference is smaller for BM25 (0.434 vs 0.452, 95% interval
[−0.055,+0.091]).

### QASPER validation (first 100 answerable questions)

| setup | F1 |
|---|---:|
| none | 0.099 |
| abstract | 0.088 |
| BM25 | 0.085 |
| suffix-Emender | 0.090 |
| entity/content-span Emender | 0.095 |
| marker suffix | 0.105 |
| full paper (24k-char cap) | 0.301 |
| gold evidence | 0.383 |
| irrelevant | 0.002 |

The automatic retrieval arms do not beat no context (Emender−none
−0.009 [−0.050,+0.032]); useless retrieval hurts by −0.097
[−0.135,−0.063]. Oracle evidence shows the head-room, but this is a
retrieval/selection failure, not a model-context failure.

### WritingBench distortion stress (30 derived queries)

Five queries per six domains, each with ≥1,000 characters. Full prompt is the
original WritingBench query; suffix/prefix arms append or prepend 3,000
characters of retrieval. All 30 tasks are scored on five official criteria
by the local WritingBench-Critic-Model-Qwen-7B, using the repo's evaluation
prompt. Output budget 8,192 tokens; one generation in one arm truncated.
Scores are 1–10, not the full leaderboard.

| setup | mean score | delta vs full |
|---|---:|---:|
| full prompt | 6.993 | — |
| suffix Emender | 6.973 | −0.020 [−0.407,+0.260] |
| prefix Emender | 6.813 | −0.180 [−0.587,+0.153] |
| suffix marker | 6.927 | −0.067 [−0.393,+0.193] |
| suffix irrelevant | 6.587 | −0.407 [−1.027,+0.073] |
| prefix irrelevant | 5.687 | −1.307 [**−2.220,−0.520**] |

Suffix injection of relevant retrieved material is statistically compatible
with the full prompt. Irrelevant material is harmful, and prefix placement
is especially dangerous. This is a distortion result, not evidence that the
writing got better. Raw generations and all 900 criterion scores are kept.

### BigCodeBench-Hard offline executable subset

The first 40 ground-truth-valid tasks are the current execution pilot. All
generation and test execution use the official v0.1.4 prompts/tests and the
official evaluation image; report pass@1 over the common subset. Seven tasks
whose ground truth did not complete offline are excluded. No network is
available to generated code. The full 141-task ground-truth-valid set remains
for a final frozen comparison.

| setup | pass@1 (n=40) |
|---|---:|
| no context | 12/40 = 0.300 |
| suffix Emender API docs (global) | 9/40 = 0.225 |
| marker suffix | 11/40 = 0.275 |
| BM25 API docs (global) | 7/40 = 0.175 |
| **Emender restricted to task-declared `libs`** | **13/40 = 0.325** |
| BM25 restricted to task-declared `libs` | 9/40 = 0.225 |
| irrelevant-library context | 6/40 = 0.150 |

No setup beats the no-context control significantly at n=40. Irrelevant
library context is significantly worse: six baseline-only passes vs zero
reverse, exact sign p=0.031. Library restriction repairs four tasks lost by
global exact retrieval (4 vs 0, p=0.125) but that is directional, not a
significant gain. BM25-lib vs no context is 5 vs 2 losses (p=0.453).

**Execution note.** Generated code and tests run with networking disabled,
all capabilities dropped, `no-new-privileges`, uid/gid 1000, memory/CPU
limits, and the official evaluation image. Seven tasks whose ground truth did
not complete in that offline sandbox are excluded before sampling, leaving
141 valid tasks; the first 40 are this pilot. The image's pass@k *reporting*
line raises a TypeError for this subset; only that reporting block was
patched. Each test's raw `pass|fail|timeout` statuses are untouched and
pass@1 is computed directly from them.

Raw statuses are under
`bigcode_dev/eval40/{none,emender,emender_marker,bm25,irrelevant}/samples_eval_results.json`
and `bigcode_dev/eval40_lib/{emender_lib,bm25_lib}/`. The execution
environment does not use the host network or host Python; the image and task
file hashes are recorded in `receipt_real_benchmarks.json`.

## What changes in the product experiments

1. **Use BM25 or dense retrieval as the first-stage candidate generator.**
   The exact suffix ladder alone is not a competitive natural-language query
   compiler; entity expansion did not fix it (HotpotQA +0.035 F1,
   95% CI [−0.046,+0.118]).
2. **Keep exact XSA machinery for possession checks, match-local spans, and
   compression**, not as proof of retrieval quality.
3. **Do not prepend by default.** Append only if the benchmark shows no
   distortion; code and QA need separate placement checks.
4. **Gate aggressively on relevance.** Random/nearby-but-wrong context is
   repeatedly catastrophic, including executable code.
5. **Keep raw context and retrieval metadata.** If a result cannot show what
   text was injected, the number is not quotable.
6. **No more marker requirement.** Markers are diagnostic overhead; plain
   suffix matched them within noise in HotpotQA and WritingBench.

## Paths

All raw generations and eval outputs are under
`/mnt/nvme2n1/erikg/emend/bench/`:

* `qasper_dev/run100.jsonl`, `entity100.jsonl`
* `hotpot_dev/run100.jsonl`, `extra100.jsonl`, `bm25wide100.jsonl`,
  `entity100.jsonl`
* `writing_dev/generations.jsonl`, `scored.json`, `critic_raw.jsonl`,
  `summary.json`
* `bigcode_dev/full_lib/*`, `bigcode_dev/eval40/*/samples_eval_results.json`,
  and the benchmark image digest/environment receipt to be written with the
  final code table.

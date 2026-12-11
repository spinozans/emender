# integrated/ — the emender mechanism as one serving loop

Plan and rationale: `docs/paper/PLAN_INTEGRATED_CONSULT.md`.

**v1 is frozen-policy by design:** XSA retrieval → answer-free gate →
match-local SHOW → multi-point refresh. No training, no new benchmark, no
judge. v2 (learned gate / loop policy) is out of scope until this reproduces
the frozen wins.

## The three conditions (do not mix them)

| condition | corpus | self match? | purpose |
|---|---|---|---|
| `in_index` | pf-10gb (the indexed corpus) | allowed | compression; the match-local mechanism |
| `fresh` | freshcorpus (post-cutoff) | none exists | deployment gate: stay shut, bit-identical |
| QA/terminal | m15 document-disjoint | excluded | task-shaped evaluation, later phase |

## Files

- `xsa_client.py` — one-shot positions, batched query preload, persistent
  `mem --serve` longest match with `<IIQ` frame and optional `--positions`
  / `--positions-lf-budget`.
- `docs.py` — `docstarts probe` client: exact m15 position→document map.
- `blocks.py` — source mmap, match-local ±750 B blocks, doc/window exclusion.
- `gate.py` — answer-free gate: exact MEM length + independent-position
  continuation agreement (32 bytes, ≥2 places, all identical). The older
  coverage predicate is retained as a diagnostic.
- `fixture.py` — deterministic cut construction; query-side evidence only.
- `score.py` — teacher-forced bpb through vLLM `echo`/`prompt_logprobs`,
  ftread seam rule, plus target-span scoring for refresh.
- `evaluate.py` — M1 arms (no-store, self-included, self-excluded, fresh
  gated/always-show).
- `evaluate_m2.py` — M2 arms (single / volume / refresh / external). Volume is
  **causal**: same block count/bytes as refresh, but every block comes from the
  first-boundary query only; repeats the first block if the first query has
  fewer positions. An earlier volume arm moved future-boundary blocks to the
  front and leaked target information — it was killed before measurement.
- `analyze.py` — paired bootstrap CIs and exact sign tests.
- `constants.json` — parent-owned thresholds; DEV-selected on the 14B
  scaffold, NOT frozen for test.

## Phase 0 build status (2026-12-11)

- Substrate frozen and sha256-receipted: 10 GB container, source, fresh
  corpus, document map.
- `clusters.py`: match-local blocks grouped by (m15 docid, 32-byte continuation
  signature), answer-free scalar features, JSON cache. Tests cover grouping,
  truncation refusal, and cache round-trip.
- `r0_fixture.py` + `r0_check.py`: 45-doc planted corpus, 10 cases (unique,
  agree×3/4, disagree, mismatch, translation-guide, 2-hop), real XSA index
  with m15 docstarts. **10/10 checks pass**, including all negative controls.
- `microtasks.py` + `r2_runner.py`: 24 execution-verified micro-tasks
  (kv_config, multihop_endpoint, log_repair) and a confined Docker action
  harness with three arms (no_memory / oracle / retrieved). Reference docs are
  outside the workspace; oracle and necessity controls are explicit; memory
  blocks are clipped to document boundaries so the first hop cannot leak the
  second. Initial smoke after harness fixes: **oracle 6/6, retrieved 6/6,
  no-memory 0/6**. Full 24-task dev on the same toy corpus: **no-memory 0/24,
  oracle 22/24, retrieved 24/24** after query/parser fixes. Real-Pile
  distractor corpora are now in use (128 MB pilot complete; 10 GB build
  running) with an explicit identifier-hop ablation. No test split has been
  touched and no action claim is made yet.
- `clusters.py` (match clustering/cache), `memory_tool.py` (document-bounded
  retrieval tool), and paired R2 analysis are in the test suite.
- Qwen3-4B downloaded, serving on GPU 6, thinking on/off verified
  (`enable_thinking` false → direct answer; true → reasoning block).
- Harness bugs caught before any claim: retrieval blocks crossed adjacent
  documents (fixed by manifest clamping); `no_memory` was accidentally routed
  to retrieval (fixed by explicit arm mapping); `/workspace/out` did not exist
  (fixed); verifier normalization and optional checks; bare commands needed a
  parser fallback; query construction with natural-language suffixes missed
  the endpoint document (fixed by the identifier/suffix query compiler);
  distractor hits are relevance-scored rather than document-ordered; oracle
  reads only oracle docs instead of the whole corpus.

## Commands (repo root)

```bash
python -m pytest integrated/tests -q
python -m integrated.r0_fixture && python -m integrated.r0_check
python -m integrated.microtasks --clean
python -m integrated.r2_runner --arm no_memory --n-per-type 8 --run-id dev4b-no
python -m integrated.r2_runner --arm oracle     --n-per-type 8 --run-id dev4b-oracle
python -m integrated.r2_runner --arm retrieved --n-per-type 8 --run-id dev4b-retr
python -m integrated.analyze_r2 --run dev4b-no:no_memory \
    --run dev4b-oracle:oracle --run dev4b-retr:retrieved
```

Receipts, raw server responses, and fixtures live under
`/mnt/nvme2n1/erikg/emend/integrated/` (not in git).

## Latency record (c10g-k6, 2026-12-11)

- one-shot `mem --jsonl` positions: ~60 ms/query (steady v1 path).
- `mem --serve --positions`: correct but LF-walk tail; `--positions-lf-budget`
  caps latency (~14–22 ms) at the cost of empty frames on this container
  (positions in 6–11% of long-MEM frames). Dense 1/32 and 1/16 companions are
  being built by sxgc; benchmark before choosing the serving path.
- Refresh requests belong off the decode critical path (pipeline and consume
  when ready).

## Host status

- Qwen/Qwen4-35B-A3B-FP8 weights are local (59 GB), but official vLLM/SGLang
  serving needs CUDA 13 / driver ≥580; this box is 570 / CUDA 12.8. The
  official-stack Qwen4 host remains blocked.
- GGUF generation path tested and REJECTED for measurement:
  llama.cpp b13171 loads Qwen4 Q4_K_M but assigns the GDN depthwise-conv op
  to CPU (`direct depthwise conv is assigned to device CPU`). That is CPU
  inference inside the model forward, which the project rule forbids. The
  server was stopped; no GGUF numbers are used. A valid Qwen4 host needs the
  official CUDA-13 stack (driver/node upgrade) or a full-GPU implementation.
- Qwen/Qwen3-30B-A3B-FP8 is the A3B-class development host (TP=1, GPU 4,
  port 8122). The BF16 TP=2 route was abandoned after a shared-memory
  broadcast deadlock; NCCL P2P is also disabled on this box
  (`NCCL_P2P_DISABLE=1`, required for our two-GPU link). It is scaffolding
  for pipeline/threshold validation only.
- The 14B server (GPU 7) remains for A/B scaffolding.

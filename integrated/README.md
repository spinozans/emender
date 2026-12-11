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

## Commands (repo root)

```bash
python -m pytest integrated/tests -q
python -m integrated.fixture --split dev --n-per-corpus 30
python -m integrated.evaluate --split dev --base-url http://127.0.0.1:8122 \
    --model qwen3-30b-a3b --template T1_block_first
python -m integrated.evaluate_m2 --split dev --base-url http://127.0.0.1:8122 \
    --model qwen3-30b-a3b
python -m integrated.analyze /mnt/nvme2n1/erikg/emend/integrated/runs/dev-T1_block_first.jsonl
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

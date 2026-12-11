# PLAN — Integrated consult on the 10 GB Slice (spine restored, v1)

Written 2026-12-11 after the phase-4 drift. The terminal lanes tested a bare
Qwen3-14B with a toy task-local file index; **none of the emender mechanism was
in the loop**, and their nulls were wrongly narrated as "the archive story
completes." This plan is the correction: the mechanism goes back in the loop,
on the same 10 GB slice where the known wins were measured, as **one serving
system**, before any new science.

## Why the gains stopped composing (the actual stuck point)

Every gain is real and lives in its own fixture: frozen + match-local blocks
+0.7083 bpb (120/120, p=1.5e-36); trained reader bought silence (absent
−0.0138 → −0.0014); gated SHOW beats no-store 181:3 on document work and
lowers unsupported claims 20.8–45.3pp; loop refresh −0.37 bpb (120/120) with
the volume-matched control isolating **refresh positioning** as the mechanism.
What never existed was a single serving loop in which the host consults the
real index, the gate decides, delivery happens, and the loop refreshes — so
every new question reached for a substitute (a QA prompt, a toy index, a bare
host) and measured something that was not the system.

## v1 system (all frozen, no training in scope)

| part | choice | measured basis |
|---|---|---|
| corpus | `sal-stride/stride10g/c10g-k6.sxi2` (7.3 GB, 1/64) + source `/mnt/nvme2n1/erikg/pf-10gb.txt` | recall@20 0.105 at 10 GB; `mem --serve` 1.56 ms uncontended |
| host | Qwen/Qwen4-35B-A3B-FP8 (59 GB), vLLM 0.35, TP=2 on GPUs 4,5; thinking on/off to be probe-verified | a host that can sit in-band on hard tasks is required before any thinking claim |
| retrieval | two paths, both answer-free: **gate** = persistent `xsa mem --serve` longest match (serve latency); **positions** = one-shot `xsa mem -k N --jsonl` (measured 60 ms on the 7.3 GB container) at consult events only. A serve-mode positions API is requested from sxgc (DM 2026-12-11, read); until it lands, 60 ms/consult is the v1 path and the real-time gap is reported | XSA discipline; `mem --serve` 1.56 ms @ 7.8 GB; never one-shot per token, never `branches --corpus` |
| representation | mmap seek into source at each position → **match-local ±750 B block**, deduped; never head-1500 | the +0.7083 lever |
| gate | answer-free only: exact-suffix positions exist AND query entity coverage in the retrieved block ≥ θ; θ chosen on DEV only, frozen in `INTEGRATED_CONSTANTS.json` before test; one threshold, parent-owned | coverage rule; presence-gate and genericity failures |
| delivery | SHOW with a dev-selected template from a small frozen set **per host** (the instruction effect reverses by host, +13/−8.5); never COPY or INJECT in v1 | SHOW 12.0 vs COPY 0 / INJECT 4.0 |
| refresh | every N generated tokens re-query from the draft tail; N dev-selected from {64, 256}; controls: N=∞ (single consult) and volume-matched one-shot | loop-A64 −0.37, vol control isolates positioning |
| decode | greedy, document-local windows, no cross-document state, bf16 compute; A/A must be bit-identical | standing discipline |

Explicit non-goals for v1: no training (no LoRA, no writer, no learned gate),
no new benchmark families, no judge calls, no terminal runs, no compression
(ladder) re-measurement. A learned policy is v2, only after v1 reproduces the
frozen wins as one system.

## Evaluation (the reproduction gates)

Fixture: cut points at **indexed** positions in pf-10gb, continuation read from
source; **the query's own position and document excluded from retrieval** (a
self-match leaks the true continuation — this is a unit test, not an
assumption). Possession strata fixed answer-free from the query alone:
present / partial / absent. Split documents train/dev/test with sha256
receipts; test never touched until M1/M2.

- M1 (representation + retrieval): frozen host, no refresh. PASS if present
  stratum bpb improves ≥0.5 with paired 95% CI excluding 0 AND per-document
  sign test p<1e-6, while absent/mismatch harm is within noise; shuffle
  control matched exposure; no-store arm bit-identical wherever the gate is
  silent. (Reproduces +0.7083 with retrieval-found matches, not oracles.)
- M2 (loop): add refresh. PASS if loop beats single-consult at equal budget on
  present with CI + sign test, and the volume-matched one-shot control does
  not reproduce it. (Reproduces −0.37 and its mechanism claim.)
- Latency: end-to-end tokens/s and per-consult ms measured uncontended (no
  other reader on the storage), beside the M-number. Real-time remains a hard
  requirement.

## Then — and only then — the thinking test as stated

Phase B: with the integrated system running, screen the new host into the
10–30% band on medium/hard terminal tasks (the 14B floored 0/10 hard), verify
thinking-on actually emits and thinking-off does not, and run archive ×
thinking with the *real* gate/serve/SHOW stack and same-slice controls. The
product question (no measured benefit at 5–7× cost on arms we ship) and the
scientific question (does deliberation help when a host is in-band and memory
is trustworthy) stay separate sentences.

## Anti-drift rules (binding)

1. If the system under test lacks the emender mechanism, the result is not
   about emender; the receipt's first line must say what was actually in the
   loop. No composite claims across cells that did not share the mechanism.
2. No capability closure from an out-of-band cell. A host at 0% or 100% on a
   slice cannot test an intervention.
3. One threshold file, parent-fixed before test; a reviewer recomputes every
   headline from raw artifacts before any synthesis doc lands.
4. Self-exclusion and bit-identical-silence unit tests run before the first
   measurement; coverage numbers must be computable without the answer.
5. No new lanes. Two milestones, one owner, receipts on nvme under
   `/mnt/nvme2n1/erikg/emend/integrated/`; synthesis in docs/paper only after
   the reviewer.

## Assets

- container: `/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2` (7.3 GB)
- source: `/mnt/nvme2n1/erikg/pf-10gb.txt` (9.4 GB)
- xsa: `/home/erikg/sxgc/xsa/target/release/xsa` (`mem` subcommand; `--serve` for longest-match, one-shot `--jsonl` for positions)
- host: `Qwen/Qwen4-35B-A3B-FP8` at `/mnt/nvme2n1/erikg/hf` (59 GB, TP=2 on GPUs 4,5, vLLM 0.35, port 8121)
- code: `integrated/` (xsa_client, blocks, gate, constants, tests) — 5 tests pass incl. self-offset position recovery in the 10 GB index
- old host kept for A/B: Qwen3-14B vLLM server pid 3225814 on GPU 7

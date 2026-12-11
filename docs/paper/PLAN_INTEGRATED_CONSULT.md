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

**Three conditions, never mixed.** An earlier draft conflated compression
(in-index) with QA (held-out documents); they have different self-match rules.

**A. in_index — the compression setting.** Cuts from pf-10gb, the indexed
corpus; the query's own position is a legitimate match and the match-local
block around it is the mechanism that produced +0.7083 bpb. Arms:
no-store baseline; match-local **self-included** block (the mechanism);
match-local **self-excluded** block (positions whose blocks intersect the
scored continuation removed — the external-redundancy diagnostic; if no block
survives, output must be bit-identical to no-store). M1 PASS: self-included
beats no-store by ≥0.5 bpb with paired 95% CI excluding 0 AND per-document
sign test p<1e-6, A/A bit-identical. The self-excluded effect is reported
beside it: it quantifies how much of the gain is in-index rather than external
redundancy. (ar-slice-1gb is NOT a fresh control: its first 1 GB is
byte-identical to pf-10gb's prefix.)

**B. fresh — the deployment/gate setting.** Cuts from
freshcorpus/corpus/fresh.bin (collected post-cutoff; external by
construction). No self position exists. Report gate-open rate by MEM band
(exact-64 / 32–63 / <32), bpb vs the no-store arm with paired CI and sign
test, and bit-identity wherever the gate is closed. PASS: no CI-excluded harm
on fresh. The measured reason this gate needs tuning: in a 40-sample probe,
28/40 fresh queries shared a ≥32-byte exact suffix with the corpus and 2/40
matched all 64 bytes — a length-32 gate would leak constantly.

**C. QA / terminal — later phase.** Document-disjoint by m15 exact document
id (the `docstarts probe` mechanism), answer-free coverage, no self position.
The coverage rule applies here and to all task-shaped evaluation; it does not
apply to the compression condition, where the index contains the corpus.

**M2 (loop, in condition A):** add refresh; PASS if the loop beats
single-consult at equal budget with CI + sign test, and the causal
volume-matched one-shot control does not reproduce it (the −0.37 and its
mechanism claim). The volume control uses the same number of blocks (and
bytes) retrieved from the **first boundary only** — never blocks selected
from future prefixes. An earlier draft moved future-boundary blocks to the
front and leaked target information; it was discarded before measurement. If
the first query cannot fill the block budget, the repeated first block is the
control and the byte match is asserted per row.

- Latency: end-to-end tokens/s and per-consult ms measured uncontended. Current
  measured state on c10g-k6: positions one-shot 60 ms (steady); new
  `mem --serve --positions` has a good median (~9 ms at jobs=4) but a long
  LF-walk tail (mean 34 ms; jobs=1 mean 114–374 ms). sxgc has the numbers and
  was asked about bounded-LF/located fallbacks. Real-time remains a hard
  requirement; both paths are reported, neither is hidden.

## Implementation status (2026-12-11)

- `integrated/` package: xsa_client (one-shot positions, batched query,
  persistent longest-match serve with corrected `<IIQ` frame and optional
  positions), docstarts probe (m15 exact doc ids), match-local blocks with
  doc/window exclusion, answer-free gate, fixture builder, tests pass.
- Fixture: dev build complete — 30 in-index cuts (pf-10gb) + 30 fresh cuts
  (freshcorpus, external), one cut per document, container and both sources
  sha256-receipted. Fresh-side n is document-limited; 30/30 sign-test wins
  still clear p<1e-6. Test split untouched.
- Dev scaffold on the 14B host (NOT a result): in-index self-included bpb
  0.682→0.216 (Δ +0.466 [+0.395, +0.544], 30/30, p=1.9e-9); self-excluded
  external-redundancy effect ≈0 after agreement gating; fresh coverage-gate
  opened 9/29 and T1 beat T2 (0.216 vs 0.269), so T1 is the scaffold
  candidate only. The 0.466 mean is below the pre-registered 0.5 bar, so M1
  is not claimed.
- M2 archive (coverage gate, before the agreement fix): in-index refresh beat
  causal volume-matched by +0.045 [+0.009, +0.080] (19/9, sign p=0.087) and
  no-store by +0.480 [+0.383, +0.573] (29/1); fresh refresh opened 5/29, all
  five harmful, and always-refresh lost −0.265 [−0.289, −0.235] (0/28
  non-tied). That killed the coverage gate at multi-point refresh.
- Agreement gate final on the 14B scaffold (NOT a result): fresh gated arms
  all close — 0/29 opens, refresh/volume/single bit-identical to no-store,
  closed identity 29/29; always-refresh remains catastrophic (−0.2645
  [−0.289, −0.235], 0/28 non-tied). In-index refresh vs no-store +0.480
  [+0.383, +0.573] (29/1); vs single +0.053 [+0.018, +0.086] (21/9,
  p=0.043); vs causal volume-matched +0.045 [+0.009, +0.080] (19/9,
  sign p=0.087 — CI excludes 0 but the sign test does not, so the
  positioning claim is not yet made). External-only arms closed identity
  29/29; no external redundancy win.
- Development host Qwen3-30B-A3B-FP8 (dev only, test NOT run): T1 selected
  (self-included 0.222 vs T2 0.277; T1 30/30, T2 29/1; fresh always-show
  harm T1 −0.0157 vs T2 −0.1172, agreement gate closes fresh 0/29 on both).
  M1 self-included Δ +0.4621 [+0.393, +0.535] (30/30) — below the 0.5 bar.
  M2 refresh vs no-store +0.462 [+0.366, +0.556] (29/1); vs single +0.043
  [+0.009, +0.076] (21/9, p=0.043); vs causal volume-matched +0.037
  [−0.001, +0.073] (19/9, p=0.087) — bar missed. Per the freeze rule, the
  test split stays untouched; the next host is evaluated on dev only.
- Positions mode measured: unbounded LF walks are the tail (p50 527 ms on
  64-byte MEMs); `--positions-lf-budget 24` caps p50 to ~14 ms but returns
  positions in only 6–11% of frames on c10g-k6 (offsets valid). sxgc asked for
  a direct-SA `query --serve` and a 1/32 (maybe 1/16) companion; v1 uses the
  steady 60 ms one-shot path and async refresh, never per token.
- Qwen4 serving is BLOCKED on infrastructure, not on the model: the official
  vLLM nightly needs CUDA 13 (`libcudart.so.13`) while this box's driver is
  570 / CUDA 12.8, and the SGLang day-0 recipe lists only SM90/SM100/SM12x
  hosts (not RTX 6000 Ada / SM89). Options being weighed: driver/node upgrade,
  SGLang day-0 image, or GGUF for generation plus a separate teacher-forcing
  path. The 14B server (GPU 7) is scaffolding for pipeline validation only;
  no result will be reported on it as a Qwen4 result.

## Then — and only then — the thinking test as stated

Phase B: with the integrated system running, screen the new host into the
10–30% band on medium/hard terminal tasks (the 14B floored 0/10 hard), verify
thinking-on actually emits and thinking-off does not, and run archive ×
thinking with the *real* gate/serve/SHOW stack and same-slice controls. The
product question (no measured benefit at 5–7× cost on arms we ship) and the
scientific question (does deliberation help when a host is in-band and memory
is trustworthy) stay separate sentences.

## Freeze rule (before any test-split measurement)

- Template selected on the development host by in-index self-included bpb
  (T1 vs T2); fresh gated harm is the tie-breaker. Selection is per host and
  must be repeated on the target host.
- Gate is the agreement rule (≥2 eligible positions, identical 32-byte
  continuations after the exact MEM) unless the development host shows it
  harmful; if changed, the change and reason are recorded before the test.
- M1 PASS (test): self-included Δ ≥0.5 bpb with paired 95% CI excluding 0
  AND exact sign test p<1e-6 AND fresh gated bit-identical to no-store.
- M2 PASS (test): refresh beats the causal volume-matched control with paired
  95% CI excluding 0 AND sign test p<0.05 (for n=28, at least 20/28 wins);
  refresh-external is a diagnostic, not a pass criterion.
- If the development host misses a bar, the test split is not run; the miss is
  recorded and the next host is evaluated on development only.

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

- xsa: `/home/erikg/.cargo/bin/xsa-257f23ac6d7d` (`mem --serve --positions`
  for positions; one-shot `mem --jsonl` as the steady 60 ms path; `docstarts
  probe` for m15 exact doc ids)
- container: `/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2` (7.3 GB)
- source: `/mnt/nvme2n1/erikg/pf-10gb.txt` (10,000,000,000 B)
- fresh source: `/mnt/nvme2n1/erikg/emend/freshcorpus/corpus/fresh.bin`
- host weights: `Qwen/Qwen4-35B-A3B-FP8` at `/mnt/nvme2n1/erikg/hf` (59 GB)
- code: `integrated/` (xsa_client, docs, blocks, gate, fixture, score,
  evaluate, analyze, constants, tests)

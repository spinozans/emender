# Emender

**Emending neural memories.**

To *emend* is to correct a text — not rewrite it. Emender is the research
program that does the same thing to a language model: keep the model **frozen**
and emend its output distribution with what a growing external memory knows.

The current program, in one paragraph: a frozen host model is run beside a
**suffix-array archive** over a large text corpus. At every byte, the archive is
consulted for the continuations that actually followed the current context, and
a **tiny learned gate** — four scalar parameters, `λ = σ(w·f + b)` over simple
per-position features — mixes the archive's continuation distribution into the
host's output distribution. Nothing about the host changes. The memory grows by
appending text. The result is large measured compression gains on general
natural language, concentrated exactly where the host is weakest.

## The headline result: the Olmicro ladder

Five frozen Ai2 Olmicro base models (275M → 2.7B, byte-complete tokenizer,
fixed architecture, only scale varying), each gated against the same 100 GB
Pile archive:

| size | frozen bpb | gated bpb | lift |
| --- | --- | --- | --- |
| 275M | 0.9384 | 0.7668 | 18.3 % |
| 450M | 0.8832 | 0.7287 | 17.5 % |
| 810M | 0.8294 | 0.6910 | 16.7 % |
| 1.4B | 0.7816 | 0.6563 | 16.0 % |
| 2.7B | 0.7389 | 0.6245 | 15.5 % |

- **450M with the archive beats 2.7B without it** (0.7287 vs 0.7389).
- The lift falls with capability: −2.84 pp per decade of parameters
  (R² 0.987). The gate measures *what the host still doesn't know* — a
  capability curve, not a size curve. In equivalent frozen parameters the
  archive is worth ~7× at 275M, ~3.7× at 2.7B.
- The frozen scoring path was re-verified against the library's own logits at
  all five sizes (max Δ < 2e-5 nats/token) — the ladder stands as published.
- Full table, methods, and pre-registrations:
  [`docs/paper/RESULT_OLMICRO_SCALING.md`](docs/paper/RESULT_OLMICRO_SCALING.md) and
  [`docs/paper/PAPER_CORE.md`](docs/paper/PAPER_CORE.md).

## What the mechanism is (and is not)

- **The memory is a suffix-array archive consumed as a carried recurrent
  state**: `state_{t+1} = descend(state_t, x_t)`, a stack of suffix-array
  intervals, O(1) per byte, growing with the corpus rather than the sequence.
  It is the level-set structure of the string kernel
  `K_t(p) = Σ_d α_d · 1[p ∈ I_d]`; hard backoff across depths is a one-hot α.
  See [`docs/systems/NOTE_SUFFIX_STACK_STRING_KERNEL.md`](docs/systems/NOTE_SUFFIX_STACK_STRING_KERNEL.md).
- **The gate is calibration, and its address is the output distribution.**
  Four scalars capture nearly all of the archive's value. Every route into
  model internals loses out of sample (residual blocks, hidden-state probes,
  per-candidate bilinear trust); every archive-side refinement (verified-copy
  channels, depth interpolation, temperature) is subsumed by the gate.
  Low-dimensional convex fits transfer; high-dimensional reads memorise ~128
  calibration documents.
- **Size beats match.** On identical text, a 100 GB *foreign* archive beats a
  1 GB *matched* archive (+0.046 bpb). Build the biggest archive you can; the
  corpus is secondary. And lift rises ~4× from 1 GB to 100 GB with no sign of
  saturation.
- **It is a codec-with-archive, measured honestly.** In-archive self-match is
  the function, not a leak — the counterweight is the out-of-index arm, where
  62 % of the lift survives on documents the archive has never seen
  (+0.208 bpb). Similarity is reported as a covariate, never used as an
  exclusion filter; only same-document copies are removed.
- Across six heterogeneous hosts the lift orders by host weakness: Falcon-H1-7B
  8.7 %, Qwen3.5-2B 11.5 %, Qwen3-8B 13.9 %, GLA-1.3B 16.5 %, GDN-2 24.2 %,
  OLMo-2-1B 30.7 %. See
  [`experiments/expressivity_tasks/retrieved_span_effects/suffix_attention/RESULT-SAL7-WAVE1.md`](experiments/expressivity_tasks/retrieved_span_effects/suffix_attention/RESULT-SAL7-WAVE1.md)
  and the sealed SAL-5 result in the same directory.

## Where the work is now

The paper nucleates on the Olmicro ladder
([`docs/paper/PAPER_CORE.md`](docs/paper/PAPER_CORE.md)); the public narrative is in
[`docs/paper/EMENDMENT_ARC.md`](docs/paper/EMENDMENT_ARC.md). Active fronts:

1. **Post-cutoff replication** — the ladder re-run on documents *provably*
   published after the models' release dates, using the collector under
   `freshcorpus/` (arXiv / Crossref / SEC EDGAR adapters, per-document
   publication timestamps, mechanical provenance receipts). This is the
   experiment that converts the compression result into a knowledge claim.
2. **Generation, not just scoring** — does the archive make the model *choose*
   better, not merely calibrate better? Top-1 accuracy, flip rates, and flip
   direction against reality; plus blinded pairwise judging by independent
   models with versions recorded.
3. **The context-window archive** — index the running session itself instead of
   a corpus. Measured: 2.5–3.2 % (an order of magnitude below a big corpus, so
   the big archive is where the value is), and a clean self-poisoning result:
   indexing the prompt is benign, indexing the model's *own output* pushes a
   3:1 tail of samples into loops. Rule: **index the prompt, never your own
   output.**
4. **Archive growth at scale** — beyond-100 GB size curves and the filtered
   Common Pile index, blocked on index builds in progress.

The shared scoring/gating harness (`emend_core`) is exercised by these lanes;
its asserted scoring path (hard equivalence to library logits) is the reason
the Olmicro verification passed at all five sizes.

## Working agreements

- Frozen hosts only. Gates are fit on calibration documents and evaluated once.
- Identity-at-init, frozen state_dict shas, and scoring-path equivalence
  (<2e-4 nats/token) are hard assertions, not best practices.
- Selection on calibration data only; test sets opened once.
- Population labels on every table ("in-container Pile; host exposure likely
  and unverified", or the out-of-index variant).
- A gate that scores worse than its own frozen host fails the lane.

## History: the recurrent-model program

Emender began as a family of pure recurrent language models built from many
small nonlinear matrix memories (**nonlinear delta memory**, NDM): a
delta-correcting update in which the head reads what memory already returns,
then writes the activated error back. That program produced the E88 fused
Triton implementation, the E97 split-edit recurrence, public 1.3B/4B releases,
and the Lean formal core in `formal/lean/`. It is retained in full — models,
kernels, proofs, and the v0.2 release hub under `docs/` — as the provenance of
this repository. The emending program grew directly out of it: both are about
memories that admit error and write a correction.

- v0.2 release hub: [`docs/archive/frontier/RELEASE_V02_PUBLIC_RELEASE_HUB.md`](docs/archive/frontier/RELEASE_V02_PUBLIC_RELEASE_HUB.md)
- E97 generation and checkpoints: [`docs/archive/legacy/E97_CHECKPOINT_LOADING_AND_GENERATION.md`](docs/archive/legacy/E97_CHECKPOINT_LOADING_AND_GENERATION.md)
- Lean trusted core: `formal/lean/` (checks in CI; rejects `sorry`, `admit`,
  `axiom`, `opaque`, `native_decide` in the trusted closure)

## Repository layout

- `experiments/expressivity_tasks/retrieved_span_effects/suffix_attention/` —
  the emending program: SAL protocols, sealed results, the emendment contract.
- `docs/` — paper core, Olmicro ladder, arc notes, theory notes, release hub.
- `ndm/`, `train.py`, `formal/`, `paper/`, `provenance/` — the recurrent-model
  history and its formal core.

## Checks

```bash
python -m pytest tests -m "not gpu"
python -m py_compile train.py scripts/*.py ndm/triton/*.py ndm/models/e88_fused.py

cd formal/lean
scripts/check_paper_core.sh
scripts/check_trusted_no_placeholders.sh ElmanProofs.lean
```

## Provenance

The nonlinear delta-memory mechanism was developed in public in `ekg/elman`
(`6f0724f`) and `ekg/elman-proofs` (`5082610`); commit anchors are under
`provenance/`. This repository is the clean implementation, experiment, and
proof artifact — first for the recurrent models, now for emending.

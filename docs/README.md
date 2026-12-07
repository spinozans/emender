# Emender — documentation index

Entry point for the repository's evidence and design documents. Dated
`REPORT_<date>_PROGRAM_STATE.md` files are the running "where we are" series;
the newest one is the current snapshot.

**Start here:** [`REPORT_2026-12-05_PROGRAM_STATE.md`](REPORT_2026-12-05_PROGRAM_STATE.md)

## The paper (synthesis and evidence)

The programme nucleates a paper around the Olmicro fixed-architecture scaling
ladder. Claims are measurements of *behaviour* — the mechanism has prior art
(stated and credited in `RELATED_WORK.md`).

- [`PAPER_CORE.md`](PAPER_CORE.md) — contribution framing, mechanism with antecedents, the ladder, the capability law
- [`RESULT_POSTCUT.md`](RESULT_POSTCUT.md) — post-cutoff lift, controls, value structure, capability law, integrity, caveats
- [`RESULT_GENERATION.md`](RESULT_GENERATION.md) — generation arc: byte-consistency, the regime switch, the closed internals (14 sections)
- [`RESULT_OLMICRO_SCALING.md`](RESULT_OLMICRO_SCALING.md) — the Olmicro ladder verification and scaling numbers
- [`PLAN_MEM_ATTENTION.md`](PLAN_MEM_ATTENTION.md) — the architecture the 12-06 measurements converged on: attention over the archive with alignment-structural weights (placement posterior, multiplicity-discounted); Phase A validates on banked artifacts, Phase B shares the E1/E4 walks
- [`PLAN_NEXT_EXPERIMENTS.md`](PLAN_NEXT_EXPERIMENTS.md) — the gap-closing set: E1 floor-keeps-value (law completion), E2 Pile-fit gate (confound removal), E3 pure-copy thinking, E4 width-trust, E5 coverage gate, E6 second host, E7 Elo confirmatory, E8 lagged session, E9 half-known stratum, E10 manuscript
- [`RESULT_ELOGEN.md`](RESULT_ELOGEN.md) — blind pairwise Elo league over banked generations: the ONLY winner above frozen (CI excl. 0) is freshgen-copyS3 (Elo +190.8, BT +1.099 [+0.47,+1.87]); hybrids lose pairwise; the capture arm punished 0/16 (instrument sane)
- [`RESULT_TASKLIFT.md`](RESULT_TASKLIFT.md) — the task-level verdict: NOT a null — active harm, format-masked (LAMBADA −29/−46 pp under both gates; MMLU noise is a 4-way ranking artifact); λ saturation measured three ways; the winner-feature law
- [`RESULT_THINKHOST.md`](RESULT_THINKHOST.md) — thinking host + session archive: the chain is CAPTURED by self-inclusive commits (verbatim-true 9,907/9,907, circularly); API recall 0.537→0.000, 8/8 chains cap without answering; the poison rule is reinforced, not superseded, by S3
- [`RESULT_KOTAVA.md`](RESULT_KOTAVA.md) — the "never seen before" experiment: honest negative — a 29.6 MB archive of an unseen language *regresses* held-out bpb (+226%); the host beats the citation oracle out-of-corpus; the commit regime's safety holds (0 false commits)
- [`RELATED_WORK.md`](RELATED_WORK.md) — prior art: infini-gram, PPM, kNN-LM, Bakhtin 2018, He 2021, the 2026 in-model n-gram family
- [`PLAIN_SUMMARY_OOGEN.md`](PLAIN_SUMMARY_OOGEN.md) — out-of-index generation, plain-language
- [`EMENDMENT_ARC.md`](EMENDMENT_ARC.md) — the narrative arc of the programme

## Architecture and systems

- [`XSA_MEMORY_SYSTEM.md`](XSA_MEMORY_SYSTEM.md), [`XSA_WORKBENCH_TRANSFORMER.md`](XSA_WORKBENCH_TRANSFORMER.md) — the suffix-archive memory system
- [`DESIGN_DOSSIER.md`](DESIGN_DOSSIER.md) — design dossier
- [`NDM_ARCHITECTURE_MENU.md`](NDM_ARCHITECTURE_MENU.md) — architecture options menu
- [`MEMORY_PROGRAM_SERVING.md`](MEMORY_PROGRAM_SERVING.md), [`LEARNED_MEMORY_PROGRAMS.md`](LEARNED_MEMORY_PROGRAMS.md), [`MEMORY_PROGRAM_SOURCE_SNAPSHOT.md`](MEMORY_PROGRAM_SOURCE_SNAPSHOT.md) — memory-program family
- [`RETRIEVED_SPAN_EFFECTS.md`](RETRIEVED_SPAN_EFFECTS.md) — the retrieved-span-effects research line
- [`CORPUS_GENERATION.md`](CORPUS_GENERATION.md) — corpus construction
- [`NOTE_ARCHIVE_FUTURES.md`](NOTE_ARCHIVE_FUTURES.md), [`NOTE_SUFFIX_STACK_STRING_KERNEL.md`](NOTE_SUFFIX_STACK_STRING_KERNEL.md) — forward-looking notes
- [`RESILIENT_DILOCO_COMPUTE_POOL.md`](RESILIENT_DILOCO_COMPUTE_POOL.md), [`RESILIENT_DILOCO_GAP_MATRIX.md`](RESILIENT_DILOCO_GAP_MATRIX.md) — normative resilient-DiLoCo design authority (referenced from `AGENTS.md`)
- [`STANDALONE_USAGE.md`](STANDALONE_USAGE.md) — standalone usage

## Research history and retrospectives

- [`RESEARCH_ASTRAY_POSTMORTEM.md`](RESEARCH_ASTRAY_POSTMORTEM.md) — postmortem of the research line that did not pan out
- [`EXPRESSIVITY_RESULTS_SUMMARY.md`](EXPRESSIVITY_RESULTS_SUMMARY.md) — expressivity-task results summary
- [`PROBE_METHODOLOGY_FRAMING.md`](PROBE_METHODOLOGY_FRAMING.md) — probe methodology
- [`related_work_nonlinear_rnns.md`](related_work_nonlinear_rnns.md) — nonlinear-RNN related work
- [`OPTIMIZERS-2026-report.md`](OPTIMIZERS-2026-report.md) — optimizer bakeoff report
- [`MATRIX_STATE_ELMAN.md`](MATRIX_STATE_ELMAN.md), [`MATRIX_ELMAN_TRITON_SPEC.md`](MATRIX_ELMAN_TRITON_SPEC.md), `M2RNN_*` — matrix-Elman line
- [`EMENDER_NEXT_FOUNDATION_MEMORY_ARCHITECTURE_MEMO.md`](EMENDER_NEXT_FOUNDATION_MEMORY_ARCHITECTURE_MEMO.md) — foundation memory architecture memo

## Archive

- [`archive/`](archive/) — pre-Emending report series (P1–P25, X1–X27, W3/W4, REGIME) moved from the repository root; history preserved
- `FRONTIER_*`, `E97_*`, `E88_*`, `RELEASE_*`, editorial notes — historical
  Frontier/E97-era documents kept at this level pending the docs reorganization

## Subdirectories

- `experiments/`, `validation/`, `repro/`, `operations/`, `agent-diet/`,
  `s3-audit/`, `disk-reclaim-2026-11-09/` — per-topic historical collections

---

*Index created 2026-12-05 during the root cleanup. If a document is missing
from this list, it is historical; see `archive/` or the git history.*

# Architecture B status and Emender acceptance side

**Packet:** `ARCH-B-STATUS-V1` (addendum; does not modify the frozen
`ARCH-B-DESIGN-V1` packet files)  
**Status:** SXGC has confirmed the xsa-side design and reports an implemented,
parity-gated `xsa token-view`. Emender accepts the reported interface as
compatible with the Architecture B design contract, subject to the W67
current-main re-verification and a separately authorized host-field gate.
No host-model experiment, G4/100GB/Pile, serving/scale, generation/task,
production, post-cutoff, or final-U3/C3 claim is authorized.

## Confirmation received from SXGC

- xsa main commits: `47dc4785` (feat: Architecture B token-space sidecar view
  + A3/A10 parity gate), merge `15eb645e`.
- Command surface: `xsa token-view --container C --tokenizer-sidecar MANIFEST
  --patterns FILE [--op next-token|count|query|branch] ...`.
- Exact start/internal/end token-boundary filtering; document/no-cross checks;
  `SEP=100278` explicit; `TERM=100279` forbidden; exact full next-token
  histogram/support; `OFF_CORPUS`/`FORCED`/`FORK`; named refusals; no sampling.
- Reported evidence at `/home/erikg/sxgc/gates/receipts/architecture-b/`:
  A3 20/20 patterns + 5/5 refusals; A10 81/81 + 3/3 refusals; no mutation of
  22 accepted paths.
- W67 verification lane is re-running current-main parity; this status does
  not substitute for that re-verification.

## Emender-side status

1. The design packet (`ARCH-B-DESIGN-V1`) remains frozen and hash-bound; no
   design packet file was changed by this addendum.
2. **Accepted in principle as compatible:** the implemented token-view output
   contract supplies the exact fields required by
   `Token_space_adapter_features_v1.md`:
   - `pattern`, `pattern_id`, `op`;
   - `status` (`OFF_CORPUS`/`FORCED`/`FORK`);
   - `raw_support`, `content_support`, `sep_count`, `vocab_size`;
   - full `next_symbol_histogram` including `SEP`, ascending token IDs;
   - `byte_interval_width`, rejection counters, LF/rank/token counters, timings;
   - named refusals and nonzero exits;
   - exact default path with `--exact-budget` refusal rather than silent
     sampling.
3. **Architecture B requirement satisfied by the xsa side:** one canonical
   byte container + read-only hash-bound Tier-1 sidecar + additive token-space
   view; no per-tokenizer byte container/corpus copy; Tier-2 oracle frozen and
   unmutated.
4. **Boundary reconciliation:** the earlier `design-only` language in the
   design packet is superseded by SXGC's implementation/evidence for the
   token-view itself. Host-field/adapter experiments remain unauthorized until
   W67 verification and a separate pre-registration.

## Confirmation artifact and API fields requested

Emender requests the W67 verification lane to publish one machine-readable
receipt (JSON or equivalent) that binds:

- xsa current-main commit/tested binary SHA-256 and command lines;
- the SXGC `architecture-b` receipt/result files and their SHA-256 values;
- A3/A10 `all_match`, pattern counts, refusal outcomes, no-mutation snapshot;
- asset hashes (containers, Tier-1 manifests, frozen Tier-2 oracle manifests,
  canonical vectors, tokenizer);
- cost summary and any `EXACT_BUDGET_EXCEEDED`/refusal observations.

For the token-space output contract, the Emender adapter needs the existing
`next-token` JSONL fields above to be treated as a **versioned stable schema**.
Specifically:

- one output object per input pattern, deterministic order;
- full `next_symbol_histogram` with no truncation/shortlist in exact mode;
- `raw_support == content_support + sep_count == sum(next_symbol_histogram)`;
- `pattern`/`pattern_id` preserved;
- `op=next-token` works with `--patterns-format jsonl` for large batch files;
- startup validation is done once per batch process;
- refusal behavior (invalid pattern, stale/wrong binding, `TERM`, budget) is
  fail-closed and documented.

No new output field is strictly required for adapter compatibility. A future
exact summary-only mode for very wide histograms could be considered only if
W67 cost measurements show full-histogram extraction is uneconomic; it must
remain exact and must not replace exact full-histogram parity.

## Experiment input needed later (not now)

For a future authorized token-field experiment, Emender will provide:

- a fresh document-disjoint token-context/target manifest on an approved
  development row (not the consumed S3-PD evaluation split);
- token IDs only (no target data in the query file);
- the accepted Tier-1 sidecar manifest and canonical container path;
- depth-separated patterns `d=1..16` derived from the same context window.

SXGC/W67 should confirm batch throughput and exact-budget behavior on a
representative 16-depth context file before any host evaluation is designed.

## Joint parity gate format

Emender accepts the existing `sxgc-arch-b-token-view-parity-v1` result schema
as the joint parity evidence format, provided W67 records the current-main
binary/commit and all asset/result hashes. The frozen canonical vectors remain
`canonical_oracle_vectors_v1.json` (`a6d67953…`), and the frozen Tier-2 oracle
manifests remain `9f36f27a…` / `1da7abfc…`. No Tier-2 mutation, shard rewrite,
or container mutation is permitted.

## Bound SXGC evidence inspected for this status

- `/home/erikg/sxgc/gates/receipts/architecture-b/README.md`
  SHA-256 `f2476534ba517069f3c1f95beb98b46b2c9043ce90347087cfb38d9bbe4c670a`
- `a3_parity_result.json` SHA-256
  `a7728431ef82b41e66ee3a13fed6e4d705ee94e5b860316b517355a2be128366`
- `a10_parity_result.json` SHA-256
  `5c6486d629c80d0e8379193f534f6b47cf31623524a8f2de5c86362c0d2a2fa3`
- `gate_summary.json` SHA-256
  `991cbfb1631c1432590fbe8fbc1dfeb85ef84873ec4b12c16641ea564f997156`
- `a10_depth_sample_v1.json` SHA-256
  `4d2b24f046f0ea6c49636e79f74418ef7ad03b3030f6c05baf3db4462fdb62a6`
- `a3_framing_probe_v1.json` SHA-256
  `8d92945370f87c2ae576222e7f6a3c5c1284eff17e9a5781ebe74f417a1e86e3`
- `docs/architecture-b-token-view-design.md` SHA-256
  `8f3e585f56cb7995236437f57585b67f472acdcc6d7f4cb7288f214eabb99eb6`
- Current `/home/erikg/sxgc` main binary inspected:
  `xsa/target/release/xsa` SHA-256
  `0acad183d9be767d25313a0acbc8e32e27eb43394169b871ff0cd4e234dde976`
  (W67 must bind its own tested binary).
- Frozen Architecture B design packet hashes are unchanged:
  `README.md 95c6e73d…`, `Tier1_sidecar_contract_v1.md 6f44f694…`,
  `Token_space_adapter_features_v1.md d9add896…`,
  `A3_A10_sidecar_shape_boundary_policy_v1.md 50810ea1…`,
  `Parity_eval_design_v1.md 98725411…`,
  `canonical_oracle_vectors_v1.json a6d67953…`,
  `EMENDER_DELIVERABLES_RECEIPT.json e20aded3…`.

## Outstanding boundary

- W67 current-main parity re-run and receipt: pending.
- Host-model/token-field experiment: **not authorized**; requires fresh split
  and separate pre-registration.
- G4 100 GB/Pile, serving/scale, generation/task, production, post-cutoff and
  final-U3/C3: **not authorized**.

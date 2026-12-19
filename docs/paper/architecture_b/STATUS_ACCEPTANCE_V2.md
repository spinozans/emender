# Architecture B status and W67 confirmation binding (V2)

**Packet:** `ARCH-B-STATUS-V2` (addendum; frozen `ARCH-B-DESIGN-V1` and
`ARCH-B-STATUS-V1` files remain unchanged)  
**Status:** W67 current-main confirmation received and bound. Emender confirms
the Architecture B xsa-side token-space view and versioned `next-token` schema
as accepted for the design/parity boundary. Host-field/adapter experiments
remain **unauthorized** pending a fresh document-disjoint token-context/target
manifest (token IDs only) and separate pre-registration.

## W67 confirmation bound

- SXGC merge: `be834b5eb6b8562b1d9f67a2ea97a9c8055b0f2d` (main merge);
  confirmation commit `eaf0232d`.
- Tested source main: `0f7ce42a43b51778d3f0da30c30c8c9c394ca60e`;
  `xsa/src` unchanged from implementation commit `47dc4785` / merge
  `15eb645e`.
- Fresh tested binary: `xsa/target/release/xsa`, SHA-256
  `7fd3595ba486c6566411b312e333c99607eca94a238eaccdb8a9602b8e678f76`.
- Confirmation JSON:
  `.../sxgc/gates/receipts/architecture-b/design_confirmation_w67.json`,
  file SHA-256
  `0528ce593beef1b751f54f50cc200845611afe7aea41f35345f77ed78afeb96f`;
  canonical `confirmation_sha256` (field excluded, sorted keys, no spaces):
  `5309dfd207a3303ecdb701f5a94bf50e4256d3c913c6472ef6bdfc50ddddc7fd`.
- Confirmation MD: `design_confirmation_w67.md`, file SHA-256
  `1e7d2019e0dc9607b37d6113e646b74b6ad98120103ac605396d525420d85659`.

## Fresh W67 evidence accepted

- A3: 20/20 exact patterns + 5/5 named refusals; wall 0.72 s; startup 138 ms;
  cold mean 28.4 ms; peak RSS ~57.8 MB.
- A10: 81/81 exact patterns + 3/3 named refusals; wall 65.8 s; startup
  12.9 s; cold mean 652 ms; peak RSS ~471 MB.
- No mutation: 22 accepted paths stat-snapshotted, `changed_paths: []`.
- Batch JSONL: one startup validation per batch, deterministic one-object-
  per-input output, fail-closed invalid line.
- 16-depth A10 experiment (20 patterns incl. depths 1..16) exact: startup
  10.4 s, query total 799 ms, exact-budget refusals named
  `EXACT_BUDGET_EXCEEDED`; no sampled arm.
- Code gaps: none; `xsa/src` unchanged; tests/evidence additive only.

## Stable schema confirmed

Emender confirms the adapter-facing versioned schema id:

**`sxgc-arch-b-token-view-next-token-schema-v1`**

Existing fields are sufficient; no new field is required. Required properties
confirmed:

- one JSON object per input pattern in deterministic input order, `pattern_id`
  and `pattern` preserved;
- full exact `next_symbol_histogram` with keys ascending numeric token ID;
- `raw_support == content_support + sep_count == sum(next_symbol_histogram)`;
  `sep_count == histogram["100278"]`; `TERM=100279` absent; `vocab_size=100278`;
- deterministic keys (`query_us_cold`/`query_us_warm` are the only expected
  run-to-run timing fields);
- bespoke refusals and nonzero exit; exact default, no silent sampling or
  truncation.

Any field addition/rename/reorder is a schema version bump.

## Scope and remaining boundaries

- Host-field/adapter experiment: **unauthorized**. Requires a fresh
  document-disjoint token-context/target manifest (token IDs only) and a
  separate pre-registration; no reuse/tuning on the consumed S3-PD evaluation
  split.
- Operator decision remains on cost envelope for shallow/wide contexts and
  whether an opt-in sampled arm or exact summary-only mode is ever authorized
  (neither is needed for current exact evidence; no sampled arm exists).
- Any tokenizer-sidecar spelling-table change (schema v2) is out of scope for
  this confirmation.
- No G4 100 GB/Pile, serving/scale, generation/task, production, post-cutoff,
  final-U3/C3, Tier-1/Tier-2/container mutation, or expanded claim.

## Frozen-file preservation

The frozen `ARCH-B-DESIGN-V1` packet (`README.md 95c6e73d…`,
`EMENDER_DELIVERABLES_RECEIPT.json e20aded3…`, and the five design files) and
`ARCH-B-STATUS-V1` (`STATUS_ACCEPTANCE_V1.md e18781a0…`,
`STATUS_ACCEPTANCE_RECEIPT.json 52a5fdc0…`) are unchanged. This V2 addendum is
the current W67-bound status; no frozen design file was edited.

# Architecture B Emender deliverables — design packet

**Packet:** `ARCH-B-DESIGN-V1`  
**Status:** design-only, read-only input to the SXGC Architecture B xsa-side
design driver. No prototype, code change, build, runtime gate, xsa edit, or
index mutation is authorized by this packet.

Architecture B is: **one canonical xsa byte container shared across
tokenizers + succinct immutable per-tokenizer Tier-1 sidecar + token-space
query/view + small adapter on the index**. The standalone Tier-2 token-BWT/χ
index is frozen as baseline/oracle only.

## Deliverables

| File | Purpose | SHA-256 |
|---|---|---|
| `Tier1_sidecar_contract_v1.md` | Tier-1 sidecar storage/API/fail-closed contract; succinctness; A3/A10 package anchors | `6f44f6948683af86b7a35629147e3c2cb28439c1fd14114318fca247dba5b9b4` |
| `Token_space_adapter_features_v1.md` | Token-space query contract + answer-free adapter feature requirements; SEP normalization; no-shortlist/no-silent-sampling rules | `d9add8965897690a61103d967de313f68dcf6a5db8245624956e7ba34a24549d` |
| `A3_A10_sidecar_shape_boundary_policy_v1.md` | Explicit A3/A10 manifest hashes, policy names, raw vs boundary lookup, empty/last-tail/framing/sample-row semantics | `50810ea1988d6869cc17869a297b4a17be6cac93b6af75f97287d4f1d6a80e30` |
| `Parity_eval_design_v1.md` | A3→A10 parity/cost gate design for the future token-space view; fail-closed, sampling rules, fresh host-gate boundary | `987254116564ad53a93675e6f9e071437f049a32cbae6879d15b195399052d1e` |
| `canonical_oracle_vectors_v1.json` | Frozen canonical A3/A10 token vectors + boundary/refusal anchors with source hashes | `a6d67953bd8da8e361e9e16c9e4c6ef5fcb80ba07c9626929818ce09db11a460` |

## Key references

- Existing Tier-1 reader: `emender_byte/tier1_sidecar_reader.py`
- Existing Tier-1 spec: `docs/paper/SPEC_TOKENIZER_SIDECAR_TIER1.md`
- Frozen A3 Tier-2 oracle: `.../tier2_a3_reference/manifest.json`
  (`9f36f27a…`)
- Frozen A10 Tier-2 oracle: `.../tier2_a10_reference/manifest.json`
  (`1da7abfc…`)
- Accepted query eval report: `.../tier2_query_eval/tier2_query_eval_report.json`
  (`9f0f1a0e…`)
- Frozen A3/A10 Tier-1 manifests:
  `db74eee6…` / `15cf7a5c…`
- Existing xsa A10 byte container: `c10g-k6.sxi2` (`5f133df3…`)

## Boundary of this packet

- Design only; no runtime parity gate has been run.
- No mutation of xsa, Tier-1, Tier-2 manifests, shards, or containers.
- No host-model evaluation; no reuse/tuning on the consumed S3-PD evaluation
  split.
- G4 100 GB/Pile, serving/scale, generation/task, production, post-cutoff,
  and final U3/C3 claims remain unauthorized.

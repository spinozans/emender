# Emender deliverable: explicit A3/A10 sidecar shape and boundary policy

**Packet:** `ARCH-B-DESIGN-V1`  
**Scope:** design-only reference for the Architecture B xsa-side design
driver. No new sidecar build or xsa mutation is authorized.

## Common rules

- Primary `doc_id` namespace is the m15 ordinal `0..doc_count-1`.
- Raw byte offsets and content-boundary coordinates are separate APIs.
- Boundary status set:
  `BOUNDARY`, `INTERIOR`, `FRAMING`, `DOC_END`, `EMPTY_DOC`,
  `OUT_OF_RANGE`, `CROSS_DOC`.
- Framing bytes are never `DOC_END`.
- m15 `XDOCST01` v1 stores starts only: no lengths, no SEP flags, no
  partial-tail metadata. Never infer framing from content bytes and never
  scan for `0x1E`.
- Tier-1 joins are additive: preserve m15 `doc_next`, crossing/end flags,
  continuations, and positions; never snap boundary offsets or reweight rows.
- `SEP=100278` and `TERM=100279` are never stored in the content token-ID
  stream. `SEP` is the document-end symbol in Tier-2; `TERM` is virtual and
  per shard/global classification must never contain it.

## A3 package

- Root: `/mnt/nvme2n1/erikg/emend/natural-lora-v1/wave0/byte_native_dev1/tokenizer_sidecar_a3/`
- Manifest SHA-256:
  `db74eee6296bc7511d753141bee117252dedc2837c68e129fe9be6dba1a8e5ec`
- Container SHA-256:
  `253a4e9f0f4287c867a97dbd43d2c0acffd95d94d1aa6bcaaa45474bea808b1b`
  (v10, flags825)
- Raw corpus SHA-256:
  `a5def32e0f42d7af2ce80563021fb506c62a23f483e61c048fc5febb209ae1b7`
- m15 raw member SHA-256:
  `32848b0e…f6a240`; `xsa docstarts verify --samples 100` PASS.
- `seps.bin` SHA-256: `b560dcb1…667be`, flags1, stride64, 35 anchors.
- Policy: **`xsep_v1_flags1_last_partial_tail`**, with
  `last_partial_tail=true`.
- Documents: 2,209; 2,208 declared `0x1E` framing bytes; last partial tail
  has no trailing framing byte.
- Empty-document behavior:
  - raw `lookup_byte(doc_start, doc)` on empty doc → `FRAMING`;
  - `lookup_boundary(doc_start, doc)` on empty doc → `EMPTY_DOC`.
- Last partial tail:
  - `lookup_byte(doc_last, text_len)` → `DOC_END` (virtual sentinel);
  - offsets `> text_len` → `OUT_OF_RANGE`;
  - sample-row domain at `pos >= text_len` → `OUT_OF_RANGE`, not `DOC_END`.
- Docs table is JSON in the accepted A3 package; manifest intentionally has
  `meta_sha256=null` under this policy.

## A10 package

- Root: `/mnt/nvme2n1/erikg/emend/natural-lora-v1/wave0/byte_native_dev1/tokenizer_sidecar_a10/`
- Manifest SHA-256:
  `15cf7a5c5df4cb91af4180360f2be2d3cf5c9fd7333366fc330c1fea3f726534`
- Container SHA-256: `5f133df3…` (10 GB container, v10 flags825)
- Raw corpus: `/mnt/nvme2n1/erikg/pf-10gb.txt`, 10,000,000,000 B, SHA-256
  `178f411b…`
- m15 raw member SHA-256: `4d65d358…` (crc32 `0x3635021927` / `0xd8aa0867`),
  1,606,585 docs.
- `seps.bin` SHA-256 `c3401ef9…`: flags1, stride64, 25,103 anchors; verify
  PASS.
- `meta.bin` SHA-256 `ce640f17…`: `XPM1` v1, row34, `partial_tail=1`.
- Policy: **`xpm1_pile_seps_meta_v1`**:
  - content interval for doc `i`: `[offset_i, offset_i + length_i)`;
  - every non-last document has `0x1E` at `content_end`;
  - last document is a partial tail with no trailing `0x1E`;
  - zero-length documents are explicit (23 in A10);
  - internal `0x1E` bytes are ignored (25 rows);
  - last partial tail: 49,887 B ending at 10,000,000,000 B with no `0x1E`,
    full record 67,144 B ending with SEP at 10,000,017,257.
- Docs table is 32-byte binary rows; `per_document.format` must be explicit
  for future manifests. A10/A3 policies are not interchangeable.
- Bare m15 starts are only `doc_next`; no length/framing inference is allowed.
  Never subtract one blindly from m15 spans.

## Sample-row / serve-tail domain

The accepted optional Tier-1 join tail is 32 bytes:

- `u32 status_code`: `0=BOUNDARY`, `1=INTERIOR`, `2=FRAMING`,
  `3=EMPTY_DOC`, `4=DOC_END`, `5=OUT_OF_RANGE`, `6=CROSS_DOC`;
- `u32 token_id`;
- `u64 local_index`, `u64 global_index`, `u64 doc_token_count`.

Non-boundary statuses use token sentinel `0xffffffff` and index sentinels
`0xffffffffffffffff`. The ready line appends `tier1=1` and
`tier1_manifest_sha256=...`; no-flag output is unchanged. Generic
document-scoped lookup can return `DOC_END`/`EMPTY_DOC`; sample-row domain
maps `pos >= text_len` to `OUT_OF_RANGE`.

## Existing validation anchors

- A3 Tier-1 acceptance: 68/68 checks, vector SHA-256 `1e03749b…`, result
  SHA-256 `6e10aaf9…`.
- A10 Tier-1 acceptance: vector SHA-256 `22619c36…`, result SHA-256
  `64252d5f…`; full validation SHA-256 `4f8e8e87…`, all 1,606,585 docs and
  2,454,373,233 tokens verified.
- A3 join acceptance: vector `6cdc5dc7…`, expected rows `101c43d5…`,
  validation `5d3526ca…`; 6 contexts / 261 rows with BOUNDARY 2, INTERIOR 3,
  FRAMING 256; includes raw-vs-boundary `DOC_END` and last-tail
  `OUT_OF_RANGE` cases.
- A10 join refusals: `A10_tier1_join_refusals.json`, all checks pass
  (including A3/with-meta refusal, policy refusal, stale hash refusals,
  internal-0x1E not framing, last-tail domains, bounded startup RSS).

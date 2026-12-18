# Emender deliverable: Tier-1 tokenizer sidecar contract (Architecture B)

**Packet:** `ARCH-B-DESIGN-V1`  
**Scope:** design-only, read-only input to the SXGC Architecture B design
driver. No prototype, code change, build, runtime gate, or xsa/Emender index
mutation is authorized by this document.

## Role in Architecture B

Architecture B has **one canonical byte container** (`xsa build`, SXI2) shared
across tokenizers. A tokenizer never gets its own byte container or corpus
copy. Instead, each tokenizer has an immutable, versioned, hash-bound
**Tier-1 sidecar** that maps between byte offsets and token boundaries/IDs.

```text
canonical raw bytes + xsa SXI2 byte container
        │
        ├── Tier-1 sidecar (tokenizer A)
        ├── Tier-1 sidecar (tokenizer B)
        └── Tier-1 sidecar (tokenizer C)
                    │
        token-space view / adapter over xsa
```

The sidecar is the authoritative tokenizer interpretation over the canonical
byte coordinates. Byte-space xsa behavior is unchanged.

## Stored representation (accepted Tier-1 contract)

Every sidecar must bind:

- tokenizer identity: tokenizer/config file checksum and vocabulary size;
- canonical corpus identity: container/raw/m15/seps/meta digests as applicable;
- token-ID stream: packed 17-bit content-token IDs, values `0..100277`;
  `SEP=100278` and `TERM=100279` are **never stored as token IDs**;
- token-boundary bitvector: one bit per corpus byte; content-token starts
  (boundary coordinate policy below);
- document table: primary `doc_id` is the m15 ordinal `0..doc_count-1`;
  external source docids only through explicit map/hash binding;
- per-document token counts (little-endian `u32`; hash-bound) and content
  hashes; total token count must equal the sum of document token counts;
- immutable manifest with file receipts and a manifest checksum over receipts.

Succinctness reference (A10):

| Component | A10 size |
|---|---:|
| boundary bits | 1,250,000,000 B |
| 17-bit token IDs | 5,215,543,121 B |
| document rows | 51,410,720 B |
| token-count table | 6,426,340 B |
| content hashes | 51,410,720 B |
| total tokens | 2,454,373,233 across 1,606,585 docs |

The sidecar stores no second copy of the corpus. Additional compression or
block/lazy access for token IDs is an implementation choice only if exact
random access, hashes, and refusal semantics remain unchanged.

## Required reader operations

The token-space view needs these exact sidecar operations (already exposed by
`emender_byte/tier1_sidecar_reader.py` for the accepted A3/A10 packages):

1. `lookup_byte(raw_offset, doc_id=None)` → status plus optional
   `(token_id, local_index, global_index, doc_token_count)`.
2. `lookup_boundary(content_offset, doc_id=None)` → boundary-domain lookup.
3. `token_span(doc_id, local_token_index)` → exact `[byte_start, byte_end)`.
4. `interval_tokens(doc_id, byte_start, byte_end)` → exact token-ID interval
   with boundary/refusal checks.
5. `token_ids(global_start, count)` / boundary rank-select for arbitrary token
   ranges.
6. `sample_row_join` / sample-row domain status and deterministic refusal tail
   where the xsa join protocol is used.

Boundary status set is fixed:

`BOUNDARY`, `INTERIOR`, `FRAMING`, `DOC_END`, `EMPTY_DOC`, `OUT_OF_RANGE`,
`CROSS_DOC`.

## Boundary policy is explicit, never inferred

The sidecar does **not** infer token framing or document ends from content
bytes:

- m15 (`XDOCST01` v1) stores document starts only; it has no lengths, lengths
  inference, or SEP flags;
- never scan corpus bytes for `0x1E` to infer framing;
- Pile/A10 uses the explicit `seps.bin` + `XPM1 meta.bin` policy
  (`xpm1_pile_seps_meta_v1`): content interval `[offset_i, offset_i+length_i)`,
  every non-last doc has `0x1E` at `content_end`, the last doc is a partial
  tail without trailing `0x1E`, zero-length documents are explicit, and
  internal `0x1E` bytes are ignored;
- A3 uses the declared flags-only policy
  `xsep_v1_flags1_last_partial_tail` with `last_partial_tail=true`;
- A3/A10 policies must never be substituted for one another;
- raw-offset and content-boundary coordinate APIs are distinct: framing bytes
  are never reported as `DOC_END`; empty documents return `FRAMING` for raw
  `lookup_byte(start)` and `EMPTY_DOC` for `lookup_boundary(start)`; the last
  partial tail's virtual `text_len` is `DOC_END` in document-scoped lookup
  and `OUT_OF_RANGE` in the sample-row domain; offsets `> text_len` are
  `OUT_OF_RANGE`;
- Tier-1 joins are additive only: preserve `doc_next` (m15 next start),
  crossing/end flags, continuations, and positions; never snap or reweight.

## Fail-closed validation requirements

A consumer must refuse startup or query on any of:

- manifest/checksum mismatch or missing file;
- tokenizer/config hash mismatch;
- container/raw/m15/seps/meta hash mismatch or stale binding;
- wrong/absent policy for the container (for example A3 policy against a
  Pile-meta container, or a missing required `meta.bin` for A10);
- token ID outside `0..100277`, any stored `SEP`/`TERM`, or token-count sum
  disagreement;
- invalid boundary/range/document crossing;
- any attempt to infer framing from content bytes.

No silent fallback policy or `--legacy` reader is permitted.

## Accepted packages and source anchors

- **A3:** `.../byte_native_dev1/tokenizer_sidecar_a3/`, manifest SHA-256
  `db74eee6296bc7511d753141bee117252dedc2837c68e129fe9be6dba1a8e5ec`.
  Policy: `xsep_v1_flags1_last_partial_tail`; A3 container SHA-256
  `253a4e9f…808b1b`; raw `a5def32e…ae1b7`; seps `b560dcb1…667be`.
- **A10:** `.../byte_native_dev1/tokenizer_sidecar_a10/`, manifest SHA-256
  `15cf7a5c5df4cb91af4180360f2be2d3cf5c9fd7333366fc330c1fea3f726534`.
  Policy: `xpm1_pile_seps_meta_v1`; container SHA-256 `5f133df3…` (10 GB
  container); raw `178f411b…`; m15 `4d65d358…`; seps `c3401ef9…`; meta
  `ce640f17…`; last partial tail `49,887 B`, no trailing `0x1E`.
- Reference reader/spec: `emender_byte/tier1_sidecar_reader.py`,
  `docs/paper/SPEC_TOKENIZER_SIDECAR_TIER1.md`.
- A3 boundary/join vectors: `A3_tier1_join_validation.json` and canonical
  vectors in `canonical_oracle_vectors_v1.json`.
- A10 refusal contract: `A10_tier1_join_refusals.json` (all checks pass).

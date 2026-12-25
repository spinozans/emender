# Result: four-scale XSTK2 token-space query/support/branch ladder (development-only)

## Claim row and scope

**C0-XSTK2-SCALE-LADDER-DEV1 — development-only scale-behavior experiment.**
Read-only queries over the four accepted development XSTK2 global token indexes
(100 MB, 1 GB, 10 GB, 100 GB) with the pinned OLMo Micro 275M tokenizer
(`tokenizers 0.22.2`; `tokenizer.json` `18e309ad…`, config `61ee5d65…`,
vocab `865b2fe9…`, vocab_size 100,278). Not a host-model, task, retrieval,
generation, production, serving, scale, G4, Pile, or Tier‑2 100 GB claim.

## Frozen assets and pattern set

| Scale | Container | Bytes | Logical index SHA-256 |
|---|---|---:|---|
| 100 MB | `w131-int-work/100m/out/t.xstk2` | 62,395,272 | `39bf09c4…` |
| 1 GB | `xstk2-1gb-w131/out/1gb.xstk2` (fresh W131) | 619,998,856 | `bd051d5a…` |
| 10 GB | `w131-int-work/a10/out/a10.xstk2` | 6,230,545,696 | `9b8e8748…` |
| 100 GB | `xstk2-100gb-w131/out/pile-head100.xstk2` | 62,178,216,096 | `12928f050…` |

- Product binary: `/home/erikg/sxgc/xsa/target/release/xsa` SHA-256
  `1c199efae761…`.
- Pattern set: canonical 122-pattern `predeclared_100gb_patterns.ids`
  SHA-256 `d3139b305cc167…` (pattern-list hash `ad58040e…`), identical to
  W123/W127/W130/W131 oracle set.
- Queries: exact `xsa token-view --token-index …`; `next-token`, `count`,
  `branch` on all 122 patterns; `query` on patterns whose count support is
  ≤20,000 (explicit `--exact-budget 20000`, no silent sampling/truncation).
  Runs were `-j 8`, sequential across scales, read-only; no asset mutation.

## Support / coverage / branch behavior

| Metric | 100 MB | 1 GB | 10 GB | 100 GB |
|---|---:|---:|---:|---:|
| Nonzero patterns (of 122) | 40 | 59 | 77 | 78 |
| OFF_CORPUS / FORCED / FORK | 82 / 27 / 13 | 63 / 37 / 22 | 45 / 35 / 42 | 44 / 31 / 47 |
| Raw support total | 137,717 | 1,461,915 | 14,618,051 | 145,685,502 |
| Max raw support | 40,935 | 420,081 | 4,238,965 | 43,162,466 |
| SEP total | 548 | 5,491 | 53,959 | 545,713 |
| Max histogram/branch size | 4,649 | 17,823 | 43,311 | 61,924 |
| Mean histogram/branch size | 123.4 | 469.6 | 1,230.3 | 2,271.9 |
| Sum branch sizes | 15,055 | 57,294 | 150,092 | 277,174 |

- Support grows roughly linearly with archive size (~10× per scale step);
  OFF_CORPUS falls from 82 to 44 patterns as expected; forks increase as more
  continuations appear. `count`, `next-token`, and `branch` summaries match
  exactly per scale (status/support/accounting; `other=0`, no truncation).
- Dominant top support patterns are the same across scales: `[627]` (43.16M
  at 100 GB), `[3]` (38.99M), `[1]` (31.74M). `SEP` is top next symbol on
  14/17/21/18 patterns across scales, confirming document-end branch mass is
  represented explicitly; no `TERM` appears.
- Exact query eligibility under budget 20,000:
  - 100 MB: 119/122 (over: ids 88, 89, 120);
  - 1 GB: 116/122 (over: 82, 83, 88, 89, 104, 120);
  - 10 GB: 116/122 (over: 82, 83, 88, 89, 104, 120);
  - 100 GB: 112/122 (over: 81, 82, 83, 85, 88, 89, 96, 104, 120, 121).

## Query cost (wall/RSS; read-only development measurement)

| Op | 100 MB wall / max RSS | 1 GB wall / max RSS | 10 GB wall / max RSS | 100 GB wall / max RSS |
|---|---:|---:|---:|---:|
| `count` | 0.155 s / 74 MB | 1.198 s / 660 MB | 11.225 s / 6.42 GiB | 112.78 s / 63.7 GiB |
| `next-token` | 0.153 s / 74 MB | 1.243 s / 658 MB | 10.944 s / 6.42 GiB | 106.96 s / 63.7 GiB |
| `branch` | 0.161 s / 74 MB | 1.174 s / 660 MB | 11.673 s / 6.43 GiB | 105.46 s / 63.7 GiB |
| `query` (eligible subset) | 13.67 s / 1.43 GiB | 16.87 s / 3.19 GiB | 174.70 s / 15.27 GiB | 506.48 s / 93.4 GiB |

- Index-only next/count/branch scale roughly linearly with archive size;
  100 GB index open validation + query is the dominant cost; direct-span
  `query` re-tokenizes touched documents, so its cost is document/occurrence
  dependent (no serving claim).
- All invocations rc=0 and verified `logical_index_sha256` against the
  expected pins from `TOKEN_VIEW_OPEN` journal.

## Notes and limits

- Development-only, read-only ladder; 100 MB/1 GB/10 GB/100 GB assets are
  distinct scale corpus slices; support growth is descriptive, not a
  monotonicity theorem across non-nested corpora.
- Pattern set is predeclared from Pile/Tier‑2 calibration material, not a
  random or uniform query sample; no host-model/retrieval/utility outcome is
  measured here.
- 100 GB container is the W131 fresh build whose logical index exactly equals
  the independently verified W130 container; no fresh 17.7 h verifier or
  oracle rerun was performed for W131 (accepted limitation).
- No mutual mutation of Tier‑1/Tier‑2/raw/maps/index assets; Tier‑2 remains
  oracle-only; no production/serving/scale/G4/Pile/Tier‑2 100 GB claim.

## Artifacts

Root: `/mnt/nvme2n1/erikg/emend/natural-lora-v1/wave0/byte_native_dev1/xstk2_scale_ladder_v1/`

- `ladder_report.json` SHA-256
  `9bfbe13d0d9967c5ba2084b16698e0343a034cdc65e4cd73558f9a7f37c7cc89`
- Raw per-scale op JSONL/stderr/time logs and eligible-pattern files under
  `100MB/`, `1GB/`, `10GB/`, `100GB/`.
- Runner: `emender_byte/run_xstk2_scale_ladder.py`

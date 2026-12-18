# Emender deliverable: Architecture B parity and cost gate design

**Packet:** `ARCH-B-DESIGN-V1`  
**Scope:** design-only gate plan for the future xsa token-space view. No
prototype, build, runtime gate, or host-model evaluation is authorized until
SXGC confirms the design.

## Question

Does the token-space view implemented over **one canonical xsa byte container
+ Tier-1 tokenizer sidecar** reproduce the frozen Tier-2 token-index oracle's
exact token continuation results, at acceptable query cost, without building
or mutating a token suffix index?

Architecture B replaces the standalone token-BWT/χ index with the xsa byte
index + sidecar view. The standalone index remains a frozen oracle/baseline
only.

## Frozen inputs and oracle vectors

- Canonical xsa container(s): existing accepted A10 byte container
  (`c10g-k6.sxi2`, SHA-256 `5f133df3…`) and A3 container
  (`253a4e9f…`); no rebuild.
- Tier-1 sidecars:
  - A3 manifest `db74eee6…`;
  - A10 manifest `15cf7a5c…`.
- Frozen Tier-2 oracle baseline:
  - A3 manifest `9f36f27a…`;
  - A10 manifest `1da7abfc…`;
  - accepted query eval report SHA-256 `9f0f1a0e…`;
  - A10 independent C++ oracle output SHA-256 `df3aacd2…`.
- Canonical vectors: `canonical_oracle_vectors_v1.json` in this directory
  (source hashes recorded inside). It includes:
  - A3 representative token patterns covering FORCED/FORK/OFF_CORPUS and
    short/long depths;
  - A10 representative token patterns covering FORCED/FORK/OFF_CORPUS,
    SEP-next, and multi-shard support;
  - A3 boundary/join probes covering BOUNDARY/INTERIOR/FRAMING,
    raw-vs-boundary DOC_END, empty doc, last-tail OUT_OF_RANGE, and
    sample-row sentinel tail;
  - A10 refusal-check anchors.

The exhaustive A3 (19) and A10 (42) accepted reports remain the full
reference, not only the representative vector subset.

## Stage 1 — A3 parity (first)

1. For each canonical A3 token pattern, the xsa token-space view must:
   - map token IDs to exact tokenizer bytes through the A3 sidecar;
   - require start and end token-boundary alignment;
   - return exact raw support, raw next-symbol histogram including SEP,
     content support, status, and refusal behavior.
2. Compare exactly against the frozen Tier-2 oracle:
   - status equality (OFF_CORPUS/FORCED/FORK);
   - support equality;
   - full histogram equality including explicit SEP counts and deterministic
     token ordering;
   - no TERM anywhere;
   - no cross-document matches.
3. Tier-1 boundary parity on the 6 canonical join contexts / 261 expected
   rows: BOUNDARY/INTERIOR/FRAMING statuses, raw-vs-boundary lookup,
   empty/last-tail/sample-row sentinel behavior.
4. Any mismatch is fail-closed: stop; no continuing to A10 or host scoring.

## Stage 2 — A10 parity sample (only after A3 passes)

1. Run the canonical A10 token vectors and a pre-declared stratified sample
   covering FORCED/FORK/OFF_CORPUS, SEP-next, multi-shard-oracle patterns,
   and depths 1..16.
2. Compare exactly against the frozen Tier-2 oracle:
   - support and full raw histogram equal;
   - status equal (`OFF_CORPUS` / `FORCED` / `FORK` from aggregate
     histogram, not per-shard local status);
   - SEP explicit; no TERM; no cross-document;
   - deterministic token order/tie handling.
3. Run A10 Tier-1 refusal checks and boundary probes; wrong policy, missing
   meta/seps, stale hash, or invalid boundary must refuse by name.
4. No Tier-2 manifest/index mutation or re-hashing of accepted artifacts is
   performed by the test.

## Cost measurements (required with parity)

For each stage, record:

- exact query latency: cold and warm, mean/median/p95/max, grouped by token
  context depth and by histogram support/size;
- RSS before/after and peak RSS; file descriptors/opened handles;
- xsa internal work counters if available (e.g. rank/locate/FM steps,
  occurrence checks, I/O reads);
- throughput/single-query cost and behavior under the proposed serving/batch
  path if any;
- exact filtering cost for shallow contexts vs deeper contexts;
- memory/latency baseline comparison to the frozen lazy Tier-2 reader and
  byte-space xsa query (not a serving claim).

Acceptance thresholds for cost are not set by this document; SXGC must
freeze a cost envelope before prototype execution. A query path that is
exact but operationally unusable must be reported as such.

## Sampling policy (explicit opt-in only)

- Exact occurrence filtering is the default and required for parity.
- If exact filtering is not economic for a query class, the design may define
  a **separate sampled arm** only with:
  - declared unrestricted sampling frame and token-boundary rejection rule;
  - deterministic seed/reproducibility;
  - uniform/systematic sampling design and documented non-uniformities
    (sample rows are not a randomized distribution sampler by default);
  - bias/error analysis and confidence intervals;
  - explicit refusal to silently approximate, hide a shortlist, or call a
    sampled result exact.
- Sampled results cannot satisfy the exact parity gate and cannot be used for
  a host-field gate without a new pre-registration.

## Later host-field gate (not authorized here)

Only after parity and cost are accepted:

- choose a **fresh document-disjoint development split** (do not reuse or tune
  on the consumed S3-PD evaluation split);
- use the frozen host protocol (OLMoMicro 275M BF16, single-row forward,
  full-vocab log-softmax) and the tiny token-space adapter/gate;
- pre-register the gate, decision rule, raw outputs, bootstrap/sign tests,
  target-isolation audit, and limitations before opening evaluation;
- no G4 100 GB/Pile, serving/scale, generation/task, production, or
  post-cutoff claim follows automatically.

## Prototype seam and authorization boundary

This document is design only. Before any prototype or xsa code change, SXGC
must confirm the design, files/modules, invariants, tests, rollback, and
evidence requirements for the Architecture B xsa-side driver.

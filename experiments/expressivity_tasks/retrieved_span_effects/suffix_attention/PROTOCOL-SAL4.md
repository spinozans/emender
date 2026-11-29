# SAL-4: retrieved-span content through the qualified transport

## The question

SAL-3 measured the count law (successor-frequency statistics) over the real
100 GB index: **null** (+0.00209 bpb, CI includes zero) while the zstd
full-dictionary copy channel gained **0.378 bpb** on the same probe bytes
and X43's content consultation won 2.109 → 1.657 at its scale. The
registered next question, decided by SAL-3's rule 2: does **match
content** — the literal-copy channel — improve general-language
compression at 100 GB scale, delivered through the same qualified
transport, head-to-head on the same geometry where the count law was null?

## The arms

- `local`: the SAL host alone. Both arms share one architecture
  (host time budget 576) and one input convention: a 512-byte retrieval
  slot followed by the 64 target bytes of each sub-window. The local
  arm's slot is zero-filled; the loss is only ever taken on the 64
  target positions.
- `content`: the identical host, with the retrieval slot filled by the
  window's retrieved-span content (below). The contrast is therefore
  the retrieved content's marginal value over an otherwise identical
  model, input layout, and paired start.

## The retrieved-span binding

Per role document (4096 targets): `xsa seeds <container> --windows ...
--corpus ... -j 96` with the registered constants `target_mult=50`,
`max_seeds=16`, `anchor_max_per_seed=8`, `min_len=12`, `max_len=64`,
`stride=1` (the pinned binary, sha-verified). The anchor table
(`#xsa-seeds-anchors v1`: window_id, query_offset, corpus_doc,
corpus_offset, match_len, multiplicity) is filtered:

1. **Self-exclusion**: any anchor whose `corpus_doc` equals the window's
   own document is dropped (observed live: without this filter the
   archive hands the model the probe document's own continuation).
2. **Deterministic order and cap**: per anchor, the continuation is the
   next `K=32` bytes of the container text at `corpus_offset +
   match_len`, truncated at the source document's boundary; anchors are
   ordered by (query_offset, corpus_offset) and the per-sub-window
   retrieved context is capped at 512 bytes, zero-padded at the front.

Only anchors whose `query_offset` lies inside a sub-window's 64 target
positions contribute to that sub-window's retrieval slot.

## Roles

The in-container amendment carries over verbatim: roles drawn inside the
container from the sealed registry, excluded from every ledger role
including SAL-3's 640 (the exclusion ledger grows by exactly the consumed
role sets), train-split by hash mod, length > 4096, content-deduplicated,
rank-minimum under `sal4-in-container-v1:`. Fit 512 + probe 128.

## Qualification (before any role pass)

1. **Content check**: for every retained anchor, the container text at
   `corpus_offset` for `match_len` bytes equals the window's context
   suffix ending at `query_offset` (read from the sealed text).
2. **Fan-out cross-check**: the seed length L is solved so multiplicity
   lands in the band; the count transport must agree — the depth-L class
   width ≥ multiplicity ≥ 1 and the depth-(L+1) class width < the band —
   verified against the qualified `consult` rows for a sample.
3. **Self-exclusion audit**: no retained anchor's document equals its
   window's document; the dropped count is receipted.
4. **Determinism**: a repeated pass reproduces the anchor table byte-exactly.

## Decision rules (registered before any probe opening)

1. **Positive** (pooled content − local CI excludes 0 and both seeds
   positive): the copy channel pays at system scale through the
   qualified transport — the working system's content path is measured;
   next registrations are the moment payloads and the serving-rate
   integration.
2. **Not positive**: even literal content does not help this host at
   this geometry — the placement question deepens (the X43 placement used
   a different host and out-of-index documents; the difference becomes
   the next registered axis).
3. Either way: zstd-3 plain and the full-100 GB raw dictionary baselines
   are reported (never the criterion).

## Campaign

Ledger `output/retrieved-span-effects/sal-4/campaign.jsonl`; cap 6,000
card-s; the operator's extended window (the "99-year lease" of
2026-11-28); no automatic retry; failed stages continue under new names
with retained notes; the probe opens and scores exactly once; the
SAL-3 stage machinery (gate, witness-retry, stale-freeze cleanup,
archive-less seals) carries over.

## Convention correction (validated on the real index, 2026-11-28)

The anchor table's `query_offset` is the 0-based window-frame position
where the seed **starts**; the seed spans the target bytes
`qo..qo+mlen-1` themselves. The retrieval slot therefore carries **only
the continuation** (the archive's next K bytes after the matched span,
from a foreign document, boundary-truncated) — the seed bytes are never
placed in the slot, so the slot cannot leak the target bytes. The
anchor's continuation is assigned to the sub-window containing
`qo+mlen`, where its predictive value begins.

Validated live on a real probe document (125 anchors retained, 3
self-excluded): the seed content equals the frame slice at
`frame[qo:qo+mlen]` for every anchor; every continuation is non-empty
and from a foreign document; a repeated serve reproduces the anchor
table byte-exactly. Receipt:
`receipts/sal4-anchor-validation.json`.

## Serving-rate note (do not regress to the slow path)

The seeds/mem content channel has TWO invocation forms. The windows-file
form (`--windows FILE`) re-opens and cold-walks per call: measured
**13-18 positions/s** even at `-j 96` (the locate phase does not
parallelize) — ~29 s per 4096-byte window. The framed serve form
(`--serve -j N`, or consult's transport) holds the index open and streams:
**thousands of windows per second** (the same warm path that measured
53k-350k positions/s for consult in SAL-3). Any future binding or serving
work uses the serve form. The windows-file form is for one-off probes and
oracle spot-checks only. If a plan quotes ~10-20 positions/s as the
channel's rate, it is quoting the cold path: stop and re-read this.

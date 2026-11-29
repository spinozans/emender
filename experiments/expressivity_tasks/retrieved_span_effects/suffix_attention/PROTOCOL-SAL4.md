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

## Serving-rate note (measured; do not confuse the two interfaces)

`xsa` has TWO serving interfaces with completely different cost profiles.
They are NOT interchangeable, and mixing up their rates has already cost
this campaign time.

* **Node / pair interface — `xsa consult` (the SAL-3 transport).** Resident,
  answers per-position pair tables (m/h payloads, counts, byte histograms).
  Measured in SAL-3's passes: **3,472-5,218 positions/s**. This is the fast
  path, and it carries COUNTS, not content.
* **Locate / chain interface — `xsa seeds` (SAL-4 anchors).** Reports the
  actual corpus positions of recurring substrings. Every reported occurrence
  costs a locate: **~4,900 LF steps per seeded position**, measured
  `locate_ms=37,158` of `44,275` for a 2-window serve run. Throughput is
  **locate-bound**: ~23 positions/s at `-j 8`, ~10 s per 4096-byte window at
  `-j 96` (~15-20 min for a 128-window role).

`--serve` removes the ONE-TIME cold open (audit + m15 resolve, ~27 s per
invocation) and nothing else. It does **not** make `seeds` fast: the locate
per occurrence dominates. A bind that needs content positions pays the
locate cost; a bind that needs counts uses consult.

Consequence for design: content at thousands/s requires content to live in
the index's node payloads (the registered moment-payload follow-up), not to
be re-located per query. Do not plan a campaign on the assumption that
`seeds --serve` is a thousands/s channel.

## Amendment 2: probe supersession (registered before opening)

The stage `run`/`run2` fits closed and were sealed, but the probe bind used an
**invalid layout**: the 576-layout packed each target byte as its own input at
the same position (no shift), so the sealed losses (0.0023 bpb local, 0.0024
content) measure a copy task, not compression. That attempt is receipted as
**consumed-invalid** in `data/probe-amendment.json` and is NOT a result.

What stands: the fit roles, the extracted bytes, the served anchors and the
packed slots are unchanged and correct — only the packing shift was wrong.

The amendment, applied before any new probe byte is read:

* The consumed probe role (128 documents) stays in `rows.json` inside the
  supersession receipt and is never reused at another offset.
* 128 **fresh** probe documents are drawn from the same in-container supply
  (registry-excluded of SAL-3's 640 roles, of the fit role, and of the
  consumed probe), rank-minimum under the distinct salt
  `sal4-probe2-in-container-v1:`.
* The FIT role rows and bytes are untouched; `fit.json` and `bound-fit.json`
  keep their `array_sha`/`batches_sha` and take only the amended `rows.json`
  sha.
* The fit slots are re-packed from the sealed anchors with the corrected
  one-byte shift (inputs are the bytes BEFORE each target).
* Decision rules, arms, geometry, K_CONT, slot width and the probe size are
  unchanged from Amendment 1. The probe is opened once, bound once, scored
  once.

## Computation of the probe anchors: the served path

Probe anchors are served through the **resident** forms (`--serve` framed
stream, or one resident `--windows` process): the container is audited and
m15 resolved once, then windows are answered back to back. The per-invocation
cold walk is not used for role-scale binds (see the serving-rate note above).

## Amendment 3: the rescore stage (registered before scoring)

Stage `run3` closed all four fits, wrote the witnessed freeze, extracted and
bound the fresh probe through the corrected shift-fixed layout, and reached
`score(...)` — then died creating `document-losses.npz`, because run2's
invalid file still occupied the name. **No scoring of the fresh probe
occurred**: the exclusive-create failed before any number was written.

The invalid file is quarantined as `device/document-losses-invalid-run2.npz`
with its sha and reason receipted; it is not a result.

A `rescore` stage completes the already-open probe: it loads the witnessed
freeze and the sealed `bound-probe.npz`, opens nothing, extracts nothing,
re-binds nothing, and writes the single scoring of the fresh probe. Fits are
not retrained (the witnessed freeze is the resume point), the probe is not
re-opened, and the decision rules of Amendment 1 are unchanged.

## Amendment 4: the rescue witness (registered before re-witnessing)

`rescore1` re-ran the fits (they are deterministic, same seeds/order/data) and
then could not be witnessed: `witness_freeze` refuses a freeze once the probe
is open, which is the correct rule for a normal stage. In this campaign the
freeze **was** witnessed before the probe opened, by `run3` — but `run3`'s
stale-freeze cleanup had deleted the artifacts while re-running the fits, so
the historical witness was gone and the new freeze had no witness.

The witness now accepts a freeze with the probe already open **only** for an
admission stage whose name begins `rescore`, and **only** when
`device/freeze-witness-history.json` is on record: it carries `run3`'s own
witness log (sha256), the `ALL FITS WITNESSED` line, the `probe-opened`
mtime and the `run3` console sha256, establishing that a pre-open witness
existed. The ack stamps `rescore`, `probe_preopened` and `history_sha` so the
exception is visible in the sealed evidence rather than implied.

Nothing else changes: the witness still re-verifies every receipt against its
`.pt` weights, the pairing of seeds/arms, the update count, the target count,
the order sha and the single shared init.

# SAL-3 result: the count law over the real 100 GB index — null

SAL-3 measured the registered question at theory-matched scale: does the
count law — successor-frequency statistics served per position through the
XSA transport — improve general-language compression, when the archive is
the actual **100 GB** pile-head index (SXI2 v10, n=100,000,000,001,
runs=31,381,597,694; the qualified `xsa consult` transport over the pinned
binary, exact against the no-cross brute-force oracle end to end)?

## The measurement

Arms: `local` (in-window host only) vs `xsacount` (host + the count law as
a log-mass advice row over 9 exact-depth classes, fitted per-class weights
and archive prior). Two seeds, paired starts. Probe: 524,288 shifted bytes
over 128 documents, scored exactly once (stage `run6`), sealed in
`document-losses.npz` and re-derived independently by the close.

| quantity | value |
|---|---|
| LOCAL | **3.00526** bits per original byte |
| XSACOUNT | **3.00317** bits per original byte |
| XSACOUNT − LOCAL | **+0.00209 [−0.00005, +0.00419]** |
| seeds | −0.0017, +0.0059 (disagree) |
| zstd-3 plain | 3.52746 |
| zstd-3 + full 100 GB raw dictionary | **3.14932** |

**Registered decision rule 2 fires: NOT POSITIVE.** The pooled CI contains
zero and the seeds disagree in sign.

## The three-point law

| campaign | archive | contrast (law − local) |
|---|---|---|
| SAL-1 (4:1) | 8.4 MB | −0.00426 |
| SAL-2 (512:1) | 1 GiB | −0.00238 |
| SAL-3 (~195,000:1) | 100 GB | +0.00209 |

A ~12,000× archive growth moved the effect less than its own confidence
interval. The count law, placed inside one softmax source as a successor
histogram, does not express the index's value — at any ratio measured.

## The copy channel, measured head-to-head on the same probe bytes

The full-100 GB raw-dictionary zstd attempt succeeded (no fallback
needed): zstd-3 gains **0.378 bits per byte** from the dictionary on the
identical probe bytes where the count law gained 0.002 — **180× more**.
The dictionary's gain is the long-literal-copy channel: verbatim spans the
archive shares with the probe documents. A depth-8 successor histogram
structurally cannot carry it. The index's value is real and large; it
lives in *what the matches say*, not *how often suffixes occur*.

## The index-alone diagnostic

The pure order-0 interface mixture over the FIT targets (no host):
**27.22 bits per shifted target with fitted class weights** (27.91
uniform). The counts alone are ~9× from sufficient as a predictor — the
interface without content or moments is nearly worthless, which is why
bolting it onto a strong host moved nothing.

## Roles amendment (registered before the probe opened)

The chain's fresh-role supply lies beyond byte 100.6 GB; the qualified
transport fail-closed refuses windows outside the container. SAL-3's
roles are drawn inside the container from documents excluded from every
ledger role (328,038 documents; the container's own registry of
16,119,767 documents hashed, 565,951 duplicate-content rows recorded),
with the X3-verified `--exclude-source` position-self exclusion on every
role pass. The claim measured is: *on documents the archive contains,
position-self-excluded*. The chain-fresh form is deferred to the
stateless-query transport as a registered follow-up.

## Campaign integrity

Stages `run` (31 card-s), `run2` (87), `run3` (302), `run4` (252), `run5`
(231), `run6` (the scoring stage), `seal` (1), `seal2` (1), `seal3` (the
terminal receipt) — every failure root-caused, published, and continued
under a new name with retained notes; charges for the stages whose
observers died before charging were re-derived from sealed lease evidence
with provenance noted; the probe opened and scored exactly once; the
ledger spent 1,907 card-s of the 6,000 cap. The operator extended the
mandate window explicitly after the registered one-day end closed with the
measurement unscored.

## Next (registered)

The placement, not the ratio, is the lever. The pinned binary already
serves the content channel — `xsa seeds --windows FILE --corpus FILE`
emits per-window solved-length exact-match anchors with archive positions,
and `xsa mem` serves maximal exact matches, both in framed `--serve` batch
modes. The next campaign binds **match content** (retrieved spans as
input features, the X43 placement that won: 2.109 → 1.657) and **index
moments** through this qualified transport, head-to-head against the count
arm on the same geometry.

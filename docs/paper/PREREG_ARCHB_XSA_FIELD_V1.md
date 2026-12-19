# Pre-registration: Architecture B xsa-native token-field validation gate (fresh S3-PD shard 1)

**Gate ID:** `ARCH-B-XSA-FIELD-V1`  
**Claim row:** `C0-ARCH-B-XSA-FIELD-DEV1` — development-only Architecture B
mechanism validation. Not C1/C2/C3/C4/C5 task evidence, not post-cutoff C3,
not final U3, not generation/task/production, not serving/scale/G4.

## Question

On a fresh, document-disjoint S3-PD development shard, does a frozen host
distribution improved by exact token-field statistics obtained from the
**canonical A10 xsa byte container + accepted Tier-1 sidecar through
`xsa token-view`** reduce held-out next-token log loss versus the same host
without the field?

This is the xsa-native Architecture B counterpart to the accepted frozen
Tier-2 baseline gate. No token suffix array is built or queried for features.

## Authorization and scope

Operator direction authorized continuing work after W67 confirmation. W67
confirmed `xsa token-view` exact parity and stable schema
`sxgc-arch-b-token-view-next-token-schema-v1`. No expanded claim or SXGC
review waiver is asserted; evaluation remains bounded development evidence.

## Data and split (fresh, not prior shard 00000)

- **Fresh row:** S3-PD `scale/out/s3-v2/shard_00001` (`docs.npz` SHA-256
  `b2defbd9eaf3b36874d37218778b813fb51f075925664a9626c67a6ce9113570`,
  manifest SHA-256
  `8d226c254902ccc8bb4621f86f92748b0b0198defe23d1fc1d0aa96061a71854`),
  4,096 Pile-tail documents, offsets ≥200 GiB, exact-hash excluded from
  A10/A100/external-T/known roles by the frozen S3-PD protocol. Host Pile
  pretraining exposure **unverified**. Development-only.
- Canonical tokenizer: OLMo 275m `tokenizer.json` SHA-256
  `18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300`.
- Preflight reconstructs canonical tokens 0..39 from SHA-verified Pile source
  slices and verifies every stored prefix token (24..31), target token
  (32..39), and target byte span; fail closed on any mismatch. Preflight
  receipt SHA-256 `1d75a30b8a3de4aa079be1b72e565de9d757c28b5a84d570d9b58d743350d4b9`;
  token array SHA-256
  `36016c308d020444c26ca269b42212b3e045e066b7e4c67a9af0aef096b0c344`.
- Split: lexicographic SHA-256 rank parity; even = calibration (2,048 docs),
  odd = evaluation (2,048 docs); document-disjoint; all 8 positions of a doc
  stay together.
- **Pre-registered exact-cost eligibility rule (answer-free):** for each
  document, all queried contexts (8 targets × depths 7..16) are mapped via the
  bound tokenizer to exact byte spellings and their byte interval widths are
  obtained with read-only `xsa query --count` (context-only, target never
  read). A document is eligible iff every required pattern has byte width
  **W ≤ 10**; all 8 target positions of an eligible document are retained and
  excluded documents are not host-scored. This is a context-only cost slice,
  not target selection; all exclusions are counted and reported.
  Results: calibration 1,746 eligible docs (13,968 positions, 64,465 bytes,
  eligible fold doc counts 349/348/350/359/340; 302 docs excluded); evaluation
  1,748 eligible docs (13,984 positions, 64,161 bytes; 300 docs excluded).

## Host

Frozen OLMoMicro 275M (`allenai/olmicro-275m-base`), BF16, one leased GPU
(project lane 0/4/5/7), single-row forward per `(doc,target)`, no padding,
eval mode, `use_cache=false`. Host context = canonical `ids[0:p]` for target
position `p in {32..39}` (32..39 tokens). Full log-softmax over the actual
100,352-token output vocabulary; native precision then float64 scoring. Host
target log-probability and six answer-free host features (normalized entropy,
top1, top1 margin, top5 mass, top10 mass, top50 mass) come from the same
forward. No CPU forward, no GGUF, no fine-tuning.

## xsa-native archive field

- Canonical container: A10 `c10g-k6.sxi2` SHA-256
  `5f133df37dd24cea64d410a66320b8c60831b1d565edf1df78e779e9eedaf9c7`;
  Tier-1 sidecar manifest SHA-256 `15cf7a5c…`.
- xsa binary: `/home/erikg/sxgc/xsa/target/release/xsa`, SHA-256
  `0acad183d9be767d25313a0acbc8e32e27eb43394169b871ff0cd4e234dde976`
  (current main; `xsa/src` unchanged from W67-tested `0f7ce42a` / implementation
  `47dc4785` / merge `15eb645e`).
- Command: `xsa token-view --container ... --tokenizer-sidecar ...
  --patterns FILE --patterns-format jsonl --op next-token --exact-budget 100000
  -j 1`; read-only; no Tier-2 index, no rebuild/mutation.
- **Pre-registered depth subset:** exact token-suffix depths **7..16** for
  every eligible target position. Depths **1..6 are not queried and are forced
  absent** (`present=0`, zero features/counts/totals); no sampling, shortlist,
  or approximation is used. Shallow exact filtering is `O(W × LF-walk)` and
  was measured as uneconomic on cost pilots; this is a bounded deep-context,
  low-byte-width eligibility slice, not a full 16-depth/all-position comparison.
- Exact output contract: `sxgc-arch-b-token-view-next-token-schema-v1`;
  full `next_symbol_histogram`, `raw_support == content_support + sep_count ==
  sum(histogram)`, `SEP=100278` explicit, `TERM=100279` forbidden, status
  `OFF_CORPUS/FORCED/FORK`, deterministic ascending histogram keys.
- Consumer estimator `content_token_split_sep`: pop SEP count; content counts
  and denominator are content only; depth absent iff `content_support==0`;
  SEP retained as `boundary_count`, `raw_support=content+sep`. Target token
  never enters query/features/gate/selection; target read only after answer-
  free summary for `target_counts`.
- Features: frozen 21 A3 v2 depth features + 6 host features; depths 1..6
  masked absent; depths 7..16 filled from exact xsa histograms; top4 ties
  `(-count,token_id)`; host-dependent columns from same host forward.
- Fail closed on any hash/tokenizer/alignment/quote/schema/accounting/TERM/
  budget/complexity/finite-probability error. No silent fallback or sampling.

## Adapter gate

Fixed `rich_independent` variant from prior pre-registration: 21 depth
features, 6 host features, 12 hidden tanh host-conditioned encoders,
independent Dirichlet smoothing, learned softplus alpha+1e-6, feature
standardization on training rows only, Adam lr0.05 wd1e-4, max600 epochs,
patience60. Five calibration folds; each fold trains on the other four and
early-stops on its held-out calibration fold; checkpoints frozen and hashed
before evaluation extraction/scoring. Evaluation scored once with the
arithmetic-mean five-model probability ensemble. No variant/hyperparameter
tuning on this shard.

## Evaluation and decision

Primary metric: `delta_bpb = emended_bpb - host_bpb` over all 13,984 eligible
evaluation positions / 64,161 target bytes. Document-cluster bootstrap 20,000
resamples (seed 20261217) over the 1,748 eligible evaluation documents. **PASS only if
`delta_bpb < 0` and the entire 95% bootstrap interval is < 0.** Otherwise
negative/inconclusive; no tuning on shard 1.

Secondary (reported regardless): host/emended bpb, delta bits, better/worse/
tied positions, exact document sign test, documents improved/worse, depth/
support/coverage and target-seen/absent diagnostics, boundary/SEP fraction,
token-type breakdown, host weights, raw highest-gain/loss examples, per-row
and per-document arrays. Note target-unseen cost is structural for any
nonzero archive weight; report it explicitly.

## Boundaries

No full 16-depth/multi-tokenizer/general memory claim; no A3/C2/C4 claims;
no post-cutoff/C3/final U3; no generation/task/serving/scale/production/G4;
no host exposure guarantee; no Tier-1/Tier-2/container mutation; no reuse of
the consumed S3-PD shard 00000 evaluation split; no tuning on shard 1.

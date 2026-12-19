# Result: Architecture B xsa-native token-field validation gate (fresh S3-PD shard 1)

## Claim row and scope

**C0-ARCH-B-XSA-FIELD-DEV1, gate `ARCH-B-XSA-FIELD-V1`** —
development-only Architecture B mechanism validation. One canonical A10 xsa
byte container + accepted Tier-1 tokenizer sidecar + exact `xsa token-view`
features (depths 7..16) on a fresh, document-disjoint S3-PD shard 1 context-
width≤10 slice. This is not a full 16-depth or multi-tokenizer claim, not
C1/C2/C3/C4/C5 task evidence, not post-cutoff C3, not final U3, not
generation/task/production, not serving/scale/G4. S3-PD host pretraining
exposure is **unverified**. No Tier-1/Tier-2/container mutation; the consumed
S3-PD shard 00000 evaluation split was not reused.

## Pre-registration and inputs

- `docs/paper/PREREG_ARCHB_XSA_FIELD_V1.md` SHA-256
  `06fc5044b0631420338dfe54b7a6fa838ee7b473826ae8feabab44930e294efb`
- `docs/paper/PREREG_ARCHB_XSA_FIELD_V1.json` SHA-256
  `216aedc081ed899864bb15ca906fd82a0dbe8495e707729bcae2220c94ed7686`
- Fresh data: S3-PD `shard_00001` `docs.npz` SHA-256
  `b2defbd9eaf3b36874d37218778b813fb51f075925664a9626c67a6ce9113570`,
  manifest `8d226c254902ccc8bb4621f86f92748b0b0198defe23d1fc1d0aa96061a71854`;
  Pile-tail offsets ≥200 GiB; exact-hash excluded from A10/A100/external T and
  known roles by protocol.
- Preflight verified all 4,096 source SHA-256s and canonical tokenizer
  alignment (prefix tokens 24..31, target tokens 32..39, target byte spans):
  receipt `1d75a30b…`, token array `36016c30…`.
- Lexicographic content-SHA-256 rank parity split: calibration 2,048 docs /
  16,384 positions / 73,873 bytes → eligible 1,746 docs / 13,968 positions /
  64,465 bytes (folds 349/348/350/359/340; 302 docs excluded); evaluation
  2,048 docs / 16,384 positions / 73,755 bytes → eligible 1,748 docs /
  13,984 positions / 64,161 bytes (300 docs excluded).
- **Answer-free eligibility rule:** a document is retained iff every exact
  depth 7..16 context pattern across its 8 targets has xsa byte interval
  width ≤ 10, measured read-only by `xsa query --count` over exact token
  spellings; no target enters eligibility. All 8 targets of eligible documents
  are kept; excluded documents are not host-scored and are counted.

## Host, xsa token view, and adapter

- **Host:** frozen OLMoMicro 275M BF16, GPU 4 (`NVIDIA RTX 6000 Ada`),
  single-row forward per `(document,target)` with no padding; host context =
  canonical `ids[0:p]` (32..39 tokens); full 100,352-vocab log-softmax.
- **Archive:** A10 xsa container `c10g-k6.sxi2` SHA-256 `5f133df3…`,
  Tier-1 sidecar `15cf7a5c…`; `xsa token-view` binary
  `/home/erikg/sxgc/xsa/target/release/xsa` SHA-256 `0acad183…`, schema
  `sxgc-arch-b-token-view-next-token-schema-v1`. Exact `next-token` results
  were read for depths 7..16; depths 1..6 were pre-registered unqueried and
  forced absent. No featurization used Tier-2 index queries; no rebuild or
  mutation.
- **Estimator:** `content_token_split_sep`; `SEP=100278` explicit excluded
  boundary branch; `TERM=100279` never present; `raw_support == content_support
  + sep_count == sum(histogram)`; exact full histogram, no sampling or
  shortlist.
- **Gate:** fixed `rich_independent` five-fold calibration-only ensemble
  (21 depth features, 6 host features, hidden 12, independent Dirichlet
  smoothing), seeds 20261216..20261220; frozen manifest SHA-256
  `630471a3…`; checkpoints `dfda87db…`, `569b2dff…`, `6aa72a1f…`,
  `8caabba9…`, `db6e53e6…`. Target-isolation/same-forward audit passed:
  `38a46609…`.
- Extraction: calibration archive `343adafe…`, calibration field `0607f95c…`;
  evaluation archive `11e7e935…`, evaluation field `21d867c5…`. Calibration
  xsa token-view wall 44.8 s; evaluation 48.8 s; host extraction 384.6 s and
  362.3 s respectively.

## Calibration diagnostic (not decision)

Five-fold calibration OOF (each fold early-stopped on its held-out fold;
optimistic; not used for pass/fail):

- host `1.0022978` → emended `0.9823984` bpb, Δ **−0.0198994** bpb;
  1,336/1,746 documents improved; mean host weight `0.9685`.

## Frozen evaluation result (one pass)

| Metric | Host | Emended | Delta |
|---|---:|---:|---:|
| Bits per byte | 0.9994126 | 0.9779143 | **−0.0214983** |
| Total bits | — | — | **−1,379.35 over 64,161 bytes** |
| Positions better / worse / tied | — | — | 426 / 302 / 13,256 |
| Documents improved / worse / tied | — | — | 1,331 / 342 / 75 |

- Document-cluster bootstrap 95% CI (20,000 resamples, seed 20261217):
  **[−0.0294387, −0.0146395]**; point estimate −0.0214983.
- **Pre-registered gate decision: PASS** (`delta_bpb < 0` and whole CI < 0).
- Mean host weight: `0.9719`.
- Exact document-level two-sided sign test: 1,331 improved vs 342 worse
  (75 tied), p ≈ 1.52e−137 (descriptive); position-level exact sign test
  426 vs 302, p ≈ 4.9e−6.

### Coverage and concentration

- Only **728 / 13,984 positions (5.2%)** had any present depth 7..16 on the
  width≤10 slice; mean present depths `0.226`. Depths 1..6 were forced absent
  by pre-registration; `13,256` positions tied exactly (host retained).
- **Target seen** (post-hoc label; target count >0 at any present depth):
  446 positions, Δ **−1,498.40 bits** (426 better / 20 worse). **Target
  unseen:** 13,538 positions, Δ **+119.04 bits** (282 worse; 13,256 ties).
- Depth bands (complete supplement): depth 13–16 has 223 positions (1.6%) and
  supplies **71.7%** of net gain (Δ −989.28 bits, −0.9795 bpb; 208 better /
  15 worse); 8–12 has 233 positions and supplies 22.0%; depth 7 has 272
  positions and supplies 6.2% (90 better / 182 worse); none has 13,256 ties.
- Support bands: support-1 607 positions supplies **94.8%** of net gain
  (Δ −1,308.37 bits, 399 better / 208 worse); support 2–4 97 positions
  Δ −73.52 bits; support 5–16 24 positions Δ +2.54 bits; support 17+ absent.
- Top-10 documents supply 44.8% of net gain; top-20 68.4%; top-50 >100%
  (gains offset by other documents).
- Token types: word-like 11,961 positions Δ −1,190.68 bits; punctuation
  1,660 positions Δ −157.52 bits; whitespace 363 positions Δ −31.15 bits.
- Top-1 diagnostics (candidate-only; full-vocab emended argmax not retained):
  host top-1 accuracy 0.3993; deepest archive top-1 accuracy 0.0294 overall,
  0.9215 on seen positions vs host 0.5112 on seen positions.
- Raw highest-gain examples are exact depth-16 support-1 continuations
  (e.g., host prob ~1.7e−7 → emended 0.919, −22.4 bits; next token chain
  improves again); highest-loss examples are target-unseen rows
  (e.g., +4.4 bits).

## Interpretation and limits

The xsa-native Architecture B path **works end-to-end with the frozen host**:
exact `xsa token-view` token-field features improve held-out next-token log
loss by **−0.0215 bpb** on this fresh development slice, with document-
clustered CI entirely below zero and a positive document sign test. The gain
is concentrated in rare deep exact contexts (depth 13–16 and support-1 supply
most gain), with very high coverage sparsity (5.2% of positions present) and
structural target-unseen cost.

Boundaries: this is a **bounded deep-context, low-byte-width slice**, not a
full depths-1..16 or all-position result; depths 1..6 were unqueried; 300/
2,048 eval docs (and 302/2,048 cal docs) were excluded by context-only width
eligibility; S3-PD host Pile exposure is unverified; no multi-tokenizer,
generation, task, serving/scale, G4, post-cutoff or final U3/C3 claim. No
follow-on gate is automatically authorized.

## Artifacts and hashes

Root: `/mnt/nvme2n1/erikg/emend/natural-lora-v1/wave0/byte_native_dev1/arch_b_xsa_field_v1/`

| Artifact | SHA-256 |
|---|---|
| `preflight_receipt.json` | `1d75a30b8a3de4aa079be1b72e565de9d757c28b5a84d570d9b58d743350d4b9` |
| `preflight_tokens_0_39.npz` | `36016c308d020444c26ca269b42212b3e045e066b7e4c67a9af0aef096b0c344` |
| `calibration_byte_widths.json` | `d81e66ea188f7824cf22d3cfcf68085213a4231f199ca0cf5144cd96df1f714e` |
| `evaluation_byte_widths.json` | `f6c815aa451d79549aaf91dd7384393c73a386cf3d8bd10036a99a94c20cd6b9` |
| `cal_archive.npz` | `343adafe55690268d2c70682d0f9724bcc359f5bc689e83ae70155e321e8ec62` |
| `cal_field.npz` | `0607f95c319c5e16f508f668dd218924c93b2c85d7882a467aaf413a03d06d14` |
| `target_invariance_audit.json` | `38a4660913cca4976a60e87c7d141b76c2225be84b10254db7a403a4dfb1f228` |
| `calibration_ensemble/manifest.json` | `630471a30f823ff38d2cf08ae2f611b51af5bb65b230afbedb5092ecac8c60a5` |
| `eval_archive.npz` | `11e7e93569d47a9309cce02fb0a17a5a9c8869c10ab9f21741fad3bbb9c97bf2` |
| `eval_field.npz` | `21d867c5e883293bdeb820e997e8619296be96c36f8c127a7bda7a0c9c9837ba` |
| `eval_result.json` | `87304d9c59ab0b03971f37c12f02dddfe895fe440fa3b9791ec0f1daa9977eaa` |
| `eval_result.probs.npz` | `34e6bc3d8ff2ec056b911ecf46b2d39e220858e17ecd3d8cb40d5ba594a2e8e3` |
| `eval_per_document.json` | `2a0bedea6e8e047abab2870c404e1822af367b7d625338dd2ea7e84ff94bb12d` |
| `eval_document_sign_test.json` | `cc2551c480de0bf0f4f454deccf372f63fd7068b99b83525839de7303272b9b1` |
| `eval_depth_bands_complete.json` | `c317c3b040a72f35d0e1e0d25e9a6525f4fea06f0fc58bb2686596fe60871dd8` |

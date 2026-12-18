# Emender deliverable: token-space adapter feature requirements (Architecture B)

**Packet:** `ARCH-B-DESIGN-V1`  
**Scope:** design-only requirements for the token-space view and the small
learned adapter. No prototype/build/runtime gate is authorized by this
document.

## What the adapter is

The adapter is the same class of object validated in
`A10-T2-HOST-FIELD-V1`: a small answer-free gate that mixes a frozen host
distribution with exact token-suffix continuation statistics. It is not a
LoRA, not a host fine-tune, and not a new base model.

In Architecture B the archive statistics must come from the **tokenizer view
over the canonical xsa byte container + Tier-1 sidecar**, not from a separate
token suffix-array index.

The validated reference architecture is five `rich_independent` gates:

- 16 exact token-suffix depths `d=1..16`;
- 21 depth features and 6 host features;
- 12 hidden units, tanh, host-conditioned depth/host encoders;
- independent Dirichlet host smoothing, `alpha = softplus(log_alpha)+1e-6`;
- ensemble probability = arithmetic mean of five fold models;
- frozen host: OLMoMicro 275M BF16, full 100,352-token output vocabulary;
- about 979 parameters per gate; checkpoints ~14 KB each; ~70 KB ensemble.

A new tokenizer may require a newly trained adapter/gate and a new Tier-1
sidecar. It must not require a new byte container.

## Required token-space view contract for adapter features

For a token context `P = [t1..td]` (content token IDs `0..100277`) the view
must expose an exact query `next_token_stats(container, sidecar, P)` with:

- `status`: `OFF_CORPUS`, `FORCED`, or `FORK` over the **aggregate canonical
  corpus** (not per shard);
- `raw_support`: exact number of token-aligned occurrences followed by a
  valid next symbol, including document-end `SEP=100278`;
- `next_symbol_histogram`: exact raw count map over all next symbols,
  including `SEP`; `TERM=100279` must never appear;
- explicit `sep_count` and content-token counts; the consumer applies the
  declared `content_token_split_sep` estimator:
  - `content_support = sum(count for token in 0..100277)`;
  - `sep_count = raw_histogram[100278]`;
  - `raw_support == content_support + sep_count`;
  - if `content_support == 0`, depth is absent (`present=0`);
  - SEP is an explicit excluded boundary branch, never redistributed to EOS
    or another token.
- document/boundary metadata needed to enforce no-cross-document matching;
- refusal statuses for invalid token pattern, mismatched tokenizer sidecar,
  out-of-range, cross-document, or unsupported boundary policy.

**No shortlist fallback.** The exact contract must not return only top-K
archive candidates while calling it an exact histogram. If an exact histogram
is too large to materialize for one query, the xsa implementation must either
return an exact summary over the full interval (support, total, max count,
top-4 with deterministic tie order, entropy, singleton count, Simpson
concentration, boundary count, top-1 count) under the same exactness
guarantee, or refuse that operation into an explicitly authorized sampled
mode. A hidden shortlist or silent truncation is forbidden for parity/gate
claims.

## Answer-free feature definition (compatibility target)

For every present depth `d`, the 21 depth features are the accepted v2
definitions in `emender_byte/field_features_v2.py`:

1. `log_total` = `log1p(content_support)/10`
2. `log_support` = `log1p(distinct_content_symbols)/10`
3. `log_raw_total` = `log1p(raw_support)/10`
4. `log_boundary_count` = `log1p(sep_count)/10`
5. `entropy_norm8` = entropy bits of content histogram / 8
6. `max_prob` = max content count / content_support
7. `log_depth` = `log1p(d)/5`
8. `depth_norm` = `d/16`
9. `present` = 1 for present depth
10. `unique_support` = 1 if distinct support == 1
11. `host_prob_top1` = host probability of archive top-1 content token
12. `top1_log_q_over_p` = clipped `log(q_top1 / host_prob_top1)/10` with
    `q_top1 = (top1_count + p_host)/(content_support + 1)`
13. `top1_host_max_ratio` = `min(1, top1_host_prob / host_max_prob)`
14. `top1_is_host_top1`
15. `top1_in_host_top5`
16. `host_mass_top4` = host mass on archive top-4 content tokens
17. `top2_margin` = `(top1_count - top2_count)/content_support`
18. `singleton_fraction` = singleton_count / support
19. `simpson` = sum of squared content probabilities
20. `boundary_fraction` = `sep_count / raw_support`
21. `log_top1_count` = `log1p(top1_count)/10`

Tie order for top-k is `(-count, token_id)`. Absent depths have zero features
and zero counts/totals; host-dependent columns 10..15 are masked to zero
when `present=0`.

The six host features are exactly:

- normalized entropy `/ log(vocab_size)`;
- top-1 probability;
- top-1 minus top-2 probability;
- top-5 mass;
- top-10 mass;
- top-50 mass.

Host scoring uses the actual model output vocabulary (100,352 for the
reference host) and full log-softmax; archive token mass must never be
normalized over a BPE string/byte chain. Host context remains the real
available token context; it is never truncated to archive depth.

## Target isolation and sampling rules

- The target token is never an input to the token-space query, features, gate
  weights, depth selection, thresholds, or row selection.
- The target is read only after answer-free features for scoring; the
  target-swap feature-invariance audit remains mandatory.
- Exact mode is the default for parity and host-field gates.
- Any sampled estimator must be explicitly opt-in, with declared sampling
  frame, seed/algorithm, bias analysis, error/CI reporting, and refusal to
  silently approximate. Sampled results cannot be presented as exact parity
  or used in an exact host-field gate without a new pre-registration.
- For a new tokenizer, adapter/gate weights are trained on a fresh
  document-disjoint calibration split; no cross-tokenizer weight reuse and no
  tuning on an evaluation split.

## Minimal required xsa operations (design target)

1. sidecar-validated token context → exact corpus byte pattern/span;
2. token-boundary-filtered exact occurrence count/interval (start and end
   boundaries checked);
3. exact next-token histogram/summary at depths 1..16, including SEP;
4. document boundary / no-cross-document checks and `CROSS_DOC` refusal;
5. optional doc-set restriction if needed, with explicit accounting;
6. deterministic output ordering and refusal statuses, compatible with the
   canonical vectors in `canonical_oracle_vectors_v1.json`.

The adapter itself should remain tiny and operate in token space after these
features are produced.

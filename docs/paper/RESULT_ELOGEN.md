# Elo league: blind pairwise judging of banked generations (2026-12-06)

*Lane `elogen`: 10 configurations × banked pairs, blind both-order judging
(DeepSeek + GLM, 556/556 parsed, inter-judge agreement 80.9%, both judges
agree on the sign of all 10 configs; Bradley-Terry with CIs; frozen anchored).
Receipt: `/mnt/nvme2n1/erikg/emend/elogen/RECEIPT.md`.*

## The league table's verdict

- **The ONLY configuration above frozen with CI excluding zero:
  `freshgen-copyS3`** — the post-cutoff, seam-corrected S3 commit-copy regime:
  **Elo +190.8; BT +1.099 [+0.47, +1.87]**.
- **genpath hybrid arms LOSE pairwise** (2.7B-host-specific; the absolute
  96.2/95.6% story does not survive the harder instrument for hybrids).
- **The instrument is sane**: the session/capture arm is punished 0/16
  (pre-registered), oogen-mask directionally loses (pre-registered), and
  pairwise judging does discriminate the post-cutoff win (pre-registered
  uncertainty, answered yes).

## What this means for the "better language" claim

Under the hardest instrument we have, **the archive's language benefit is the
pointer's benefit**: committed, verbatim-true, domain-matched copy — the S3
regime on text the archive holds. Mixture and mask regimes (probabilistic
blending) do not beat the frozen host pairwise. This is the same design law
measured a third way: **trust the archive where it points; silence
everywhere else** — now with judged language agreeing with scored accuracy
and with generation safety.

## Honest limits

n=15 pairs/config (session arm: 4); most non-winner CIs touch zero (absence of
evidence, not evidence of absence); the genpath hybrid loss is measured on one
host and warrants a confirmatory pass at 1.4B/Qwen-8B before the paper states
it; Elo order-sensitivity (K=32) measured and disclosed in the receipt.

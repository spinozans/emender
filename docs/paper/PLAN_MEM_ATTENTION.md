# Mem-attention: the plan (2026-12-06)

*The architecture the 12-05/06 measurements converged on. Attention over the
archive, weighted by alignment structure — not popularity, not semantics.*

## The formalism

At each position t, the archive contributes to next-token prediction an
attention distribution:

- **Query** — the current context (the consult ladder's matched span).
- **Keys** — the archive's witnessed contexts: the MEMs (maximal exact matches)
  between recent text and archive documents.
- **Values** — the continuation bytes at each MEM placement.
- **Weights** — the **placement posterior**: P(document | context), computed
  from *where the MEMs land*, discounted by each MEM's multiplicity.

Prior weighting schemes are all special cases with the wrong weights: kNN-LM
(uniform over k values), infini-gram (frequency), RETRO/TRIME (learned
semantic). Ours weights by **mappability** — where the text verifiably aligns.

## The precise computation

1. **MEM stream.** Maintain (streaming) the set of active MEMs between the
   working text and the archive: each MEM carries its span, its multiplicity m
   (how many archive locations), and its placements (doc, region). The
   existing consult ladder is the seeding mechanism; `xsa matches` already
   returns exactly this (maximal matches, occurrence counts, located
   positions).
2. **Document posterior.** Evidence e(doc) = Σ over active MEMs landing in doc
   of (1/multiplicity) — a 9,060-way cliché contributes ~1/9060 to each of its
   documents (and nothing concentrates); a unique 6-byte identifier
   contributes 1.0 to exactly one document. Normalize → P(doc). Standing =
   concentration of P (entropy, or top-doc mass).
3. **Byte vote.** For the top-scoring documents/regions, take the continuation
   of the aligned region; value(byte) = posterior-weighted vote over those
   continuations.
4. **Speech rule.** (a) Posterior concentrated AND region continuation is
   width-1 (pointer) → **hard commit** (S3 copy — the aligned block is the
   unit, no per-byte re-verification). (b) Posterior flat (entropy above
   threshold) → **silence**, provably no mixture. (c) The middle regime —
   posterior concentrated, width > 1 — bounded λ ∝ posterior × width-inverse.
   This middle cell is the only open design question; pre-register it either
   way.

Every measured failure is a weight failure: the saturating gate was attention
weighted by popularity (9,060 placements voting equally); the mask-on-material
degeneration was unrestricted within-document guidance; Kotava's forking was
cross-document interference — all silenced or corrected by the posterior.

## Validation phases

**Phase A — no GPU, banked artifacts.** Compute the placement posterior for
every document in every banked arm (LAMBADA, Pile in-corpus, fresh2, Kotava
held-out, session cases) and correlate with the banked per-document help/hurt
(bpb deltas). **Prediction:** clean separation — LAMBADA docs flat (scattered
placements); in-corpus docs concentrated; Kotava held-out flat; session
maximally concentrated (one document). If separation is not clean, the
architecture is falsified before any GPU is spent.

**Phase B — GPU, shares E1/E4 walks.** Mem-attention arm on: (i) LAMBADA
275M/2.7B — prediction: silence or small positive (flat posterior → silent by
construction, ≈ the floor's +0.7 pp); (ii) in-corpus Pile text — prediction:
**keeps the full lift where the depth floor loses ~⅓**, because shallow-unique
MEMs (identifiers, boilerplate) recover value through the posterior; (iii)
Kotava generation — silent by construction.

**Phase C — the middle regime.** Bounded-λ arm where posterior concentrated,
width > 1. The one honest unknown.

**Head-to-head:** mem-attention vs depth-floor vs width-trust on the same
walks — three weighting schemes for one attention, the E1/E4 lane extended.

## Implementation notes

- State machine extends the shipped `emend_gen`: chain state + placement
  bookkeeping; O(active placements) memory; consults only matter while a chain
  is alive (budget win: no chain → no queries).
- No embeddings, no second model, no learned retriever anywhere in the loop —
  weights come from the index's own alignment signals (prior-art boundary vs
  RETRO/TRIME, per the trust-filtering survey).
- Static mappability maps (per-document, per-region) can be precomputed at
  archive-build time as the posterior's base rate — the genomics precedent.

## Success criteria

1. Phase A separates helped from hurt documents cleanly (else falsified).
2. Phase B(i) matches the floor on benchmarks; B(ii) recovers the value the
   floor loses; B(iii) silent.
3. If both hold: mem-attention supersedes the floor and the gate as the
   shipping policy, and the paper gets its architecture section — attention
   over external memory, weighted by alignment.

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

## The precise formulation (v1, 2026-12-06)

**Objects.** Working text x_1..x_t; archive documents D. A MEM m = (span
[j-L_m+1..j] in the working text, placements P_m = set of (doc, region),
multiplicity M_m = |P_m|); maximal = cannot be extended in either direction
while keeping M_m >= 1.

**Streaming state** (all O(1)-ish per byte):
- Active set S_t: MEMs currently extending (typically 1-5).
- Evidence accumulator E_t: doc -> mass, top-N cap (N=32 default), reset at
  document boundaries, slow decay optional (ctxnovel: no decay needed <=8KB).

**Update, per incoming byte x_t:**
1. *Extend:* each m in S_{t-1} whose placements' next byte equals x_t extends
   (L_m += 1; placements narrow; M_m may shrink toward 1).
2. *Kill + deposit:* each failed MEM deposits evidence to every document it
   landed in:  E_t[d] += w_m, with w_m = L_m / M_m (default; the flat variant
   w_m = 1/M_m is pre-registered as the A/B choice, selected in Phase A by
   separation quality).
3. *Seed:* the consult ladder supplies rung depth d_t and winner set W_t; a
   new MEM is seeded iff d_t >= d_min (default 4).

**Posterior.** pi_t(d) = E_t[d] / sum_d' E_t[d']; concentration
C_t = max_d pi_t(d); entropy H_t = -sum pi_t log pi.

**Byte vote.** For docs passing the concentration test:
v_t(b) = sum_{d : pi_t(d) >= pi_min} pi_t(d) * q_d(b), where q_d = the
normalized continuation distribution of d's aligned region (its winner set
at the active chain's rung).

**Speech rule (parameter-free policy):**
- COMMIT if C_t >= C_min AND region width w_t = 1: S3 block copy for the
  aligned span (inherited rule: LCP>=16, depth>=1024); no per-byte
  re-decision inside the block.
- SILENT if H_t >= H_max: no mixture; seeding continues.
- MIX otherwise: lambda_t = lambda_max * C_t / w_t (capped at lambda_max,
  default 0.5);  p'(b) = (1-lambda_t) p_host(b) + lambda_t v_t(b).

**Parameters (all structural; defaults fixed in Phase A):** d_min=4, N=32,
w_m = L_m/M_m, C_min, H_max, lambda_max=0.5, S3 inherited.

**Trained adapter (Phase C only if Phase A says thresholds lose value):**
a single logistic head on per-position structural features
f_t = [log C_t, H_t, log(mean active L), log(mean M), w_t,
log winner-mass-share, host surprise, d_t]  ->  lambda_t = sigmoid(g(f_t)),
capped at lambda_max; commit rule unchanged (structural, never learned);
lambda=0 must reproduce frozen bit-exactly (hard constraint). 8-9 weights.
Training data: banked per-position (features, bit-delta) pairs from the cal
arms. If this head ever needs an embedding input, the design has drifted --
every feature stays alignment-derived.

## Phase A RESULT (2026-12-07): GO — separation 88–92 pp, and a corrected rule

Measured on 40 docs x 3 windows x matched lengths {8,16,32} per population
(1,059 windows counted against the 100 GB container), three populations with
banked opposite outcomes:

| population | med M(8) | med M(16) | med M(32) | presence rule | cliche signature |
|---|---:|---:|---:|---:|---:|
| PILE in-corpus (HELPS, +24.9%) | 24,688 | 15 | **1** | **0.93** | 0.00 |
| LAMBADA (HURTS, −45.6 pp) | 66,504 | 30 | **0** | 0.05 | **0.86** |
| KOTAVA (HURTS, +226% bpb) | 0 | 0 | 0 | 0.01 | 0.10 |

- presence rule = 1 <= M(32) <= 10; cliche signature = M(8)>1000 AND M(32)==0.
- separation: pile 0.93 vs lambada 0.05 (**88 pp**), vs kotava 0.01 (**92 pp**).

**Two distinct hurt mechanisms, now measured:** LAMBADA is the *cliche trap*
(66,504 matches at 8 bytes, zero at 32 — appears known, is not); KOTAVA is
*absence* (zero at every length). Both are silent under the correct policy.

**The pre-registered rule was WRONG and the failure is the finding:** trusting
where M <= 10 gives pile 0.93, lambada 0.99, kotava 1.00 — useless, because
**absence satisfies any rarity threshold.** The corrected rule requires
PRESENCE (M >= 1) *and* rarity. Design law gains a prerequisite: a witness
must exist before its uniqueness means anything; the policy must distinguish
"unheard-of" and "cliche-laden" from "genuine pointer," which means testing
presence before rarity.

Phase B (GPU): run the arm with the presence-then-rarity rule; use merged
`xsa places` at the presence length for concentration on the same populations;
and re-test on a held-out in-corpus case (Phase A's helped corpus was sampled
from the archived text by construction).

## Update 2026-12-08 — the anchored histogram, and what it is actually for

sxgc reports (source-level) that the K-sample needs **no locates for wide
intervals**: m11 is run-keyed, so anchors enumerate from the run directory,
anchor-row positions are single u64 loads, and m15 binary search yields the
doc — tens of microseconds per response **at 1/1024, on the container we
already hold**. Only intervals narrower than the anchor density fall back to
true locates, which is what 1/64 accelerates (measured on a same-text A/B:
**103 ms -> 3 ms per locate, 34x, counts identical 12/12, container +5.5%**;
that build took 3h20m under contention, and sxgc's own low-contention figure
for 10 GB is 44.5 min with a 100 GB/1-64 emit at 8h59m).

### The realization that makes attribution load-bearing

Phase A separated helped from hurt with COUNTS. But counts conflate two
different zeros — both show huge M(8) and M(32) = 0:

| case | M(short) | placement | banked outcome |
|---|---|---|---|
| harmful cliche | huge | scattered over thousands of docs | −45.6 pp (LAMBADA) |
| helpful domain prior | large | concentrated in a few docs | +17.4% recall |

**Counts cannot distinguish them. Only the placement posterior can.** So the
document histogram is not a serving nicety: it is the only signal that
separates the mechanism measured to HELP (+17% domain prior) from the one
measured to DESTROY. That measurement is the top open cell of the
architecture, and the anchored path makes it cheap enough to run at scale.

### Revised next steps

1. Wait for sxgc's serve branch (both paths, mode recorded per response), then
   run the anchored histogram on the three Phase A populations PLUS the
   domain-prior population, which is the cell that decides whether the
   posterior separates "cliche" from "domain prior".
2. 100 GB 1/64 rebuild: an overnight job (~9h emit at a roomy dial), not
   blocking; do it if narrow-interval attribution becomes routine.
3. Deployment-scale corpora build at 1/64 trivially (minutes), so the product
   path never depends on the 100 GB research container.

## FALSIFICATION 2026-12-08 — the posterior is not an independent channel

Measured with sxgc's new `serve --docs-sample` on our 1/1024 container,
8-byte contexts (wide intervals), K=64, 20 contexts per population:

| population | banked outcome | occupied docs / 64 | gini | entropy |
|---|---|---:|---:|---:|
| insider (archived) | HELPS +24.9% | **64** | 0.000 | 6.00 |
| domain-prior (Pile outside the 100 GB prefix) | HELPS +17% cell | **64** | 0.000 | 6.00 |
| cliche (LAMBADA) | HURTS −45.6 pp | **64** | 0.000 | 6.00 |

**Placement is uniformly spread across the archive for all three populations
at short lengths** — every one of 64 samples lands in a distinct document, in
the in-corpus case as much as the cliche case. Therefore the earlier claim in
this document ("only the placement posterior separates helpful domain prior
from harmful cliche") is **FALSE as stated**.

What separates them is **presence of a deep match** (Phase A: 88-92 pp,
presence-then-rarity). The posterior is informative only in the NARROW regime
(small match set, one-to-few documents) — which is exactly the pointer regime
the depth rule already identifies. So the document posterior is a *redundant
view* of the narrow/wide distinction, not a new channel.

Architecture after the correction: the channels are (a) **presence/depth**
(silence vs pointer), (b) **width** (1 = commit), (c) **multiplicity**
(freshness). The "domain prior" benefit, if real in generation, lives in the
continuation *distribution* of domain-matched documents — it must be tested by
sampling continuations, not documents.

Cost datum: on 1/1024 anchored mode needs >= ~1M rows of interval (0.04 s/req
wide vs 1.2-10 s/req narrow); a 1/64 rebuild (overnight) moves the narrow case
into the fast path and does not change the conclusion above.

# The Post-Cutoff Replication: archive lift on text the models provably never saw

**The question.** Every published lift was measured on Pile text with the label
"in-container Pile; host exposure likely and unverified." A model cannot have
seen text published after its release date, so corpus v2 — 2,355 documents of
post-cutoff prose (arXiv fulltext, Crossref, RSS news; earliest publication
timestamp strictly after every host's release; collection and provenance
receipts in `freshcorpus/`) — re-measures the mechanism in the one regime where
contamination is impossible by construction.

**Setup.** Three containers, all built with the same builder, same command,
single-file route (in-stream 0x1E framing preserved):
`fresh2-full.sxi2` (152 MB, the whole corpus — the in-archive / product
regime), `fresh2-cal.sxi2` (cal half only, 1,155/1,200 doc-disjoint split —
the out-of-index arm, zero host exposure *and* zero index exposure), and
`pile-matched.sxi2` (a Pile prefix cut at a 0x1E boundary, 0.14 % larger — the
known-contaminated control at matched archive size). Gates fit on cal only;
test opened once per host per arm; paired document bootstrap (n=1000, seed 11).

## 1. The lift survives — and roughly doubles (in-archive, arm B)

| host | published in-Pile lift (100 GB) | **post-cutoff lift (152 MB)** |
|---|---|---|
| Olmicro 275M | 18.28 % | **35.73 %** |
| Olmicro 450M | 17.49 % | **35.71 %** |
| Olmicro 810M | 16.68 % | **34.97 %** |
| Olmicro 1.4B | 16.03 % | **34.82 %** |
| Olmicro 2.7B | 15.48 % | **34.82 %** |
| GDN-2 1.3B | 24.2 % | **52.31 %** [−0.734, −0.697] |
| OLMo-2 1B | 30.7 % | **36.24 %** (corrected; see §6) |

The capability curve transfers and flattens: the fresh-ladder slope is
**−1.783 pp/decade [−1.961, −1.617]** (gate4: −1.903) versus −2.840 in-Pile —
lift still falls with size, more slowly, exactly as predicted for text every
size is comparatively ignorant of. The in-Pile host ordering (OLMo-2 > GDN-2)
**does not transfer**: on fresh text the order flips to GDN-2 > OLMo-2, the
capability-curve prediction, leaving the in-Pile inversion open with an
obvious suspect (differential Pile memorization).

## 2. Out-of-index, both contamination directions eliminated (arm C)

Retention of the in-archive lift on document-disjoint text:
**43.7–44.8 %** across the Olmicro ladder (stable), **68.4 %** for GDN-2,
**62.3 %** for OLMo-2. The paper's transfer claim no longer rests on an
index that shares a corpus family with pretraining: neither the hosts nor the
index contains the test documents.

## 3. The size-matched contaminated control (arm D) — and how to read it

A 152 MB Pile archive lifts fresh test text by **0.60–0.84 %** — almost
nothing — versus **35 %** for the same-size fresh archive. Fresh beats
contaminated by 0.275–0.345 bpb at every size (CIs exclude zero), and by
0.451/0.411 bpb for GDN-2/OLMo-2.

Honest decomposition, because arms B and D differ in two ways (corpus match
and self-match): **C − D** is the clean comparison — both are out-of-index for
the test documents at matched size — and it says a domain-matched archive
transfers ~15 pp of lift to unseen documents while a foreign corpus of the
same size transfers ~1 pp. **B − C** (~20 pp) is what self-match adds: the
codec-with-archive regime, which is the deployment product.

**Conclusion for deployment:** the archive's value is corpus-first. A
generic, pretraining-contaminated archive buys nearly nothing on text the
hosts never saw; an archive over the *deployment* corpus — which the hosts
cannot have seen and which is small enough to build in minutes — buys
35–52 %. Published in-Pile numbers are therefore *lower bounds* on
deployment lift.

**Scope caveats, stated plainly.** (1) The D arm is a *size-matched prefix*
of pile.txt, not a domain-matched sample of the Pile — the Pile contains an
ArXiv component, but a 152 MB prefix is whatever the concatenation order put
first. What D isolates is foreign-corpus transfer at matched size; it is not
a pure contamination measurement. (2) Domain match and size interact:
crossindex showed a 100 GB foreign Pile index lifts Common Pile text by
+0.254 bpb — brute size wins at scale — so "foreign corpus does not help" is
an observation about deployment-sized archives, not a law. (3) The claim that
host exposure suppressed the published in-Pile lifts is the mechanism that
predicts all the observations (fresh lift ≫ in-Pile lift at 1/600 the
archive size; C ≫ D at matched size; frozen bpb higher on fresh text), but
the arms also differ in domain and difficulty, so it is the best-supported
inference, not an isolated measurement. (4) The v2 corpus is ~90 % arXiv
bytes — a narrow, self-similar domain; the C−D comparison is immune to this
objection (same test text both arms), but the absolute 35–52 % figures should
be read as one domain, not general language.

## 4. The gate transfers across corpora; the growth curve is self-match (gatesize)

**Gate universality (Q1).** Cross-application cost, as % of native lift lost:

| direction | gate64 | gate4 |
|---|---|---|
| Pile-fitted → fresh v2 (the ship direction) | **2.30–3.12 %** | 2.46–3.48 % |
| fresh-fitted → Pile | 2.88–5.01 % | 6.06–8.87 % |

gate4's weights are **sign-identical and rank-correlated ρ = +1.000** across
corpora; gate64's fine weights are only ~50 % sign-compatible (ρ ≈ +0.3–0.43)
yet still transfer within 3–5 % — λ is carried by a few structural features
(winner mass, width, depth), and the corpus-level consult-quality offset lives
in the intercept. The asymmetry (fresh→Pile costs ~1.6× more) says a gate
fitted on thin 152 MB consults under-trusts thick ones — and the deployment-
relevant direction is the cheap one. **A gate fitted once ships to new corpora
without refitting.**

**The fresh archive-growth curve (Q2).** Same 1200 test docs scored against
prefix indices at 25/50/75/100 % of the corpus: lift rises 0.207 → 0.259 →
0.307 → 0.353 bpb (275M), **convex — a positive quadratic coefficient, not
saturating, with every 75→100 % increment positive (CI excluding zero)**.
The published 35 % at 152 MB is the endpoint of this curve, reproduced <1e-9.

The decomposition is the finding: **arm C (out-of-index coverage) is nearly
flat — 18 MB already delivers 93 % of the 72 MB coverage lift** — while the
B−C gap (self-match) grows at +0.17–0.22 bpb/decade. Coverage value saturates
almost immediately; the marginal byte increasingly buys self-match, and
retention C/B falls 70 % → 44 % as the archive grows. Deployment reading: a
small archive captures the domain almost at once, and the growth curve is
the corpus accumulating *itself*.

## 5. Where the value lives: concentration, rungs, and what makes memory pay (tailshape)
Analysis over 84 cached cells (7 hosts × 3 arms × 2 roles × 2 gate rungs), no new
forwards.

**Concentrated at the event, uniform across documents.** **5–8 %** of prediction
events carry 50 % of all bits saved (f80 = 10–16 %, Gini 0.79–0.86); the median
event saves **exactly zero**; **21–26 %** of events *lose* bits, a clawback of
3–5 % of the positive mass. But the top 10 % of documents carry only 19–21 % of
savings — proportional — and the within-document f50 equals the pooled f50.
**The same tail sits inside every document**, so per-document means are stable
(mean/median 0.94–0.97, bootstrap SD ratio ~1) and the aggregate means we
quote are sound. The skew is a property of language, not of corpus luck.

**Two rungs, two jobs.** d32 is 29–31 % of events and **58–66 % of savings**
(hit 0.81–0.87 × 3.6–5.5 bits per hit); d1024 is 0.75–0.81 % of events and only
**1.4–2.0 % of savings** despite the best per-hit value. So *d32 is the
bulk-value rung for scoring; d1024 is the verbatim-commitment rung for copying*
— the generation switch requires d1024 not because the bits are there but
because exactness is. The two should not be conflated.

**What makes memory pay is the gate, not the repetition.** Undamped, an ≥ 8-byte
exact repeat is a *losing bet* — wrong costs 3.1–3.8 bits, right gains 1.3–3.0
(ratio 0.33–0.95) — below break-even at observed hit rates. The gate inverts it
to a 3.3–8.8× advantage by discriminating: λ = 0.94–0.95 where the archive is
right versus 0.34–0.45 where it is wrong. **Repetition is only worth
remembering if you can tell which repetitions to trust, and four scalars of
archive structure can.**

**Miss cost is not timidity.** Zero of 6,930–9,738 d1024 events were declined;
≤ 0.09 % of realised lift was forgone at d32. The real uncounted loss is
*silent coverage* — 37 k d32 events where the archive had nothing — reported as
exposure, not as a defect.

## 6. Cross-family test, and a correction to our own OLMo-2 figure (olmoladder)

**Correction first, because it changes a published row.** The OLMo-2 1B column above
was measured at 988,244 cal tokens on a byte stream that yields **878,717** under
the released `OLMo-2-0425-1B` tokenizer: the earlier framing was internally
inconsistent. Corrected, the same model gives frozen **0.916** and lift
**36.24 %** (out-of-index retention **45 %**, not 62 %) — not the 1.172 / 47.28 %
previously reported. The other §1 rows are unaffected.

**A second family, and the stronger form of the law.** OLMo-2 (1B/7B/13B) plus
Olmo-3-7B, identical four-arm protocol and split:

- In **parameter** space the slopes differ: OLMo-2 falls at **−1.31 pp/decade
  [−1.45, −1.18]** against Olmicro's −1.78, family×params interaction
  **+0.47 [+0.39, +0.56]** excluding zero. So the parameter-slope is *not*
  family-invariant.
- In **frozen-bpb** space the two families **collapse onto a shared intercept**
  (offset +0.25 [−0.13, +0.65] includes zero; RMSE 0.0010 vs 0.0014), with a
  small residual frozen×family interaction (+0.50 [0.02, 0.96]) that excludes
  zero and is carried honestly.
- Pooled over three families, relative lift plots against **frozen bpb** as one
  line, and the matched-size pair confirms the mechanism: **Olmo-3-7B lifts
  0.84 pp less than OLMo-2-7B [−0.92, −0.77]** at the same parameter count, and
  OLMo-2-13B (13.7B) and Olmo-3-7B (7.3B) land at the same frozen bpb with the
  same lift.

**Therefore the law should be stated against capability, not size:** the archive
supplies what the host does *not* know. Parameter count is a proxy for that, and
a lossy one — which is why it is checkpoint choice, not model choice, that may
be the bigger confound in this literature (being measured separately).

## 7. What the archive supplies, decomposed: specifics vs domain (recall)

A scoring-only probe on **rare exact strings** (identifiers, HGVS-style tokens,
DOIs, EDGAR company names), scoring **only the target bytes**, selection rule
frozen before any host number was read (Olmicro-1.4B, paired bootstrap n=2000):

| stratum | host | + archive | relative gain (95 % CI) |
|---|---|---|---|
| exact string **witnessed** in the archive (n=76) | 1.748 | 0.941 | **+46.2 %** [+34.8, +57.2] |
| domain-matched, string **absent** (n=43) | 2.597 | 2.146 | **+17.4 %** [+29.9, +61.6] |
| **foreign** archive, same size (n=119) | 2.105 | 2.103 | **+0.1 %** [−0.2, +1.0] |
| pile-head100, deep witness (n=29) | 1.401 | 0.842 | +39.9 % [+26.7, +90.3] |
| pile-head100, no deep witness (n=11) | 1.744 | 1.733 | +0.6 % [+0.1, +2.4] |

**Two kinds of supply, cleanly separated by the foreign control:** *specific*
(+46 %, the exact string is there), *domain prior* (+17 %, right corpus, string
absent), *nothing* (+0.1 %, matched-size foreign archive). The middle row is the
informative one: it is **not** generic smoothing, because a mismatched archive of
the same size produces +0.1 %. Specifics are worth ~**2.8×** domain priors.

**And the operative variable is the archive's contents, not the host's ignorance:**
the gain is flat across the host-inferability median split (30.7 % non-inferable vs
33.0 % inferable) — a pre-registered prediction that failed. What *does* stratify
is witness availability, in both halves.

**The gate is what makes content usable:** archive-alone (λ = 1) is worse than the
mixture everywhere (+0.186 bpb), consistent with `tailshape`'s finding that raw
8-byte repeats are a losing bet until the gate discriminates.

## 8. Methods note: two traps that silently corrupt host measurements (moehost)

Recorded because both produce *plausible* numbers rather than errors, and because
one of them reverses an interim claim of our own.

**Trap 1 — zeroed logits pass every consistency check.** On a hybrid-MoE host
(Qwen3.5-35B-A3B: 34.66 B text params, 3.45 B active, 40 layers, 256 experts
top-8, on top of 30 GatedDeltaNet + 10 full-attention layers) accelerate's
hook-based two-card dispatch returned logits that were **exactly zero** at every
position. Because the decoder's linears are bias-free, a zero state is
*absorbing*: layer 20 — the first on the second card — outputs 0.0 and everything
downstream stays 0. Every agreement check then passes trivially, since
0 − 0 = 0. Root cause: `torch.cuda.current_device` was not set for the second
shard (same 22 layers on GPU 1 give absmax **15.0625**, identical to GPU 0, once
`set_device(1)` is called). **The only check that caught it was the probability
normalisation invariant** — `Σexp(logp) = 1.0000000000000016` is the tell,
because a zero-logit row is uniform over the vocabulary. A 20-layer single-card
truncation of the same checkpoint was healthy, which exonerated the weights,
kernels and library forward.

**Trap 2 — padding, corrected.** An interim measurement on a router-id tensor
suggested expert routing shifts under left padding (5,189 positions). Measured
properly at the logits — right-padding, left-padding at B=1 and at B=2 — padding
is **exactly bit-neutral: 0.0 difference over 325 × 248,320 logits.** The
router-id number was an intermediate artefact and is superseded; we record it
because we published it verbally before checking the output, which is exactly the
failure mode these gates exist to prevent.

**Consequence for the programme:** no 35B science numbers exist, *by design* —
the gates never went green, and the lane exited at a time box rather than
producing numbers from an unverified path. The marginal value of that host fell
anyway once `olmicheck` and `olmoladder` settled the parameterisation question
from two independent directions.

## Integrity

Frozen state_dict shas byte-identical to the published lanes and unchanged
before/after every stage; scoring-path fp32 equivalence Δ = 0.0 at all five
Olmicro sizes (<2e-4 gate); pad-invariance exactly 0.0 for GDN-2/OLMO-2
after two scoring-path bugs were caught by the lanes' own assertions (a
padding artifact and a gather-dimension bug — both fixed with receipts
before any test number was produced); no gate worse than frozen
(fail-closed, 15/15); ledger-true position counts (3,985,746 cal /
4,184,343 test) independently reproduced and asserted; test tables re-derive
from stored artifacts to <1e-9.

**Population labels.** Arms B/C: "post-cutoff corpus (arXiv/Crossref/RSS,
published after all host release dates; provenance receipts in freshcorpus/);
host exposure impossible by construction." Arm C additionally: "index
exposure also impossible (doc-disjoint)." Arm D: "in-container Pile prefix at
matched size; host exposure likely and unverified."

Receipts: `/mnt/nvme2n1/erikg/emend/{postcut-ladder,postcut-hosts,freshcorpus}/`.

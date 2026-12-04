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
| OLMo-2 1B | 30.7 % | **47.28 %** [−0.566, −0.542] |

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

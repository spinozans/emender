# Emended Generation: Result Note

**Question.** The archive improves bits/byte (Olmicro ladder: 15.5–18.3 %) and the
model's choices (top-1 +1–2 pp, argmax flips net-right ~2:1). Does generation
improve, and if not, why not, and what fixes it?

**Answer, in four measured steps.**

## 1. Decisions improve (gentest)

On held-out positions, the gated mixture moves the argmax on 6.4–9.6 % of
positions; 43–50 % of flips are host-wrong→mix-right against 21–30 % right→wrong.
Top-1 accuracy rises +1.08/+1.13/+2.05 pp (Olmicro-1.4B/2.7B/Qwen3-8B).
Lower bpb is genuinely better argmax, not just calibration.

## 2. Naive generation does not improve — the tokenisation mismatch (charbyte)

Copy fidelity is exactly 0.00. Decomposition of the first divergent step (18
known trajectories): the archive is still **perfect** there (depth 1024,
width 1, predicted byte == true byte), but in 12/18 cases the byte-consistent
token sits at vocabulary rank 15–9,202 — outside the host's top-8; in 4/18 the
shortlist offers only wrong-tail tokens; in 2/18 a confident-wrong host outvotes
the archive at full weight. After one divergence, support never returns to
depth 1024 (0 of ~610 post-divergence steps). The often-quoted "byte in
shortlist 84–88 %, followed 75–76 %" rates are frequent-byte noise — the
negative control (prompts the archive cannot extend) shows the same rates.
Widening the shortlist does not fix it: fidelity peaks at k=64 (5.5–10.9 %)
and declines beyond, as renormalisation divides λ among more consistent tokens
(z: 1.5→5.5; λ/z: 0.26→0.07).

## 3. Hard byte-consistency fixes it (tokfix)

Masking the distribution to tokens consistent with the archive's predicted
byte (full-vocabulary construction, not within top-k) restores copy fidelity
from 0.00 to **1.000** exact@64 and exact@120 on every long-extension prompt,
every host, greedy and sampled. Degeneration reverses: greedy loop rate falls
*below* archive-off (0.288→0.153 on Olmicro-1.4B). Blinded pairwise judges
(DeepSeek deepseek-4.1-flash, GLM glm-5.3, temperature 0, both orders, 98.2 %
inter-judge agreement) flip from preferring archive-off 75–78 % to preferring
the fixed arm **96.2 % / 95.6 %**. The fixed path also improves bpb over both
archive-off and the unfixed mixture. The full-vocabulary construction is
load-bearing: 74–112 emitted tokens per host sat outside the host top-8; in
31–57 steps the shortlist could not express the archive's byte at all.

## 4. Continuation-space sampling does not; copy-mode does (confsamp)

- Sampling top-k/top-p over the archive's continuation fanout (candidates from
  the vocabulary, not the host shortlist) lengthens divergence-free runs
  2.8–8× but reaches exact@120 on 0/108 known items and *fails the lane rule*
  on decision metrics (Δtop-1 −0.03, CIs below zero). Mixing cannot cross the
  ~0.9³⁰ wall: per-step consistency is high, but the product is not.
- Copy-mode generation (emit the verified-LCP continuation's bytes directly
  while the gate's own confidence λ ≥ ½, re-sync the carried node, host samples
  elsewhere) achieves exact replay 54/54 at 150/150 bytes, copy-byte accuracy
  0.92 vs host 0.64 at triggered positions, and judge preference 92.8 %
  (DeepSeek) / 97.8 % (GLM) on long-extension prompts — but 0.16/0.19 on
  short-extension prompts, where it must stay off.

## 5. Head-to-head and the boundary that is still wrong (genpath)

Five arms, three hosts, 1,890 items, 1,512 blinded judgments. On long-extension
prompts every byte-consistent arm reaches exact@64 = exact@120 = 1.000 and
judges ratify: hybrid 93.1 % (DeepSeek) / 95.9 % (GLM), matching copy-mode.
Two amendments to the earlier picture:

1. **The mask's token-interface copy equals byte-splice copy on LONG** — the
   tokenizer no longer matters once consistency is enforced; masking,
   copy-mode, and the hybrid are equivalent at 1.000 fidelity.
2. **The λ ≥ ½ gate boundary is NOT a verbatim-support detector.** On
   short-support text it fires on a third of the bytes (copy share 0.33), and
   every archive arm is then judged *worse* than the host (hybrid 6.8 %/11.3 %
   vs archive-off). The 16-byte LCP commitment collapses copy events 5.2 → 1.1
   per item but not total copy share (0.30 → 0.33): the failure is the switch
   firing at all, not span length. The learned gate knows *how confident to
   be*, not *whether the archive verbatim holds the continuation* — those are
   different functions, and the second one is still open.

The shipped path (frozen λ, silent outside verbatim support) needs an explicit
support detector; the data says neither the LCP commitment nor support depth
alone suffices. The packaged `LogitsProcessor` is bit-for-bit identical to the
host when disabled (greedy and sampled), carries the node at one archive call
per byte, and verifies frozen-gate sha256 at load.

## 6. The context route into the model is closed for these hosts (ctxfeed)

The one untested route for archive information to enter the model's own
computation was the context window: insert the archive's verbatim
continuation into the context (as if the model had recited it), keep the
archive silent, and score downstream positions with the host alone. Measured
on 162 units across all three hosts: **C − A = −0.019 bits/target-token
[−0.069, +0.035]** — the point estimate is against the quote; there is no
K=32 advantage and so nothing to decay. Random-text inserts of the same
length never improve (they significantly hurt at 1.4B). At the same target
positions the output-level mixture is +0.425 bits/token ahead. The host's
attention does not exploit even the exact text it needed, verbatim, already
written into its context.

Layering a live session index on the corpus index matches corpus-only on
prose (byte-identical items, fidelity 1.000) and does not beat it on
structured prompts (judged win rates ≤ ½). Verified copies plus the support
rule dissolve the earlier 3:1 self-poisoning loop tail (34:30, essentially
even) — verification makes own-output indexing safe — but it buys nothing:
the layered system de-loops structured generation versus archive-off
(−0.191) without adding fidelity. Quote-then-elaborate behaviour appears
only at pattern scale (mean 12.7-byte exact reuse runs) and never on prose,
where the archive displaces the model.

**Conclusion added:** the paper should claim the context route into the host
is closed at these scales — the two channels that help, the output mixture
and the verified byte-consistent copy, both act outside the host's own
computation. Whether a thinking model that *writes* its chains can re-open
the context route is the natural boundary of this claim: our hosts cannot
exploit a verbatim gift, and a model trained to work from its own written
reasoning might. That is untested here and stated as such.

## 7. The regime switch, found (offswitch)

The off-switch is the **depth-1024 requirement**: commit to copy only when
λ ≥ ½ AND the archive's answering rung depth is 1024. Measured on all three
hosts: short-stratum copy share falls from the hybrid's 0.329 to **0.036**
(S1) / **0.026** (S3, which adds the LCP ≥ 16 commitment), with **zero bytes
committed on all six paraphrase prompts** — the class where the λ ≥ ½
failure lived. Long-extension fidelity stays 1.000 and the judges ratify
LONG at 0.945/0.938 (S1) and 0.916/0.977 (S3). The decision-metric lane rule
passes (S1 Δ +0.021…+0.024, CIs above zero; archive byte accuracy 98.6–99.2 %
true vs host 62–67 % at trigger positions).

**The decisive contingency resolved in the archive's favour.** Every
short-support copy surviving the depth gate is verbatim-true — 1,188/1,188
and 864/864 bytes match the source document's continuation. The λ ≥ ½
spurious-splice problem was real (shallow foreign support, removed by the
depth gate), but what survives on short prompts is *true* text that blind
judges still reject (a true 32-byte CDDL phrase doubling into the host's
continuation: judged 0–27; a true 12-byte signature completion: 7–16).
**The archive is right and the surface preference is not** — reported with
the judges' own words in the receipt.

**The shipped switch is S3**: λ ≥ ½ AND answered-rung depth == 1024 AND
verified LCP ≥ 16 — a one-line change to the packaged processor's copy
trigger. The learned detector (S4, 2–3 convex features) was measured and is
*not* needed: its committed set is byte-identical to S3's. It re-learned
depth and LCP from the data — the archive's own structure carries the
information, and relearning what can be read off buys nothing. Third
confirmation of the programme's rule: low-dimensional structure transfer,
learned capacity memorises.

## 8. Post-cutoff replication (freshgen)

The generation chapter was re-run on corpus v2 (post-cutoff; host exposure
impossible by construction) with the shipped package **as-is** — Pile-fitted
gates, S3 switch, no refitting, no redesign.

**Replicates exactly:** fidelity exact@64 = exact@120 = **1.000** on every
long-extension prompt, every host, both byte-consistent arms; greedy loop rate
falls to **0.000**; the S3 switch is silent where it must be — **zero**
committed bytes on all nosupport prompts, short-stratum copy share **0.082**
(the Pile hybrid's failure was 0.329), and every committed byte verbatim-true
(34,425/34,425). The Pile-fitted gates do not mis-transfer: they fire 11×
more selectively on fresh consults and are right 92.5–95.7 % of the time
when they fire (host: 59–61 %); v2-cal refits change the decision deltas by
≤0.0002. Tier-1 lane rule passes at every host.

**Replicates essentially, re-stated as corpus-dependent — and the deficit is
now located (fluencysrc, post-hoc over the stored raw responses).** Blinded
judge preference on long-extension prompts is **0.923 (DeepSeek) / 0.910
(GLM)** — inside the Pile band (0.916–0.977) but below the pre-registered
0.93 floor. The stratification inverts the first reading of the mechanism:

- prompts whose true continuation is **technical and specific** (Methods
  structure, digit-heavy) win for the archive **near-unanimously — 184:1**
  (0.995); Spearman(digit share, judge win) = +0.70.
- the 28 of 29 losses concentrate on prompts whose true continuation is
  **genre-generic expository prose** (0.830 pooled) — exactly where the
  host's invention is *indistinguishable in kind* from the truth.
- the losses that occur are **form, not fact**: 44 of 58 loss verdicts are
  pure form objections (tense, a comma, mid-word seams — several are
  byte-quantization artifacts at the 150-byte cap, and some are factually
  wrong, e.g. GLM repeatedly scoring the document's own "and of|fers" seam
  as a broken fragment while DeepSeek scores the same texts 25/25 for the
  truth). Swap-agreement collapses (0.37/0.41) precisely on those borderline
  seam prompts.

Stated precisely: **a blind judge prefers true text overwhelmingly when the
truth is distinctive, and the residual losses are form trivia and
quantization seams on prompts where any fluent continuation looks the
same.** The source stratification is confounded by construction (all
long-extension prompts are Crossref abstracts; arXiv appears only as
short-stratum natural-fork; no RSS pairs) — reported as an empty cell, not
papered over. One freshgen receipt exemplar was corrected (an
order-swap-inconsistent pair mis-cited as a double loss).

**Seam correction (seamfix).** The artifact was quantified before any re-judge:
archive-on long continuations ended mid-word in **135/216 = 62.5 %** (byte-cap
cuts, corpus-ground-truthed) versus **3.2 %** for the host arm (which stops at
token boundaries). Fixing it (trimming only mid-word endings, at their own last
whitespace; 158/378 pairs re-judged blinded, validation reproducing the
original numbers exactly first) splits the judges: **DeepSeek 0.923 → 0.940**
(+1.7 pp, ~22 % of its gap to perfection, now above the in-Pile band floor);
**GLM 0.910 → 0.901** — its losses were never the end seam but the *prompt
boundary* where a cut word resumes ("and of|fers"), which no trim can touch
because both arms share the same prompt. **The corrected post-cutoff judged
preference is 0.940 (DeepSeek, n=184) / 0.901 (GLM, n=162)**, reported in
place of 0.923/0.910. The residual deficit is judge-specific behavior on
word-boundary joins, not a property of the generated text.

**Label upgrades:** fidelity, degeneration, regime-silence, and decision
metrics now carry "host exposure impossible by construction." The judged-
preference figure is corpus-dependent and is reported as such: 0.92/0.91
post-cutoff against 0.93–0.96 on Pile.

## 9. Out-of-index generation: copy where support is deep, silent elsewhere (oogen)

The last unmeasured cell: prompts from documents ABSENT from the index
(fresh2-cal, domain-matched but not containing the test documents), shipped
package as-is. 3,024 blinded judgments.

**Where the archive answers on a document it does not hold, its byte beats the
host's pick at every depth:** at depth 1024 (shared boilerplate) the
archive's byte is the unseen document's true next byte **2,946/2,946 = 100 %**
(host: 32.3 %); depth 16: 66.3 % vs 30.4 %; depth 8: 65.5 % vs 31.3 %;
depth 4: 43.4 % vs 31.5 %. Even shallow foreign support is roughly 2× the
host, not a coin flip — and long shared boilerplate is common property that
the unseen document continues identically.

**Text quality is bimodal, and it splits the two regimes exactly at the S3
gate.** On full-depth boilerplate prompts, copy-S3 wins blind at **0.733 /
0.816** (both CIs above parity). On shallow-support prompts the MASK is a
judged harm (**0.225 / 0.200**, CIs below parity): byte-consistency with the
archive's shallow foreign consensus steers 94.5 % of bytes along another
document's topic (judges: "abruptly shifts to an unrelated Hibah/Takaful
study") — the splice mechanism, reached through masking rather than copying.
copy-S3 commits zero bytes there and is judged parity.

**The deployment rule ships unchanged:** copy under the S3 trigger (λ ≥ ½ AND
depth 1024 AND LCP ≥ 16), silent elsewhere. Every committed byte out-of-index
was verbatim-true and witnessed by 10+ cal documents; the decision delta is
+0.239 with **1,996 flips all right, 0 wrong**. The mask — valuable in-archive
— is contraindicated out-of-index. One rule covers both regimes; the depth
gate is what separates quoting shared truth from drifting into a foreign
topic.

## 10. Internal injection: external content never enters the geometry the gate reads (nginject)

NGM (arXiv:2605.16893) reports task gains from a *zero-parameter*
cosine-gated injection into frozen backbones, using the model's own
token-embedding aggregates. Our failed internal routes had all used *learned*
admission (probes, bilinear trust, 4,097-parameter H-GATE), so we re-tested
the internals claim with NGM's recipe and an *archive-derived* signal.

**The measurement that matters is the alignment statistic**, and it does not
depend on any task-eval power question:

| injected content | cosine to hidden states (L1) | (L14) |
|---|---|---|
| self-derived (NGM recipe) | 0.233 / 0.215 | 0.107 / 0.104 |
| **archive-derived (ours)** | **0.072 / 0.114** | **0.042 / 0.066** |
| shuffled-archive control | at the same level | — |

**Scope: now a six-point, two-family result (was single-host).** The
Olmicro-2.7B arm originally did not run (transformers 5.x required; that lane
carried 4.57.3) and was an empty cell; commit `7998a3f5e` scoped the claim to
Qwen3-8B. The `olmarm` lane then replicated the full protocol across the **whole
Olmicro ladder** (275M–2.7B, verify-olmicro-pinned checkpoints, same eight
documents at every size, mid layer at a fixed fraction of depth). Every
structural claim reproduces at all five sizes:

- **nginject ordering holds everywhere**: self-derived ≫ archive ≈ shuffled ≈
  random at both layers, all sizes (2.7B L1: archive 0.018 vs shuffled 0.016;
  Qwen3-8B imported 0.072 vs 0.069).
- **Anisotropy split holds everywhere**: embedding matrix isotropic at every
  size (top-1 0.011–0.019); the cone lives in hidden states.
- **After whitening, the verdict is unchanged and the gap is ~0**: centred
  archive-vs-control differences are a few thousandths at the oracle ceiling,
  straddling 0 in 16 of 20 L1 cells.
- **Both pre-registered scale priors were falsified** (mine included): the
  hidden-state cone *weakens* with scale, Spearman **−0.70** (0.246 → 0.062
  275M→2.7B), and the raw archive cosine tracks it down — exactly what the
  "raw ≈ cone" mechanism predicts, but in the direction neither of us guessed.
  Qwen3-8B's cone (0.54) is much stronger than any Olmicro size (≤0.25), so cone
  strength is host-specific; the *structural* claims are not. A small honest
  caveat: the 810M rung is a shared-floor outlier, documented in the receipt.

External content sits **at the level of shuffled and random controls**, 2–3×
below self-derived content: the archive's forecast never enters the subspace
the cosine gate reads. So the internal route fails not for want of trying but
because the gate can only see content that is already in the model's own
embedding geometry. Archive-derived injection through the same gate was
indistinguishable from its controls on bpb (+0.000093 [−0.00007, +0.00025])
and on task items.

**Caveat, stated because it bounds the claim:** our N1 (NGM reproduction) run
was underpowered

**Anisotropy tested and located (whitengate).** The natural rescue hypothesis —
that the archive's vectors score like controls only because embedding geometry
is distorted, and that correcting it would reopen the route — was tested under
nine registered normalisation cells and **fails**:

- The **embedding matrix is isotropic** (top-1 direction 0.54 % of variance;
  mean pairwise cosine of random embeddings 0.017). The cone is in the
  **hidden states** — 48 % of layer-1 energy lies in the mean direction
  (mean cos 0.540 / 0.396). So `nginject`'s raw 0.07–0.10 was ~90 % cone: it
  was measuring redundancy, which is what it looked like.
- Correcting anisotropy separates archive content from controls by only
  +0.001 → +0.005 cosine (doc-clustered CI +0.003…+0.007; 9/9 cells) against a
  **ceiling of 0.0075 even for the true next tokens**, and the corrected gate
  still does not beat its controls on bpb or on 1000-LAMBADA / 500-HellaSwag.
  **Conclusion: information geometry, not gate design.**
- **The mechanism claim, measured:** alignment tracks *redundancy*, not
  usefulness — ρ = −0.396/−0.308 in-corpus and −0.438/−0.341 out-of-index
  against the host's own surprise, ≈ 0 against bits-saved after partialling.
  A cosine gate against a frozen residual stream is a **predictability
  detector**, and it structurally rejects what a memory exists to supply.

**Caveat, stated because it bounds the claim:** our first N1 (NGM reproduction)
run was underpowered — 4 LAMBADA items and 0 HellaSwag/ARC items — so its null is
uninformative rather than a replication failure.

**Properly powered N1 (ngpower).** On loglikelihood-scored multiple-choice at
full set sizes — LAMBADA 5,153, HellaSwag 10,042, ARC-easy 2,376, PIQA 1,838 —
NGM (λ=0.1, layers 1 & 14, cosine+ReLU) does **nothing**: +0.00, −0.07, −0.13,
+0.16 pp; three-benchmark average **−0.07 pp [−0.22, +0.09]**; only ARC-easy's
bits delta excludes zero and it is harmful (+0.0047 bits/token). The per-item
detection floor is now 0.31 / 0.20 / 0.57 pp, i.e. *below* the paper's claimed
0.5–1.5 pp, so this null is informative. Two things must be said at once:

1. **This is not yet a refutation.** NGM's reported gains are on **generative
   and code benchmarks scored by sampling** — HumanEval +4.26, GPQA-Diamond
   +6.56 (v1); LiveCodeBench +3.0, GPQA +3.03 (v2) — under a sampling protocol
   (T=0.7, top-p 0.8, top-k 20). We measured a different task family. The
   defensible sentence is "NGM does nothing on loglikelihood-scored MC
   benchmarks", not "NGM does not replicate". A matched-protocol test is
   running.
2. **A power lesson worth keeping.** The 1,000/1,000/500 subsample returned
   +0.50 / +0.10 / +0.40 pp — the exact "consistent with the paper" pattern one
   would have reported from a slightly larger but still underpowered run — and
   it **did not survive** the full sets. Any task-level claim at sub-pp effect
   sizes must report its detection floor alongside the estimate.

Only the mechanism statistic reproduces cleanly (alignment: self-derived
0.217/0.198 at L1 vs shuffled 0.074/0.066 and random 0.066/0.077 — same
ordering as their 0.312/0.137).

## 11. Gate size is not a lever in generation (gg64)

Every generation result so far used the 4-parameter gate; gate64 (63 features +
intercept) had only ever been used for scoring, where it buys ~0.005–0.007 bpb.
Run head-to-head in both cells:

- **In-archive:** the two gates are byte-identical on **every** long-extension
  pair (216/216) and on every copy-S3 pair (756/756). Where the mask arm
  differs, gate64 binds *harder* (mean μ 0.595 → 0.751 in-archive, 0.524 →
  0.725 out-of-index) and is judged **worse**: out-of-index shallow 0.310/0.333,
  in-archive short 0.360/0.352 (CIs below parity).
- **Out-of-index:** gate64 is *less* selective where selectivity matters — its
  fire rate at depth ≤ 8 is 2–3× gate4's. Its one apparent win is truth-path
  next-byte accuracy of the mask (+3.3…+5.1 pp top-1), which is exactly the
  frame `oogen` showed is bought with register-breaking splices.
- **The structural rule does all the work:** the S3 committed set is the *same
  set* under all three gates (Jaccard 1.000, zero gate-only positions, all six
  cells). Extra features neither substitute for the depth veto nor complement it.

One subtlety worth keeping: gate64's scoring advantage (~0.005 bpb) **reverses**
when the same fitted gate is evaluated at the byte position a streaming gate
must actually use. A gate fitted for bits/byte need not be a gate fitted for
the decision to speak.

**Ships: gate4, unchanged.** The honest sentence for the paper: gate size is
not a lever in generation; the regime switch is structural.

## 12. The session archive: a second, non-overlapping scope for the same machine (ctxnovel)

The archive need not be a corpus. Point it at the running session and the same
carried-state index, the same four-scalar gate and the same admission rules
apply. With 891 mechanically-verified novel identifiers defined once and reused
2–5× at 512 B / 2 KB / 8 KB separations (48 synthetic coding sessions, 1,442
reuse occurrences, 11,512 scored positions), and novelty defined
**depth-conditionally** — the corpus archive has *zero* support at depth ≥ 16
and ≥ 32 at every such position, and even the 100 GB Pile has 0/4,302 support
at identifier body bytes:

- **The session channel supplies what the corpus cannot.** At those positions it
  removes **−2.93 bpb** of Olmicro-1.4B's 4.81 (61 % of its bits; CI excluding
  zero) and **−3.56** of Qwen3-8B's 5.99, while the corpus arm is significantly
  *worse* than the host on Olmicro (+0.067 bpb) and indistinguishable on Qwen.
  At identifier body bytes it prices the name at **0.0013–0.0016 bpb with 100 %
  next-byte accuracy** against the host's ~50 %.
- **No distance decay, 512 B → 8 KB**, on either host — flat in every arm. The
  pre-registered decay was falsified: 8 KB sits inside both hosts' windows, and
  the carried-state index has no distance decay by construction.
- **The union is non-overlapping.** The both-channels arm equals the session
  arm (99.95 % of its gain over the host had session support), and where the
  corpus answers, the session channel's top byte agrees with it only **6.3–6.5 %**
  of the time. *The corpus answers the shared language; the session answers the
  name.*

**Methodological note that generalises:** novelty must be defined
**depth-conditionally**, not by short n-gram absence. 99.1 % of pronounceable
4-grams occur somewhere in a 100 GB corpus, but `I_4 ≠ ∅` tests the *shallowest*
rung, which this machine barely uses — at d1024 the index answers 6.8 % of Pile
positions and 0.5 % of Common Pile positions. The 5-gram-absence criterion was
wrong and is retained in the receipt as discarded.

## 13. Why the depth veto works: it is the cheap proxy for phrase-level agreement (nfan)

The kernel evaluated on **N-byte strings** rather than one byte — "what fraction of
witnesses agree on the whole next N bytes" — was implemented by sampling K
witnesses from the answering interval and reading N bytes forward from each
corpus offset (no transport change).

**It is the better support measure, decisively.** Modal share at N=16 scores
AUC **0.777 (TEST) / 0.813 (CAL)** against the depth-1024 label, where
distinct-next-byte width scores 0.683 / 0.650 and next-byte modal share
0.681 / 0.672. The predicted failure is visible exactly where it was predicted:
at rung 8 the next byte still looks confident (width median 3, modal share
0.83) while **16-byte agreement collapses to 0.06–0.07**. *Next-byte confidence
is a mirage at shallow rungs.*

**But it cannot replace the switch,** for two independent reasons. Without the
depth condition a lone modal ≥ 0.9 threshold commits on 8.7 % of rung-8 and
2.8 % of rung-4 out-of-index positions whose copies are verbatim-true only
4.6 % / 2.4 % (aggregate out-of-index fidelity **0.516** versus S3's 0.998).
With the depth condition it selects **exactly the same positions** —
`depth==1024 ∧ LCP≥16` and `depth==1024 ∧ modal≥0.9` agree on 891/891 (cal)
and 904/904 (test).

**And the cost is prohibitive:** 6.4 / 4.2 / 2.7 positions/s for K=16/64/256
(unbiased), versus ~3,500 queries/s for the shipped ranked walk — three orders
of magnitude — and the uniform sampler needs a materialised trie node the
container does not expose (0/8 at rungs 8/16/32/1024; reported as a capability
gap, not patched). K=64 suffices for the decision (K=64 vs K=256 agree on
99.99 % of fire decisions).

**The unification:** **depth 1024 is the cheap O(1) proxy for N-byte phrase
agreement.** That single fact explains three otherwise separate results — why
the depth veto does all the work (`offswitch`), why more gate features add
nothing (`gg64`: the information is already captured), and why the learned
support detector produced a byte-identical committed set (`offswitch` S4). The
structurally correct switch is also the cheapest one.

## 14. The internals are closed in every formulation — and the rung ladder is a pointer ladder (vocabgate)

The last untried internal formulation: compare in the **shared vocabulary basis**,
where the archive's chain-rule lift `q_token(v) = Π q_byte(s(v)_i | ·)` and the
model's own next-token distribution (unembedding projection) live on identical
support — no embedding geometry, no cosine to a hidden state.

**Similarity is real and grows with depth:** Bhattacharyya against the model's own
distribution 0.341 → 0.493 → **0.595** at rungs 8/16/32, versus shuffled-position
controls 0.147/0.100/0.141 and a permuted-own-token control 0.320/0.189/0.065
(gap +0.021 → +0.517).

**But it saturates, for a structural reason that reframes the whole ladder:** at
rung ≥ 32 the archive's answering interval has **width 1** — it is quoting *one*
verbatim occurrence, and `q_token` collapses from a 2,303-token distribution to a
**one-hot pointer**. **The rung ladder is a pointer ladder, not a confidence
ladder.** *Depth 1024 is not "the archive is sure"; it is "the archive points at
exactly one place."* That single fact re-explains the generation results: at depth
the archive is not a distribution but a lookup, so mixing with it is mixing with a
one-hot — which is why copy works and soft mixture cannot.

**Admission fails in this formulation too** (Δbpb −0.000121 [−0.000399, +0.000166]
at λ=0.1, sweep sign-flipping with no dose response, LAMBADA within one item at
every λ). **Measurement succeeds:** top-1 agreement between `q_token` and the
model's argmax has **199/199 precision** at rung ≥ 32 and lifts the rung-8 hit
rate from 0.156 to 0.700.

**Complete closure, five formulations:** learned probes / residual edits
(memorisation), cosine-gated embedding injection (external content at
shuffled-control alignment; anisotropy correction does not help), distribution
expectation in embedding space, embedding-space residual, and vocabulary-basis
comparison. Every one *measures* the archive's information and none *admits* it.
The output distribution remains the only interface — now a measured result rather
than an absence of alternatives.

## Conclusion

The archive's **generation** value is verbatim retrieval of what it uniquely
holds — not a distributional prior over tokens. The mixture (four-scalar gate)
is the right mechanism for scoring and decisions; the surface text wants the
copy. The generation path is two-regime: byte-consistent (masked sampling or
LCP copy) where the archive verbatim holds the continuation, the host's own
distribution everywhere else. The regime switch is solved: λ ≥ ½ AND rung depth 1024 AND
verified LCP ≥ 16 — structural, not learned, and verified blind on both
strata.

Judging discipline: blinded rubric, both orders, temperature 0, exact model
ids recorded; raw responses retained. Known confound, disclosed: archive-on
text is cheaper under its own arm and *more* expensive under the frozen host,
so likelihood-based judging is invalid — the rubric is pairwise and blinded.
Population label for all scoring tables: in-container Pile; host exposure
likely and unverified.

Receipts: `/mnt/nvme2n1/erikg/emend/{gentest,charbyte,tokfix,confsamp}/RECEIPT.md`.

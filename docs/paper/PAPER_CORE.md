# Olmicro: archive-conditioned compression across a fixed-architecture scaling ladder

**What this document is.** A record of what we measured when a suffix-indexed corpus
model was interpolated with frozen neural models and then used to generate text. The
mechanism has clear antecedents and we build on them deliberately: suffix-array n-gram
retrieval is infini-gram (Liu et al. 2024), byte-level backoff is PPM (Cleary & Witten
1984), linear interpolation with a neural LM is kNN-LM (Khandelwal et al. 2020), and a
learned position-dependent interpolation weight over retrieval-confidence features is
Bakhtin et al. 2018 / He et al. 2021 / Hsu 2007. Our part is the working byte-level
implementation (O(1) carried state per byte) and, above all, the measurements below —
chiefly that interpolation produces excellent numbers and poor text, and why. Full
citations: [`RELATED_WORK.md`](RELATED_WORK.md).

**Nucleating result.** Five fully open base models from one family — 275M, 450M, 810M, 1.4B,
2.7B, identical architecture and training recipe — each frozen, each given per-position access
to a 100 GB suffix-indexed corpus through a small learned reliability gate. Compression
improves at every size, by a **measurable fraction of what scale itself buys**:

> **450M with the archive (0.7287 bits/byte) beats 2.7B without it (0.7389).**

No model weight is trained. No prompt, no context window, no fine-tuning: the archive is
queried per position and mixed into the model's output distribution.

---

## 0. The contribution, stated as the reframing it is

A language model spends its training compute compressing text into a small
parametric space, and in doing so it is forced to *generalize* — it keeps the
regularities and throws away the specifics. The corpus itself is the opposite
object: it holds every specific, exactly, for free, but knows nothing about
anything not in it. This programme's claim is that **these two objects are
complementary in a precise, measurable way, and that merging them at the
output distribution is both sufficient and near-free**:

```
p′(x) = p_host(x) + λ_t · ( q_corpus(x) − p_host(x) )
```

the model as generalizing prior, the corpus as exact residual, four scalars of
admission. We call this **emending the model**: correcting its text against the
source, without touching the model. The four contribution claims that follow
from it are:

1. **It is practical on raw bytes.** The memory is a suffix index over bytes
   with document framing — no tokenizer, no embedding, no vocabulary shared
   with the host. One corpus therefore serves hosts with different tokenizers,
   which is the usual blocker for retrieval memory. Consultation is O(1) per
   byte via a carried node (a stack of suffix-array intervals), so per-position
   admission is affordable *during* generation (measured 15–19 k positions/s on
   CPU while the GPU decodes).
2. **It is a genuine plug-in.** Frozen weights, a logits interface, no
   assumption about architecture, memory class, or training. Demonstrated on
   six heterogeneous hosts spanning full attention, GLA, straight GDN-2,
   Falcon-H1 hybrids and the Olmicro family — with lift ordered by *how much the
   host does not know* (−2.84 pp per decade of parameters on Pile), not by
   architecture. A gate fitted on one corpus transfers to another at 2.3–3.1 %
   cost (weights sign-identical, ρ = +1.000).

   The admissibility argument is sharpest for **sparse models**: a 256-expert
   mixture-of-experts would need one adapter *per expert per layer* to adapt
   parametrically, and a learned internal injection would have to align with
   every expert's output. This mechanism needs **nothing per-expert** — one
   logits tensor, four numbers of gate. As architectures move toward sparsity
   and in-model memory, the set of models that can be *adapted* shrinks while
   the set that can be *emended* stays whatever exposes a logits interface. In
   practice the MoE host's difficulty was entirely generic infrastructure (a
   69 GB load, meta-tensor copying, and expert routing that shifts under
   left-padding — which we measured: routing changed at 5,189 positions, so MoE
   hosts cannot be batch-scored with padding); none of it touched the mechanism.
3. **Generation is made faithful, which is the part the prior literature did
   not have.** Interpolating distributions is a perplexity win and a text loss:
   measured, mechanistically diagnosed (the tokenizer rank gap; the
   multiplicative 0.9³⁰ wall; a confidence gate that is not a verbatim-support
   detector), and fixed (byte-consistent admission plus a structural regime
   switch), giving copy fidelity 1.000, degeneration *below* the plain host, and
   blind-judge preference 0.94/0.90 post-cutoff.
4. **The value is corpus-first, and the published numbers are lower bounds.**
   On text published after every host's release, lift roughly doubles from an
   archive 1/600th the size; a same-size archive of pretraining text gives
   ~0.8 %. Build the archive over the deployment corpus.

What this means for how one should read a language model: not as a storehouse
that should be made to hold more, but as a **generalizer that should be
emended by the source it is made to work on**. In-model n-gram memory
(Engram and successors) pursues the first reading and requires training; ours
pursues the second and requires none.



```
λ_t   = σ(w · f_t + b)                          4 parameters
p′(x) = (1 − λ_t) · p_host(x) + λ_t · q_archive(x)
```

σ is the logistic function; `f_t` are three structural statistics of the retrieval at
this byte (winner mass, class width, rung depth). This is a one-unit logistic gate; the
form is established (see [`RELATED_WORK.md`](RELATED_WORK.md) §3). Two things we learned
about it: gate weights are sign-identical and rank-correlated ρ = +1.000 across corpora,
transferring at 2.3–3.1 % cost, so λ is a property of the *retriever* rather than of the
corpus; and λ alone is not sufficient for generation (§9 of
[`RESULT_GENERATION.md`](RESULT_GENERATION.md) — it fires on a third of short-support
bytes and every archive arm is then judged worse than the host, so the working switch is
structural).

`q_archive` is the empirical conditional of the corpus given the exact preceding bytes,
retrieved from a suffix array. `f_t` is a handful of archive statistics — class confidence,
context length, class width. `λ` is therefore an estimate of *the probability that the archive
is the better predictor at this position*, and the mixture is a Bayes reliability weighting.

Equivalently — and this is the sharper reading — the mixture is a **residual pass-through**:

```
p′(x) = p_host(x) + λ_t · (q_archive(x) − p_host(x))
```

The corpus enters the prediction as a residual: its *disagreement* with the model,
computed exactly by the index, admitted in proportion to a learned gain. The structure is a
Kalman observer — host as prior, archive as measurement, λ as gain — and the paper's other
results read as its predictions: the ladder's −2.84 pp/decade is the optimal gain shrinking
as the prior sharpens; the archive-size curve is better measurements supporting higher gain;
verbatim copy is the measurement-error-zero regime where λ saturates. The residual is added
at the output, in the model's native byte space, and nowhere else: every route into the
model's own representation (hidden-state probes, residual-stream edits, context insertion)
was measured and closed — the corpus cannot be re-encoded, only admitted at the last step
before bytes, where it is already exact. Emending, not amending: the model is never touched.

**The state is carried, not recomputed.** Consultation advances by `extend(node, b)` and
backs off by `relax` — O(1) per byte. The state is a stack of suffix-array intervals whose
size grows with the **corpus**, not with the sequence length. This is what makes per-position
consultation affordable at all, and it is why the archive can act as memory a fixed-size
recurrent state cannot hold.

## 1a. The post-cutoff ladder: the lift survives on text the models provably never saw

Re-measured on a corpus published strictly after every host's release date
(provenance receipts; contamination impossible by construction), the lift
**doubles** at every size — 35.7→34.8 % across 275M→2.7B from a 152 MB archive
(the published ladder used 100 GB) — with slope −1.783 pp/decade
[−1.961, −1.617]: the capability curve transfers and flattens, exactly as
predicted for text every size is comparatively ignorant of. Out-of-index
(document-disjoint, both contamination directions eliminated) retention is
43.7–44.8 %. A size-matched *Pile* archive lifts the same fresh text by only
0.60–0.84 %: the archive's value is corpus-first — build it over the
deployment corpus — and the published in-Pile numbers are lower bounds on
deployment lift, with contamination the best-supported reading of why — and
scope caveats (domain mix, size×domain interaction, prefix-not-sample control)
in the full note. Full tables: [`RESULT_POSTCUT.md`](RESULT_POSTCUT.md).

## 2. The ladder

Olmicro: 80 % recurrent Gated DeltaNet layers + 20 % full attention at every size, **no
positional encodings**, one three-stage recipe, 1,707 released intermediate checkpoints.

Identical evaluation for all five: document-disjoint roles (fit 512 / cal 128 / test 128) over
a 100 GB Pile index, gate fitted on calibration only, **test opened once per size**, the same
consultation ladder.

| size | params | frozen | `gate4` (4 scalars) | `gate64` (64 features) | relative lift | absolute lift [95 % CI] |
|---|---|---|---|---|---|---|
| 275M | 275,493,760 | 0.9384 | 0.7788 | **0.7668** | **18.28 %** | −0.1715 [−0.2231, −0.1312] |
| 450M | 454,166,976 | 0.8832 | 0.7394 | **0.7287** | 17.49 % | −0.1545 [−0.2044, −0.1168] |
| 810M | 810,354,816 | 0.8294 | 0.7007 | **0.6910** | 16.68 % | −0.1384 [−0.1866, −0.1023] |
| 1.4B | 1,422,110,720 | 0.7816 | 0.6651 | **0.6563** | 16.03 % | −0.1253 [−0.1707, −0.0909] |
| 2.7B | 2,688,613,632 | 0.7389 | 0.6324 | **0.6245** | **15.48 %** | −0.1144 [−0.1562, −0.0820] |

**The law — stated against capability, not size.** Within Olmicro, relative lift falls at **−2.840 percentage points per decade of parameters**
(SE 0.191, R² 0.987); bootstrapped over the 128 paired test documents, **−2.904 pp/decade
[−3.472, −2.400]**; endpoint difference 2.7B − 275M = −2.856 pp [−3.397, −2.369]. Absolute
lift falls linearly in log-parameters at +0.0577 bits/byte per decade (R² 0.983). The
4-scalar gate recovers the same slope (−2.626), so the shape is not an artefact of the wide
gate.

**But the parameter axis is a proxy, and a lossy one.** Tested in a second family
(OLMo-2 1B/7B/13B) the slope is *not* the same — −1.31 pp/decade against Olmicro's
−1.78, interaction +0.47 [+0.39, +0.56] — whereas plotted against **frozen bpb** the
two families collapse onto a shared intercept (offset +0.25 [−0.13, +0.65], including
zero). A matched-size pair settles the direction: **Olmo-3-7B lifts 0.84 pp less than
OLMo-2-7B at the same parameter count**, and OLMo-2-13B (13.7B) and Olmo-3-7B (7.3B)
sit at the same frozen bpb with the same lift. The law is therefore about **how much
the host does not know**, with size merely correlated. Tables:
[`RESULT_POSTCUT.md`](RESULT_POSTCUT.md) §6.

**The law as an equation, at fixed architecture and size.** Olmicro releases 1,707
intermediate checkpoints, giving an axis on which parameters, architecture and
tokenizer are *identical* and only training progress varies. Nine checkpoints of the
1.4B run, one gate held fixed:

```
relative lift  =  28.44 + 7.61 · frozen bpb      R² = 0.9998, residual RMS 0.099 pp
```

and the across-size ladder's points fall on that same line (residuals 0.154 pp across
sizes vs 0.101 pp within the model; capability slopes +6.333 within vs +5.903 across,
difference CI [−0.044, +0.933] — indistinguishable). **Size is a proxy for frozen
bpb, and frozen bpb is the variable.** Two caveats carried honestly: the within-model
curve is not monotone (4 reversals in 8 steps, and the −1.80 pp/decade headline is
dominated by the untrained endpoint; trained-only slope −0.35), and **one training run
spans 0.48× the entire 275M→2.7B ladder** (24.5× including the untrained endpoint) —
so checkpoint choice, unreported in this literature, is a confound of the same order
as a 10× change in model size.

## 3. Why the percentage is the wrong currency

The frozen curve is itself linear in log₁₀(parameters) at ≈0.20 bits/byte per decade. Effort
is exponential; gain is linear in its logarithm. So a *nearly constant percentage* converts
into a *shrinking* parameter-equivalent:

| host | equivalent frozen size | multiplier |
|---|---|---|
| 275M | ≈ 2.0 B | **≈ 7×** |
| 450M | ≈ 2.8 B | ≈ 6× |
| 810M | ≈ 4.0 B | ≈ 5× |
| 1.4B | ≈ 6.0 B | ≈ 4.3× |
| 2.7B | ≈ 10 B | **≈ 3.7×** |

Compute scales worse than parameters (pretraining ran 423 B → 5.07 T tokens across this
ladder), so the compute-equivalent saving is larger than the parameter one — several times
larger at the small end. **The archive substitutes for the most compute where models are
cheapest**, which is also where deployment is cheapest.

## 4. The lift is a capability curve, not a size curve

Two intermediate 1.4B checkpoints, scored identically to the final model: **early 17.22 %,
late 16.26 %, final 16.03 %.** An under-trained host benefits as a smaller one does.

So the independent variable is not parameter count — it is **how much the host still does not
know**, and parameters and pretraining tokens are two routes to it. That reading predicts the
slope in §2 and is directly tested here along the training axis. It also explains why the
archive pays most on hosts with fixed-size recurrent state, which cannot re-read their past.

## 5. Architecture confirmed, not assumed

Resolved from the model collection API rather than from documentation; all five are
apache-2.0 and ungated. Verified by measurement: **4:1 GDN : attention at every size**,
`rope_theta` unset, no rotary module, and **logits bit-identical under shifted and reversed
`position_ids` — difference exactly 0**. The models have no positional prior at all, so the
archive's content-addressed matching is not competing with a learned position signal. A single
byte-level BPE tokenizer is shared across all five and passes byte-completeness on every size,
so bits/byte is defined identically throughout the ladder.

## 6. Scope and threats to validity

1. **The evaluated text is inside the index.** This is a codec-with-archive measurement, in
   the same sense that a dictionary codec's dictionary is part of the codec. It is a
   compression result, not yet a claim about text the archive has never seen.
2. **Host exposure to the corpus is unverified.** These models were pretrained on large public
   corpora and may have seen both the evaluation text and the indexed text. Until the ladder
   is repeated on documents published after each model's release, no result here should be
   read as a knowledge claim.
3. **Test sets are small**: 128 documents and ~524 k bytes per arm, one split, one seed per
   size. All intervals are document-paired bootstraps.

## 7. Open work

1. **Post-cutoff replication** — the same ladder on documents published after each model's
   release. This is the single experiment that converts a compression result into a knowledge
   claim.
2. **Task evaluations — ANSWERED as a boundary, not a gain.** Measured, and the reason is
   structural: an exact-match archive **confirms but cannot inform**. The gate fires only where
   the model's own recent bytes reproduce archived bytes, so it can reinforce a correct path
   (S3 copy: judged 0.94-0.96 vs frozen; `recall` +46% where the probe supplies the prefix) and
   it can compress (35% bpb where the context *is* corpus-like text), but it cannot inject a
   fact the model is not already producing. Demonstrated directly: a verbatim-reproduction task
   whose gold span sits in the archive gave pointer arms **byte-identical to frozen with the
   gate firing zero times**, because the model diverged from the material at byte 14 and no
   anchor ever formed. See `RESULT_RETRIEVAL_VS_VERIFICATION.md` and `GENERATION_FIX.md`.
3. **Incremental index update** — in progress upstream (append-mode engine: rope/BWT-merge,
   measured at 0.02-0.04 ms/append with freshness by construction), so a session corpus can grow
   with the text rather than being rebuilt. This changes what can be *tested* (a chain that
   quotes what it just wrote), not what the mechanism can do.
4. **Retrieval into the prompt — TESTED, and it does inform.** Inserting retrieved text as
   prompt content and letting the model read it is the route that works: SQuAD frozen 16.75 ->
   **66.00 EM** (`RESULT_PACKAGE.md`), code pass@1 0.689 -> **0.872** with execution as the
   verifier (`RESULT_CODE_VERIFIER.md`). But it has three measured boundaries, and they are
   where the remaining work is: it **saturates** (recall@1 +12.3 points bought +0.25 EM), it
   **reverses** on multi-hop (wider k is worse; k is not a set-assembly mechanism), and at
   100 GB the loss is **100% selection** against a locate budget of 0.174 s/occurrence
   (`RESULT_SCALE.md`). The one component the map shows to be missing is a cheap, reliable
   placement function that ranks sets rather than passages.

## 8. Artefacts

| what | where |
|---|---|
| lane: five sizes, receipts, per-size arms, consultation rows | `/mnt/nvme2n1/erikg/emend/olmicro/` |
| shared harness: carried node, futures/LCP, gate, asserted scoring | `/mnt/nvme2n1/erikg/emend/core/` (`emend_core.py`, README, tests, `READY`) |
| this document | `docs/PAPER_CORE.md` |
| supporting detail: scaling-law report | `docs/RESULT_OLMICRO_SCALING.md` |

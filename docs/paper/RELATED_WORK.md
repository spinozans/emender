# Related Work, and What This Programme Actually Contributes

**Written to be read by a reviewer who will check every claim of precedence.**
The short version: the retrieval mechanism is old, the interpolation is old, and
the learned per-position weight is old. What is not old — and what this
document claims — is a set of *measurements about what these mechanisms do when
used to generate text*, which the earlier work did not report.

---

## 1. The archive: suffix-indexed n-gram retrieval

**Infini-gram** (Liu, Min, Zettlemoyer, Choi, Smith; arXiv:2401.17377, 2024)
is the direct ancestor of our retrieval component. A suffix array over 5 T
tokens (Dolma, RedPajama, Pile, C4) answering unbounded-length n-gram queries,
with backoff applied **only when the denominator is zero** — so the effective
context is one token beyond the longest indexed suffix. That is precisely our
depth ladder with hardest-first backoff. Infini-gram-mini (FM-index, 83 TB) and
OLMoTrace extend it to internet scale and output-tracing.

**Prediction by Partial Matching** (Cleary & Witten, 1984) and the
context-mixing family predate all of it at the *byte* level, with escape
probabilities as the backoff mechanism. Our byte-level interval stack is
structurally the same idea with an array index instead of a trie.

*What we add here is implementation, not concept:* O(1) per-byte consultation
via a carried node (a stack of suffix-array intervals advanced by `extend` and
`relax`), which makes per-position consultation affordable during streaming
generation rather than as a per-position query. Prior work queries; we advance
a state.

## 2. The mixture: linear interpolation of a retrieval model with a neural LM

**kNN-LM** (Khandelwal et al., arXiv:1911.00172, ICLR 2020) —
`p = λ·p_kNN + (1−λ)·p_LM` with λ a single scalar tuned on a validation set
(λ ≈ 0.3). This is our equation with a constant.

**Infini-gram** interpolates with neural LMs and reports up to 73 %
perplexity reduction, including against Llama-2-70B. It already uses **two**
λ's, distinguishing sparse (single-continuation) from non-sparse estimates — a
hand-specified two-state version of a position-dependent weight.

## 3. The weight: learned, position-dependent interpolation

This is the part we cannot claim, and it is old:

- **Hsu, "Generalized Linear Interpolation of Language Models"** (ASRU 2007):
  the general form `p(w|h) = Σᵢ λᵢ(h)·pᵢ(w|h)` — interpolation weight *functions*
  over history features. The mathematical object, in 2007.
- **Bakhtin, Szlam, Ranzato et al., "Lightweight Adaptive Mixture of Neural and
  N-gram Language Models"** (arXiv:1804.07705, 2018): *"a small network which
  predicts the mixture weight between the two models… at each time step…
  trains quickly on small amounts of held-out data, and does not add overhead at
  scoring time."* This is our design, stated in 2018.
- **He, Neubig, Berg-Kirkpatrick, "Efficient Nearest Neighbor Language Models"**
  (2021), retrieval adaptor: features are the neural LM's max probability, its
  entropy, log frequency of the immediate n-gram context for n = 1..4, and
  **fertility — the number of unique words that succeed the context**. Those are
  our winner mass, depth, and class width, under different names, in 2021.
- **Yogatama et al., "Adaptive Semiparametric Language Models"** (TACL 2021)
  and **Drozdov et al., "You can't pick your neighbors, or can you?"** (Findings
  EMNLP 2022) both motivate per-token coefficients against kNN-LM's single λ;
  the latter introduces per-example formulation and analyses *when* retrieval
  helps.
- **Prior art for the task-level warning (added 2026-12-06, after our task-pillar
  measurements):** **"kNN-LM Does Not Improve Open-ended Text Generation"**
  (arXiv:2305.14625, EMNLP 2023) — closest prior: kNN interpolation's
  perplexity gains do not carry to open-ended generation; we extend this to
  *quantified task-item harm* (paired McNemar with A/A floors), to a **sign
  reversal** (−45.5 pp LAMBADA under a fitted gate; −11.2 pp under constant
  λ=0.25), and to the mechanism (λ saturation on the most-witnessed text).
  **"Great Memory, Shallow Reasoning: Limits of kNN-LMs"** (arXiv:2408.11815,
  NAACL 2025) names the perplexity/reasoning gap. **"Making Retrieval-Augmented
  Language Models Robust to Irrelevant Context"** (Yoran et al., arXiv:2310.01558,
  2023) and **"The Power of Noise"** (Cuconasu et al., ICLR 2024,
  arXiv:2401.14887) — attribution corrected 2026-12-06 after the trust-filtering
  survey caught the two papers swapped — plus the RALM-robustness line
  (Mallen et al. 2023, Shi et al. 2024) document
  retrieval *hurting* when context is misleading — our shallow-support forking
  result (Kotava; benchmark text at 100 GB) is the suffix-archival version of
  the same phenomenon, at mixture level rather than prompt level. To our
  knowledge the **archive-size saturation law** (unbounded winner features →
  λ→1 host-independently on benchmark text; refit halves the coefficient but
  cannot bound an unbounded feature) and the **format-conditional divergence**
  (4-way ranking survives 100–200-bit gold-crushing; open-vocab collapses) are
  new.
- **Prior-art verdicts (trust-filtering survey, 2026-12-06; full detail in the
  survey receipt):** the **depth-floor/pointer-trust law is ADJACENT BUT
  DIFFERENT** — closest: infini-gram's sparse-vs-non-sparse two-λ interpolation
  (arXiv:2401.17377; sparse = our width-1 pointer regime, reported more
  predictive), van den Bosch's match-length-gated session cache
  (arXiv:2611.19455), He et al. fertility (arXiv:2109.04212), and **QuCo-RAG**
  (arXiv:2512.19134, gates when-to-retrieve on corpus frequency via
  infini-gram) — but none states trust-only-where-distinctive with the
  measured task-level catastrophe→floor→restoration arc. The **winner-saturation
  law: NOT FOUND** (frequency-harm direction supported by the Long-Tail Crisis,
  arXiv:2503.22426 — kNN-LM helps high-frequency tokens, not the tail — and
  Wang et al. 2305.14625); the **self-capture loop at retrieval time: NOT
  FOUND** (model-collapse training loops are the adjacent family);
  **witnessed-not-known as a principle: NOT FOUND** (entity-popularity gating,
  Mallen 2212.10511, is adjacent). Towell 2026: UNVERIFIED (unlocatable).
- **Context-dependent and context-conditional LM adaptation** (Liu et al.,
  Interspeech 2008; Raju et al., Interspeech 2018) predict interpolation
  weights from context features for ASR LM combination.
- **FactorEngram** (arXiv:2609.35578, 2026) gates n-gram memory at the basis
  level with a context-dependent α; **TARG** (arXiv:2511.09803) and **"A Note on
  k-NN Gating in RAG"** (arXiv:2601.13744) gate *whether to retrieve at all*
  from uncertainty signals.
- **"Infinigram: Corpus-Based Language Modeling via Suffix Arrays with LLM
  Probability Mixing"** (technical report, A. Towell, 2026) describes α that
  "can be fixed or adaptive based on the Infinigram model's confidence (match
  length and frequency)", plus "Hierarchical Suffix Weighting" across suffix
  lengths. This is the closest published statement to our gate; it is a
  self-published technical report rather than a peer-reviewed paper, and it
  should be cited regardless.

**Consequently, the paper does not claim novelty for the gate.** Four scalars
over depth, width and winner mass being sufficient is a *finding about the
features* (reported below), not a new architecture.

## 3b. In-model n-gram memory: adjacent, and moving fast (2026)

The n-gram revival is currently happening *inside* models, which is a different
object from ours (external, frozen, output-space). Recorded because a reviewer
will ask, and because three of these are close neighbours:

- **Engram**, "Conditional Memory via Scalable Lookup: A New Axis of Sparsity
  for LLMs" (arXiv:2601.07372, DeepSeek-AI + PKU, Jan 2026): hashed n-gram
  embedding with O(1) lookup written to the residual stream; motivated as a
  sparsity axis alongside MoE, with a U-shaped allocation law. **Trained in.**
- **FactorEngram** (arXiv:2609.35578, Sep 2026): n-gram memory factorized into
  shared basis vectors with a basis-level gate α_t; gains at 340M/1B.
- **Reached production**: Qwen4-35B-A3B (released 2026-12-04) ships ~20.5B
  parameters of **Per-Layer N-gram Embeddings (PLE)** within its ~56B total —
  the first major-vendor model family with an in-model n-gram memory in the
  shipped weights. Noted as the field-level signal; we have not measured it
  (no Base tier as of this writing, natively multimodal, post-trained only — and
  its training data postdates our post-cutoff corpus, so the "provably unseen"
  property fails for this host).
- **Delta N-gram** (arXiv:2610.31125, Oct 2026): forward-only continual writes
  into a model's *native* n-gram table, base table never modified.
- **User as Engram** (arXiv:2606.19172): per-user memory as local parametric
  edits, α = σ(·) gate into the residual stream.
- **NGM** (arXiv:2605.16893, 2026): advertised training-free, plug-and-play
  external n-gram memory. **Closest to our claim; measured (see below).**

**Our measurement of NGM (ngpower, ngmatch).** On Qwen3-8B (λ=0.1, layers
{1,14}, N={2,3}, cosine+ReLU, exactly as published) we find **no task gain** on
any benchmark, using both scoring rules and full set sizes:

| benchmark | Δ | 95 % CI | detection floor at this n |
|---|---|---|---|
| HumanEval, executed pass@1 (164) | **+0.00** (132/164 both arms, 0 discordant) | [0, 0] | 1.71 |
| GPQA-Diamond, sampled T=0.7/0.8/20 (198) | +0.51 pp (one item) | [−1.01, +2.02] | 4.90 (A/A seed noise: −4.04, 12 flips) |
| GPQA-Diamond, loglikelihood | +0.51 pp | [−1.52, +3.03] | 2.83 |
| MMLU-Redux (5,700) | −0.07 / +0.12 pp | includes 0 | 0.30 / 0.41 |
| bpb (48 docs) | −0.00004 b/B | includes 0 | — |
| LAMBADA/HellaSwag/ARC/PIQA (loglikelihood, full sets) | −0.07 pp avg | [−0.22, +0.09] | 0.31 / 0.20 / 0.57 |

Qwen3-14B repeats it (GPQA sampled −0.51, HumanEval executed −0.61, GPQA LL
+1.01 — the two rules disagree in sign on the same items). There is **no
sampling-vs-likelihood asymmetry**: both rules are flat. Mechanistically the
injector changes 12/164 HumanEval and 71/5700 MMLU completions token-wise at
fixed seed (a pure seed change moves 39 and 171) yet changes **zero verdicts**
— it perturbs the trajectory without steering it, and does not re-rank the next
token. The mechanism premise itself *does* reproduce (self-derived alignment
0.217/0.198 at L1 vs shuffled 0.074/0.066 and random 0.066/0.077; published
0.312/0.137).

**Stated fairly:** this is our replication on our harness, and every diverging
detail between our setup and their EvalScope pipeline is a candidate cause
(layer IDs, λ, N, prompt templates, extraction rules, untied-embedding
handling). We report our measured detection floors alongside, because a
1,000-item subsample of ours returned +0.50/+0.10/+0.40 pp — the "consistent
with the paper" pattern — which **vanished at full n**. We therefore claim
only: *at detectable resolution, on these benchmarks and both protocols, NGM
produces no gain in our hands.*
- **"Frozen Memory Is Not Enough: Rethinking External Memory as Extraction"**
  (arXiv:2608.17050, Aug 2026): splits the space into non-parametric retrieval,
  parametric adaptation, and Engram-style hashed memory. Effectively the
  related-work map for this area; our position (frozen host, external byte
  corpus, output-space admission, verbatim copy) is a column it does not have.

**The distinction that holds.** All of the above except NGM require owning (or
continuing) a training run, or a model that already has a native n-gram table.
They are unavailable to anyone deploying someone else's weights, and a trained
table is frozen at pretraining time — today's documents can only enter by a
non-parametric route. Our channel reads a model we cannot touch.

**Possible synthesis to test, not assert:** their work shows in-model memory
succeeding *when trained in*; our negative results close the middle (probes,
residual edits, context insertion all fail post hoc). Together: memory must be
*either* trained-in *or* admitted at the output. Stated as a hypothesis about
the literature, since NGM may already be a counter-example — check it first.

## 4. What this programme actually reports

These are observations we do not find in the literature above. Each is
receipted, and each could be wrong — which is the point of receipting them.

1. **Interpolated distributions do not generate faithful text, and the reason
   is measurable.** Mixing lengthened divergence-free runs 2.8–8× but reproduced
   a 120-byte continuation 0 of 108 times: per-step consistency of 0.86–0.95
   raised to ~30 steps gives 0.9³⁰ ≈ 4 %. Soft mixture is capped by the product
   of per-step reliabilities; only a *hard* constraint (masking inconsistent
   tokens out) drops the per-step failure rate to zero. To our knowledge no
   prior interpolation work reports this, because the prior work measures
   perplexity rather than generated text.
2. **The failure localises at the tokenizer.** With byte-level retrieval and
   token-level sampling, the byte-consistent token sat at vocabulary rank
   15–9,202 (outside the host top-8) in 12 of 18 first-divergence cases, and
   one divergent token puts the text outside index support permanently (0 of
   ~610 post-divergence steps ever returned to depth 1024). Widening the
   candidate list does not fix it: fidelity peaks at k = 64 and declines as
   renormalisation divides λ among more consistent tokens.
3. **Regime structure, and one failed switch.** The gate's confidence is *not* a
   verbatim-support detector: at λ ≥ ½ it fires on a third of short-support
   bytes and every archive arm is then judged worse than the host. The working
   switch is structural — λ ≥ ½ **and** rung depth 1024 **and** verified LCP
   ≥ 16. A learned 2–3-feature detector of the same thing committed a
   byte-identical set to the structural rule: it relearned depth and LCP from
   data, buying nothing.
4. **Copy is truth even where the judges object.** Every committed byte was
   verbatim-true (1,188/1,188; 864/864; 34,425/34,425 in three separate lanes),
   and a systematic share of blind-judge losses were *form* objections to true
   text — several of them artifacts of cutting continuations mid-word at a byte
   cap. Truth and judged fluency are different axes, and the archive supplies
   the first.
5. **What the mixture is worth, measured in the regime where it should matter
   least and most.** Averaged over a fixed-architecture ladder: lift falls
   −2.840 pp per decade of parameters on Pile and −1.783 pp per decade on
   post-cutoff text, i.e. the gain tracks *what the host has not absorbed*, not
   model size. 450M with the archive beats 2.7B without it.
6. **Contamination is measurable, and it was suppressing our numbers.** With a
   corpus published after every host's release date, lift roughly doubles at
   1/600th the archive size; a size-matched Pile archive lifts the same text by
   0.6–0.84 %. Decomposed: ~15 pp at matched size is corpus-domain match, ~20 pp
   is self-match.
7. **Only the output distribution is an interface.** Hidden-state probes,
   residual edits, per-candidate trust, and context insertion were each measured
   and each closed (context insertion: C−A = −0.019 bits/token [−0.069, +0.035],
   i.e. the host does not exploit verbatim relevant text placed in its own
   context). The archive cannot be re-encoded; it can only be admitted at the
   last step before bytes.

## 5. How to state it

Not: *we propose a gated suffix-index retrieval mechanism*. That would be
wrong on precedence and uninteresting.

Instead: *we characterise what happens when a suffix-indexed corpus model is
interpolated with a frozen neural model and then used to generate text — and
the characterisation is not what the perplexity literature predicts.* The
mechanism is prior art; the behaviour is not. The contribution is the
measurement, its mechanism, and the minimal fix.

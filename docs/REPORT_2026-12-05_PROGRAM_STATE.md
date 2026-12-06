# Program state and experimental direction — report as of 2026-12-05

*Status snapshot of the Emending programme: what is measured, what is running,
what is queued. Companion to `README.md` (the short version) and the
`RESULT_*.md` documents (the evidence).*

---

## The core setup

A frozen language model — **host**, weights untouched — tries to predict the
next byte. Separately, a huge read-only text collection — the **archive** — is
indexed for suffix lookup. At every position the archive is asked: *have you
seen this exact context before, and if so, what byte came next?* Its answer is
a probability distribution, mixed into the host's output by a tiny learned
**gate** (4 weights, fitted on calibration text, never touching the host's
weights):

```
p' = p_host + λ · (q_archive − p_host)
```

Everything we measure is a comparison between arms that differ in exactly one
thing — archive on/off, corpus identity, host size — always on frozen hosts,
always with the same scoring path, always paired per item.

| part | what it is |
|---|---|
| archives | byte-exact containers (Pile 100 GB prefix; fresh post-cutoff 152 MB corpus; control corpora), queried by the sealed `xsa` suffix machine at ~3,500 q/s |
| hosts | 9 so far: Olmicro 275M→2.7B ladder, OLMo-2 1B/7B/13B, Olmo-3-7B, Qwen3-8B, GDN-2, Falcon-H1, GLA — plus the 35B MoE (methods-only) |
| gate | 4 features, fitted on 1,155 cal docs, transferred unrefitted elsewhere |
| scoring | per-byte log-likelihood, bf16, GPU only; integrity receipts in every artifact (determinism, path-equivalence, shas) |
| generation | the shipped `emend_gen` processor: one archive call per byte, structural switch, bit-identical when disabled |
| judging | two API judges (DeepSeek, GLM) for text quality, never as hosts |
| evaluation split | document-disjoint cal/test (1,155 / 1,200), never re-split; v2 post-cutoff corpus provenance-verified |

---

## Catalog of experiments

### Pillar 1 — Compression (does it save bits?)

- **Olmicro ladder** — the headline: 35.7% average lift across 275M→2.7B, all
  sizes verified against library logits.
- **postcut-ladder / postcut-hosts** — post-cutoff text: lift *doubles*
  (34.8% at 2.7B) on provably-unseen text; out-of-index retention 44–68%.
- **sizecurve / gatesize** — growth convex; coverage saturates at 18 MB (93% of
  the 72 MB value); gate transfers across corpora unrefitted.
- **recall** — the value decomposition: **+46% specific supply** (string
  witnessed in archive), +17% domain, +0.1% foreign.
- **tailshape** — savings concentrated per event (Gini 0.8) but uniform across
  documents; depth-32 carries ~60% of the value.
- **olmoladder / olmicheck** — the capability law:
  **lift = 28.44 + 7.61 · frozen_bpb, R² 0.9998**; within-run checkpoint choice
  is a confound of the same order as 10× size.

### Pillar 2 — Decisions (does it change what the model chooses?)

- **gentest** — argmax flips 6–10%, net-right 2:1, top-1 +1–2 pp.
- **tasklift2** *(running)* — does it move *task* accuracy (LAMBADA, MMLU),
  with the witnessed×wrong 2×2 split. **The last open pillar.**

### Pillar 3 — Generation (does it produce faithful text?)

- **charbyte → tokfix** — the failure found and fixed: naive generation breaks
  byte-consistency; vocabulary masking fixes it (fidelity 1.000).
- **confsamp / genpath / offswitch** — the regime settled: silent by default;
  commit hard only on verified verbatim support (λ≥½ ∧ depth 1024 ∧ LCP≥16).
  All committed bytes verbatim-true (1,188/1,188).
- **ctxfeed** — context route closed; self-indexing poison measured (3:1 loop
  tail). Rule: index the prompt, never your own output.
- **fluencysrc / seamfix / freshgen / oogen** — judged quality 0.94/0.90;
  losses are form (seams), not truth; out-of-index copy wins blind where it
  commits; the mask is contraindicated out-of-index.
- **ctxnovel** — the session archive is a second, *non-overlapping* scope:
  −61% of host bits at depth-novel identifier positions; no distance decay.

### Pillar 4 — External validity (are the numbers real or leakage?)

- **freshcorpus v1+v2** — post-cutoff corpus built and independently verified
  (residual junk 0.35%, earliest timestamp after the host cutoff).
- **pile-matched control** — a size-matched Pile control buys only ~0.8%;
  ~15 pp of the lift gap is domain match, ~20 pp self-match. Published in-Pile
  numbers are lower bounds.
- **nfan** — 16-byte witness agreement is the better support signal, but
  depth-1024 is the cheap proxy that ships.

### Pillar 5 — Interfaces (why the output, not the internals?)

- **nginject / whitengate / olmarm** — internal injection measured shut at
  **six points across two families**: external content sits at shuffled-control
  alignment after whitening; the hidden-state cone (the mechanism) *weakens*
  with scale (Spearman −0.70), falsifying both pre-registered priors.
- **vocabgate / memprobe** — vocabulary-basis and residual-edit routes closed;
  the rung ladder is a pointer ladder (interval width 1 at depth ≥32).
- **ngpower / ngmatch** — the competitor's claims measured null on its own
  benchmarks at full power (HumanEval: 0 discordant verdicts at n=164).

### Methods findings (publishable on their own)

- accelerate's two-card dispatch silently zeroes MoE logits; only a
  probability-normalisation invariant catches it.
- Padding is bit-neutral at the logits (0.0 over 325 × 248,320) — correcting our
  own earlier router-id claim, on the record.

---

## Planned / queued

| experiment | status | what it would add |
|---|---|---|
| tasklift2 archive arm | running | the task-pillar verdict |
| redundant-but-correcting cell | queued, cheap | host half-knows, archive exact — the deployment-relevant stratum |
| FIM code completion | offered | the honest code-domain test (substitutes for deferred HumanEval) |
| thinking-model host | queued | the one experiment that could reopen the closed context route |
| receipt-manifest in git | awaiting operator | evidence verifiability from the repo |
| beyond-100 GB size curve | blocked on operator indexes | the scaling upper end |
| HumanEval (executed) | deferred | only if a task signal appears in tasklift2 |
| terminal-bench | gated | same condition, at 10× cost |

---

## The perspective, in one line each

- **Two kinds of knowledge that don't blend.** Weights generalize (smooth,
  lossy); corpora cite (exact, silent outside themselves). Combination is
  *arbitration*, not averaging. Emending = correcting the text on the page,
  never the author's head.
- **The output distribution is the only doorway that accepts external
  content** — every internal route measured shut, with the mechanism attached.
- **Lift is a function of capability, not size**: `28.44 + 7.61·frozen_bpb`.
- **Most of the value is exact supply**: +46% where witnessed, +0.1% foreign.
  The archive is a citation, not a belief.
- **Generation is a solved regime problem**: silent by default, commit only on
  verbatim support — every committed byte true.
- **Contamination is overlap, not taint**: overlap reduces the *marginal*
  value by construction; keep the word for evaluation defects only.

The honest summary: five pillars, four closed with measurements, one
(decisions-at-task-level) in flight, and every closure has a mechanism —
not just "didn't work," but *why*.

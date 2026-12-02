# PAPER CORE — archive-conditioned compression

**Status:** nucleating document. Every number below is measured, receipted, and traceable to
a lane directory under `/mnt/nvme2n1/erikg/emend/`. Numbers earlier superseded are marked.
Nothing here is projected.

---

## 1. Claim

A **frozen** language model, given per-position access to a large suffix-indexed corpus and a
**tiny learned reliability gate**, compresses its own domain better — and the substitute for
model scale is measurable as a scaling law.

> **450M parameters with a 100 GB archive compress better than 2.7B parameters without it**
> (0.7287 vs 0.7389 bits/byte), same architecture, same recipe, same text.

No host weight is trained. No prompt, no context window, no fine-tuning. The archive is
queried per position and mixed into the model's **output distribution**.

## 2. Mechanism

```
λ_t   = σ(w · f_t + b)                       4 parameters (or 64 features)
p′(x) = (1 − λ_t) · p_host(x) + λ_t · q_archive(x)
```

`q_archive` is the empirical conditional of the corpus given the exact preceding context,
read from a suffix array. `f_t` is a small set of archive statistics (class confidence,
context length, class width — or the 64-feature rung).

**Why it works.** `q` is not an approximation: where the corpus repeats a context it is the
exact empirical conditional, so the gate arbitrages between two *different kinds* of error —
statistical generalisation and exact recall. In the ideal-router limit the achieved cost is
the pointwise minimum over the two predictors, which no single model can reach.

**The state is carried, not recomputed.** Consultation advances by `extend(node, b)` and
backs off by `relax` — O(1) per byte. The state is a stack of suffix-array intervals whose
size grows with the **corpus**, not with the sequence. `state_{t+1} = descend(state_t, x_t)`.

## 3. Results

### 3.1 The archive never fails to pay (six hosts, five memory classes)

| host | class | frozen → gated (bits/byte) | relative |
|---|---|---|---|
| Falcon-H1-7B | hybrid attn + Mamba2 | 0.644 → 0.588 | 8.7 % |
| Qwen3.5-2B (2026) | hybrid 18 linear + 6 full | 0.793 → 0.702 | 11.5 % |
| Qwen3-8B | full attention | 0.706 → 0.608 | 13.9 % |
| GLA-1.3B | linear attention, fixed state | 0.892 → 0.745 | 16.5 % |
| GDN-2 1.3B | **gated delta rule, straight** | 0.996 → 0.755 | 24.2 % |
| OLMo-2-1B *(corrected head)* | full attention | 0.956 → 0.742 | 30.7 % |

⚠️ OLMo's originally reported 1.513 → 1.003 was **wrong**: the scoring path omitted the
final RMSNorm. Published lift was 2.35× the true one; corrected above, confirmed
independently by three lanes. Any archived OLMo number predating this note must be restated.

### 3.2 Nucleating result — a scaling law (Olmicro, architecture held fixed)

Five fully open Ai2 **Olmicro** base models, one architecture (80 % GDN / 20 % attention,
**no positional encodings**), one recipe:

| size | frozen | `gate64` | rel. lift | abs. lift [95 % CI] |
|---|---|---|---|---|
| 275M | 0.9384 | **0.7668** | **18.28 %** | −0.1715 [−0.2231, −0.1312] |
| 450M | 0.8832 | 0.7287 | 17.49 % | −0.1545 [−0.2044, −0.1168] |
| 810M | 0.8294 | 0.6910 | 16.68 % | −0.1384 [−0.1866, −0.1023] |
| 1.4B | 0.7816 | 0.6563 | 16.03 % | −0.1253 [−0.1707, −0.0909] |
| 2.7B | 0.7389 | 0.6245 | 15.48 % | −0.1144 [−0.1562, −0.0820] |

**Lift falls: −2.840 pp per decade of parameters** (SE 0.191, R² 0.987); bootstrapped over
documents −2.904 [−3.472, −2.400]. Absolute lift falls +0.0577 bpb/decade (R² 0.983).

**Currency warning.** The frozen curve is linear in log₁₀(params) at ≈0.20 bpb/decade, so a
*nearly constant percentage* is a *shrinking* parameter-equivalent — **≈7× at 275M, ≈3.7× at
2.7B**, and larger in compute (pretraining tokens ran 423 B → 5.07 T across the ladder). The
archive substitutes for the most compute where models are cheapest.

**The lift is a capability curve, not a size curve.** Intermediate 1.4B checkpoints lift
*more* than the final one: **17.22 % → 16.26 % → 16.03 %**. Parameters and tokens are two
routes to the same quantity: how much the host still does not know. This is the unifying
explanation for §3.1 across architectures.

### 3.3 Archive size dominates, and dominates corpus match

* Archive size, same evaluation documents: lift ≈**4×** from 1 GB → 100 GB (OLMo
  0.282 → 0.392; GLA 0.091 → 0.194), **still climbing** at 100 GB. A pre-registered
  prediction that a fixed-state host's lift would rise while a transformer's flattened
  **failed**; the two memory classes are indistinguishable (−0.0029 [−0.0455, +0.0368]).
* **Size beats match:** a **100 GB foreign** index (the Pile) against held-out Common Pile
  documents gives **+0.2540** versus **+0.2080** for a **1 GB matched** index — **+0.0459
  [+0.0315, +0.0625]**, +22 %.
* The containment profile is **inverted**: documents sharing *least* with the index gain
  *most* (+0.357 at 5–20 % containment vs +0.248 at 50–80 %). The effect is structure, not
  archival overlap. Only **3 of 256** documents were genuine same-document copies
  (≥0.975), excluded.

### 3.4 The gate saturates low

Feature ladders 4 / 24 / 64 / 256 / 512 on three hosts: productive features saturate at
**64–256**; 512 overfits (194 tok/param). The **value** of those features differs ~8× with
host strength (0.052 bpb on OLMo-2-1B vs 0.006 on Qwen3.5-2B). The 4-scalar gate captures
most of the effect everywhere.

## 4. Negative results (all measured; these carry the paper's credibility)

| route | outcome |
|---|---|
| **Residual block**, converged, rank 8→512, gate's own features as input | captures **63 %** of the gate's lift and flattens; 529 k params lose to 4 scalars by **+0.190 bpb** [0.112, 0.271]. Fair training was worth 32 % of the gap → the rest is **form**: a residual edit must pass through a frozen decoder |
| **Hidden-state probe** driving λ | +0.014 worse than the gate (Qwen3-8B), +0.021 (OLMo), +0.001 (GLA, CI ∋ 0). Fails as regularisation, not for want of capacity |
| **Per-candidate bilinear trust** | +0.004 … +0.024 worse at every rank |
| **Copy channel, unverified** | 1-byte dominance copy is wrong **7.29 %** of the time; gains **0.0000 bpb** at its best calibrated operating point |
| **Copy channel, verified (LCP)** | break rate 1.7 % at 16 B, cost 0.0265 bits/copied byte — and only **+0.0022 bpb** over the gate. Real but redundant |
| **Depth interpolation** | worth **2.28 bpb** on the raw archive arm, **+0.001** once the gate is present (CI ∋ 0) |
| **Temperature / shaping** | gains −0.00004 … −0.0010 bpb on three hosts |

**The pattern, and it is the paper's sharpest secondary claim:** every refinement of the
*archive side* is subsumed by λ. The four-parameter mixture is not an approximation of the
right object; it is the right object, and the refinements are other routes to information it
already extracts.

## 5. Threats to validity

1. **The evaluated text is inside the index** for §3.1–3.2 and most of §3.4 — a
   codec-with-archive measurement, not a claim about unseen text. §3.3's out-of-index arm is
   the counterweight: 62 % of the in-index lift survives on documents the index never saw.
2. **Host exposure is unverified everywhere.** Every host was probably pretrained on both
   corpora. No result here survives as a *knowledge* claim until it is repeated on text
   published after each model's cutoff.
3. **Estimator differences.** Out-of-index measurement requires `xsa branches --cross-doc`
   (position-addressed `consult` refuses out-of-text windows). Boundary-crossing rows are a
   different estimator; **only within-experiment contrasts are interpreted** for those arms.
4. **Small test sets.** 128 documents, 523 k bytes per arm; single seed, single split, single
   probe site where applicable. CIs are document-paired bootstraps.
5. **Seven implementation defects were found and fixed by measurement**, not review: an
   inverted contrast sign; mismatched denominators; a copy arm whose `np.where` made a false
   claim look measured; teacher-forced token features; a tokenizer criterion that rejected a
   lane over an unscored byte; an unnormalised distribution family that fits to negative
   bits/byte; and the missing final RMSNorm. Two more were transport-level: `branches --jsonl`
   emits children by descending count (prefix arithmetic was wrong by 24 M rows), and
   boundary-aware `branches` panics at depth 1024 (`src/branches.inc.rs:499`).
6. **A build was killed** on instruction; the near-duplicate-filtered 10.5 GB slab is on disk
   with hashes and a priced build command (`domainswap/HANDOFF-INDEX.md`) for whoever owns
   indexing.

## 6. Related work to position against

* **Dictionary codecs** (zstd with a raw-content dictionary): on the same bytes,
  zstd-3 + the full 100 GB archive costs **3.2116** bits/byte per document framing, versus
  1.4186 for the gated byte host. Per-byte index *addressing* beats best same-archive
  dictionary borrowing by ~1.79 bpb.
* **Classical LLM compression** (Delétang et al., arXiv:2309.10668, enwik9 raw): gzip 2.584,
  LZMA2 1.840, Chinchilla-1B 0.904, Chinchilla-7B 0.816, Llama-2-7B 0.712, Chinchilla-70B
  0.664 bits/byte. Our OLMo-2-1B frozen on enwik9 raw is **1.7893** [1.7393, 1.8417] — between
  LZMA2 and Chinchilla-1B. **Our hosts are not frontier models**; the claim is about the
  archive's marginal effect, not absolute state of the art.
* **N-gram interpolation** (Jelinek-Mercer, Witten-Bell, Kneser-Ney): our backoff ladder is
  hard backoff over suffix-array intervals; interpolation is the known-stronger option *on
  the archive side*, and §4 shows the gate already captures what it would add.
* **RAG / ICL**: different object. No context tokens are consumed; the archive is consulted
  per position and mixed into the output distribution.

## 7. Open work, in priority order

1. **Post-cutoff text.** Repeat the ladder on documents published after each host's release.
   Until then no result is a knowledge claim. This is the single most important experiment.
2. **Generation quality.** Bits/byte is not text. The LCP-futures channel produced verified
   120/120-byte continuations on verbatim prompts; what has not been measured is whether
   archive-conditioned *sampling* produces better text.
3. **Near-match (wildcard) kernels.** The only untried idea that *adds* support rather than
   re-weighting it: at depth 1024 the index answers 6.8 % of positions on Pile (0.5 % on
   Common Pile). Mismatch-tolerant matching creates a distribution where there was none.
4. **Incremental index update**, so a corpus can be amended without a monolithic rebuild.
5. **Serving packaging** — carried node + top-k trie walk inside a `LogitsProcessor`-style
   processor, so any HF model gains the archive in ~30 lines.

## 8. Artefact inventory

| what | where |
|---|---|
| shared harness (node carry-forward, futures/LCP, gate, asserted scoring) | `/mnt/nvme2n1/erikg/emend/core/` — `emend_core.py`, README, 35 tests, `READY` |
| Olmicro ladder | `.../olmicro/` — receipt, per-size arms, consult rows |
| six-host results | `.../hosts/{olmo1b,qwen7b,fla_gdn,hybrid7b}/`, `.../qwen35/`, `.../gdn2/` |
| archive-size curve | `.../sizecurve/` |
| size-vs-match (cross-index) | `.../crossindex/` |
| out-of-index domain swap | `.../domainswap/` (+ `HANDOFF-INDEX.md`) |
| gate ladders | `.../gate512_{olmo,qwen,qwen35}/`, `shape*/` |
| block/rank negatives | `.../block_fair/`, `rank128/`, `rank512/`, `rank32_2x/` |
| futures / LCP copy | `.../futures/` |
| depth interpolation | `.../depthmix/` |
| enwik9 baseline | `.../enwik9/` |
| protocol & contract | `experiments/.../suffix_attention/{PROTOCOL-SAL5,SAL6,SAL7}.md`, `EMENDMENT_CONTRACT.md` |
| results & notes | `docs/{EMENDMENT_ARC,RESULT_SAL5,RESULT_SAL7_WAVE1,RESULT_OLMICRO_SCALING,NOTE_SUFFIX_STACK_STRING_KERNEL,NOTE_ARCHIVE_FUTURES}.md` |

**Discipline that produced these numbers**, and must survive into the paper: calibration-only
selection with test opened once; reproduction of a sibling's published value to 1e-5 before
adding anything; identity-at-init measured rather than assumed; frozen `state_dict` sha
before and after; hard assertions instead of printed diagnostics; and every table carrying
its population label.

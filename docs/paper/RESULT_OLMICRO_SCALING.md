# RESULT — the Olmicro ladder: a scaling law for archive-conditioned compression

Ai2's **Olmicro** is five fully open base models (275M / 450M / 810M / 1.4B / 2.7B) sharing
one architecture and one training recipe. That makes it the first host family in which the
archive's effect can be measured with **architecture held fixed**, which every earlier
comparison in this programme could not do.

## Result

Frozen host, plus a **4-scalar** and a **64-feature** logistic reliability gate mixing in a
per-position distribution from a **100 GB Pile suffix index**. Identical roles
(`salt olmicro-v1:`, SAL-5's document-disjoint 512/128/128), identical consultation ladder,
**TEST opened once per size**.

| size | params | frozen bpb | `gate4` | `gate64` | rel. lift | abs. lift [95 % CI] | tok/s | peak VRAM |
|---|---|---|---|---|---|---|---|---|
| 275M | 275,493,760 | 0.938361 | 0.778845 | **0.766830** | **18.28 %** | −0.171531 [−0.223074, −0.131154] | 95,968 | 7.22 GB |
| 450M | 454,166,976 | 0.883150 | 0.739414 | **0.728677** | 17.49 % | −0.154473 [−0.204370, −0.116795] | 79,789 | 2.61 GB |
| 810M | 810,354,816 | 0.829377 | 0.700700 | **0.691023** | 16.68 % | −0.138353 [−0.186645, −0.102327] | 52,718 | 2.47 GB |
| 1.4B | 1,422,110,720 | 0.781633 | 0.665062 | **0.656336** | 16.03 % | −0.125297 [−0.170660, −0.090901] | 31,352 | 3.77 GB |
| 2.7B | 2,688,613,632 | 0.738938 | 0.632409 | **0.624538** | **15.48 %** | −0.114400 [−0.156174, −0.082026] | 16,645 | 6.24 GB |

**Scope label:** in-container Pile; host exposure to the corpus is likely and unverified.

## The law

* Relative lift **falls** with size: OLS on log₁₀(params) = **−2.840 pp/decade** (SE 0.191,
  R² 0.987). Bootstrapped over the 128 paired test documents: −2.904 pp/decade
  [−3.472, −2.400]. Endpoint difference 2.7B − 275M = −2.856 pp [−3.397, −2.369].
* Absolute lift in **bits/byte** falls linearly per decade: +0.0577 bpb/decade (R² 0.983).
* The 4-scalar gate gives the same slope (−2.626 pp/decade), so the direction is not a
  property of the wide rung.

## Why the percentage is the wrong currency

Because the frozen curve is **linear in log₁₀(params)** at ~0.20 bpb per decade, a
*nearly constant percentage* converts to a *shrinking* parameter-equivalent. Converting the
archive's lift into "how many times larger a frozen model would I need":

| host | equivalent frozen size | multiplier |
|---|---|---|
| 275M | ≈ 2.0 B | **≈ 7×** |
| 450M | ≈ 2.8 B | ≈ 6× |
| 810M | ≈ 4.0 B | ≈ 5× |
| 1.4B | ≈ 6.0 B | ≈ 4.3× |
| 2.7B | ≈ 10 B | **≈ 3.7×** |

Since compute scales worse than parameters (pretraining tokens ran 423 B → 5.07 T across
this ladder), the compute-equivalent multiplier is larger than the parameter one — several
times at the small end. **The archive substitutes for the most compute where models are
cheapest.**

## The headline that needs no percentage

> **450M with the archive (0.7287) beats 2.7B without it (0.7389).**
> 275M with the archive (0.7668) beats 1.4B without it (0.7816).

Roughly **6× parameter efficiency**, same architecture, same recipe, same evaluation text.

## The lift is a capability curve, not a size curve

Two intermediate checkpoints of the 1.4B model, scored identically: **early 17.22 %, late
16.26 %, final 16.03 %.** An under-trained host benefits like a smaller one. Parameters and
pretraining tokens are two routes to the same quantity — **how much the host still does not
know** — and the curve reads the same along both axes. This is the unifying explanation for
why lift fell monotonically across six heterogeneous hosts and was largest on the
fixed-state models.

## Architecture, verified rather than assumed

Resolved from the HF collection API (not guessed); all five `apache-2.0`, all `gated:false`.
Measured: **4:1 GDN : attention at every size**, `rope_theta: null`, no rotary module, and
**logits bit-identical under shifted and reversed `position_ids` (difference exactly 0)** —
these models have no positional prior at all. The §1.4 byte-completeness preflight passes on
all five, which share an identical byte-level BPE tokenizer.

The position-free property makes one previously speculative prediction testable: a
content-addressed archive may align unusually well with a host that has no positional prior.
Olmicro is the only family where that question has a clean answer.

## What is *not* settled here

The evaluation text is inside the index. That is a codec-with-archive measurement. The
related out-of-index measurement (a **1 GB matched** index vs a **100 GB foreign** index on
held-out Common Pile text, near-duplicate audited) found **size beats match by
+0.046 bpb [+0.031, +0.062]** with an *inverted* containment profile — the least-overlapping
documents gained most, +0.357 vs +0.248 — and only **3 of 256** documents were genuine
same-document copies (containment ≥ 0.975), excluded. See the `crossindex` receipt.

Both results still carry the same unresolved confound: **every host was probably pretrained
on both corpora.** Settling that needs text published after each model's cutoff.

## Artefacts

Lane: `/mnt/nvme2n1/erikg/emend/olmicro/` — `RECEIPT.md`, per-size arms, per-size calibration
and test JSON, consultation row streams, `logs/`. Shared harness:
`/mnt/nvme2n1/erikg/emend/core/` (`emend_core.py`, README, tests, `READY`).

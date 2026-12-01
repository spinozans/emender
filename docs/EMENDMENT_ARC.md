# Archive-conditioned compression: the current arc

**A short, shareable summary. Numbers are measured, scope labels are not decoration, and the
mistakes are listed on purpose.**

## The question

Can an **external archive** — a 100 GB suffix-indexed corpus — make a **frozen** language model
compress text better, in bits per original byte, and if so by how much and through what mechanism?

The framing that matters: this is not retrieval-augmented generation. There is no context window
and no prompt. At every position the archive is queried for *what has followed this exact context
before*, and a small gate decides how far to believe it.

## The mechanism, in one line

```
λ = σ(w · [confidence, log1p(context length), log1p(class width)] + b)
p′(byte) = (1 − λ) · p_host(byte) + λ · p_archive(byte)
```

**Four parameters.** The host's weights are frozen and its hash is unchanged before and after. The
index is a suffix-array container over 100 GB of the Pile. Everything else in this programme is
either a check on that line or an attempt to improve it.

## What we measured

Test bits per byte, held-out documents, paired bootstrap over documents, two seeds where seeds
exist:

| host | architecture | host alone | with the 4-parameter gate | relative gain |
|---|---|---|---|---|
| Falcon-H1-7B | hybrid attention + Mamba2 | 0.644 | **0.588** | 8.7 % |
| Qwen3-8B | full attention | 0.706 | **0.608** | 13.9 % |
| GLA-1.3B | linear attention, **fixed-size state** | 0.892 | **0.745** | 16.5 % |
| OLMo-2-1B | full attention | 0.941 | **0.742** | 21.1 % |

Four hosts, three memory classes, one protocol. **The lift is real on all of them, and it shrinks
monotonically as the host improves** — the archive is worth most exactly where the model is
weakest. The gain concentrates in the host's most uncertain positions (top surprisal decile), by
design and by measurement.

**Scope, stated plainly:** the evaluated text is *inside* the index. This is a codec-with-archive
measurement — the same sense in which a dictionary codec's dictionary is part of the codec — and
not yet a claim about text the archive has never seen. A cross-corpus test is designed and not yet
run.

## What is settled (measured, then closed)

* **Calibration is the mechanism.** Four scalars capture essentially all of it. Consultation *alone*
  is worth 0.27 bits/byte to a 3.9 bpb host; the same consultation through the gate is worth 2.45.
  The pair is the mechanism, not either half.
* **Reshaping the archived distribution does not help.** Temperature was the obvious guess — raw
  suffix counts are over-dispersed, so sharpening them should help. Measured on three hosts: β
  lands at 1.00–1.08 and buys −0.00004 to −0.0010 bits/byte. One of three CIs includes zero. Dead.
* **A copy channel is not free.** Copying the archive's single dominant continuation looks like a
  large win (1.42 → 1.16 bpb) until the copy is priced: it is wrong **7.29 %** of the time, and at
  the best calibrated operating point it gains **exactly 0.0000 bits/byte**. Reliability and
  headroom are driven by the same feature and run in opposite directions, so no threshold separates
  them.
* **More features beat more form.** Twenty extra scalars in the same gate buy 0.049 bpb; reshaping
  the distribution buys 0.001. The gate was feature-starved, not form-limited.

## What is open

* **The hidden state driving the gate.** Instead of a gate reading hand features, probe the frozen
  residual: `λ_t = σ(w·f_t + W_h·h_t + b)`. The lift lives in the host's uncertainty and `h` *is*
  that uncertainty. Running now on three hosts.
* **Per-candidate trust** rather than one weight per position — the host reading the archive's
  candidate set and deciding trust per candidate. This is cross-attention restricted to what the
  archive actually offers.
* **Inserted residual blocks** (a "frozen host amendment"): a block that is identity at
  initialisation, routed around the host, reading the archive. Every variant tried loses to the
  4-parameter gate — but every one of them was also under-trained and under-featured, so the
  honest status is **unresolved**, and a fair run (convergence, matched tokens per parameter, rank
  sweep) is in flight.
* **Archive size.** Every number above uses one 100 GB index. The curve of lift versus archive size
  has never been measured, and it is where a falsifiable prediction lives: if an archive is external
  memory, a fixed-state host's lift should keep rising with size while a transformer's flattens.

## The second wave: what the archive is worth, and where it must be written

**Lift grows with the archive.** The same evaluation documents scored against 1 GB, 10 GB and
100 GB Pile prefixes: the lift scales roughly **4x** from 1 GB to 100 GB (OLMo-2-1B 0.282 -> 0.392
bits/byte; GLA-1.3B 0.091 -> 0.194) and is still climbing at 100 GB. A pre-registered prediction
that a fixed-state host's lift would rise while a transformer's flattened **failed**: the two
memory classes are statistically indistinguishable (difference -0.003 [-0.046, +0.037] on the
same documents). The replacement statement is stronger: *compression comes from archive size,
not from the host's memory architecture.*

**Six hosts, five memory classes, two released in 2026.** Relative lift: Falcon-H1-7B 8.7 %,
`Qwen/Qwen3.5-2B` (hybrid, 18 linear-attention + 6 full-attention layers, 2026) 10.3-11.5 %,
Qwen3-8B 13.9 %, GLA-1.3B (fixed-state linear) 16.5 %, a straight **GDN-2 1.3B** 24.2 %,
OLMo-2-1B 30.7 %. In every case zero host parameters train and the `state_dict` hash is unchanged.

**The archive must be written to the output, not to the model's internals.** Three independent
attempts, all fitted on calibration data, all better in-sample, all worse out of sample:

| route | outcome |
|---|---|
| residual block, converged, rank 8 -> 512 | captures **63 %** of the gate's lift and flattens; 529 k parameters lose to 4 scalars by +0.190 [0.112, 0.271] |
| hidden-state probe driving the gate | +0.014 worse than the gate on Qwen3-8B, +0.021 on OLMo, +0.001 on GLA |
| per-candidate trust (bilinear) | +0.004 to +0.024 worse, at every rank |

The reason is measured, not argued: with 128 calibration documents, every high-dimensional read
memorises them, while a convex regularised logistic fit at the same tokens-per-parameter does
not - its calibration-to-test gap *shrinks* with capacity. And fair training of the block was
worth 32 % of the gap, so the remainder is **form**: a residual edit must pass through a frozen
decoder, while a logit-level mixture does not.

**A ~64-feature gate is near-optimal on every host tried.** Feature ladders 4 / 24 / 64 / 256 / 512
on a weak host and a strong host: both are flat by 64 productive features, but the *value* of
those features differs eightfold (0.052 bpb on OLMo-2-1B, 0.006 on Qwen3.5-2B). Size the gate once;
the gain it yields depends on the host.

**The archive is a recurrent state, not a lookup.** Consultation carries forward: each new byte
costs `extend(node, b)` - a constant number of rank operations - with `relax` walking the ancestor
stack for backoff. The state is the set of suffix positions whose context matches here; it grows
with the corpus, not with the sequence, and it advances in O(1) per byte. That is the growable
external memory this line of work is about, and it is not trained at all - it is indexed.

## How the numbers are kept honest

Each of these caught something real, and each is now a gate:

* **Test opened once**, at the end, with all selection on a disjoint calibration split.
* **Reproduce a sibling's published number to 1e-5** before adding anything. Passed at 1e-7 on
  three lanes; it is why a null result can be believed.
* **Identity measured, not assumed.** A block initialised to be an identity must be *observed*
  to change nothing, because a construction can make a false claim look measured.
* **Frozen host verified** by `state_dict` hash before and after every run.

And the errors, because a collaborator should see them:

1. A contrast sign convention inverted, so improvements printed as losses.
2. Two arms scored on different denominators (48 abstaining positions) inside one table.
3. A copy arm written as `np.where(singleton, 0.0, gated)` — which *cannot* report an infinity, so
   "no infinities, therefore the copy was never wrong" was guaranteed by the code, not measured by
   it. The copy is in fact wrong 7.29 % of the time.
4. A token-host feature pooled over a token's own bytes — teacher forcing, unavailable at sampling.
5. A tokenizer criterion that rejected a lane over a byte that is never scored.
6. An unnormalised distribution family that fits to a *negative* bits/byte.
7. **Scoring path omitted the model's final RMSNorm** on one host, so that host's numbers were a
   temperature distortion of the model rather than the model. Found by a lane, corrected here:
   frozen 1.513 → 0.941, lift 0.465 → 0.199 bits/byte. The four-host ordering survived intact.

Every one of these was caught by measurement rather than review. That is the argument for measuring
before believing, which is most of what this programme is.

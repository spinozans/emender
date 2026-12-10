# Plan: a learned writer, because every hand-specified writer failed

Written after `RESULT_CONSULT.md`, before the experiment runs.

## What the failures have in common

| hand-specified interface | the rule we chose | why it failed |
|---|---|---|
| copy a string | long unique match, or >1 agreeing place | fires 0/120 on real prose |
| retrieve a passage | show the top-k passages | helps when present (noise), **hurts** when absent |
| consult a set | aggregate all matches, weight by a tuned scalar | no gain; **worse as the set grows** |

Every one of these is a **fixed policy over discovered evidence**. Two failure modes, and
the programme oscillated between them:

- **too strict** -> fires ~never (uniqueness, the 16-byte floor, instruction-literal tails)
- **too loose** -> fires always and adds noise (agreement on common phrases, wider context,
  larger matched sets)

A tuned scalar cannot fix this, because the correct behaviour is **conditional on whether
this particular corpus evidence is informative**, and that is not a function of the scalar.

## The design

Let the model learn the condition. Freeze the host; train a small writer.

```
evidence      p_arch, set size |S|, plurality share, entropy(p_arch), KL(p_arch || p_model)
vector        v = sum_t p_arch(t) * E[t]
gate          g = MLP_L(features)          # scalar in [0,1], per position
injection     h_L <- h_L + g * (W v)       # W low-rank, rank r
parameters    MLP: ~1e4;  W: d_model * r  -> total <= 1e6
training      language-modelling loss on a TRAIN split of documents, host frozen
```

Three properties this buys that no fixed rule had:

1. **Silence is learnable.** `g -> 0` whenever the evidence does not help, so the system can
   be conservative *in the right places* instead of globally.
2. **Selectivity is learnable.** Tonight's inverted dose-response says large sets are
   harmful; `|S|` and `entropy(p_arch)` are inputs, so the gate can learn to distrust them.
3. **The corpus contributes to computation**, not to the output distribution. Output mixing
   was harmful and monotone (+0.013 / +0.095 / +0.93 bpb), so the residual stream remains
   the right place — as the operator argued.

## The measurement that decides it

Not bits/byte alone — **the gate's selectivity curve**:

> Bucket positions by measured informativeness of the corpus evidence (does `p_arch` beat
> `p_model` at that position, scored by the truth). Then ask: **does the learned gate open
> where the evidence was informative?** Report the correlation, with a CI.

This is the quantity a fixed rule cannot produce and it is the whole point of learning. If
the gate is uncorrelated with informativeness, then the corpus evidence cannot be used at
this interface **and no amount of learning will help** — a strong, final negative.

## Controls, non-negotiable

| control | requirement |
|---|---|
| frozen baseline | writer disabled must be **bit-identical** to the host |
| shuffled corpus | gate trained on real corpus, evaluated with a shuffled one -> gain must vanish |
| placebo evidence | same shape, random `p_arch` -> gate must learn to stay closed |
| gate-off ablation | set `g = 0` at eval -> must equal the frozen baseline exactly |
| out-of-domain | gain must approach zero |

## Pre-registered predictions

| # | prediction | falsifier |
|---|---|---|
| P1 | a learned gate beats the frozen host on held-out bpb | no config beats the host |
| P2 | the gate is **selectively open**: gate value correlates with evidence informativeness (r > 0.2) | r indistinguishable from 0 |
| P3 | the learned writer beats the **best fixed scalar** injection | it does not |
| P4 | the shuffled-corpus gate loses the gain | gain survives shuffling |
| P5 | the gate learns to distrust large `|S|` (negative weight) | weight is positive or zero |

P2 is the one that matters. P5 is the one that tests whether tonight's inversion is being
exploited rather than merely observed.

## Honest prior

Given three hand-specified doors failed with the same wall behind them, **I expect this to
fail too** — most likely at P1, with a well-behaved but tiny gain. The reason to run it is
that it is the only configuration in which "does the corpus help generation" gets a fair
test rather than a test of my guessing.

If it fails at P2 as well, then the conclusion is not "we tried a few things" but:

> **A corpus that demonstrably improves scoring (35% of the bits) cannot be used to improve
> generation through any interface we can construct — because scoring can look at the true
> document while generation must search for a similar one, and similar is exactly what
> carries no information.**

That would be a real result and worth stating plainly.

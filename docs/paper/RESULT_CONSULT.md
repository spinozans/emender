# Three doors, one wall: what follows a common phrase is nothing in particular

Pre-registered before the run in `PLAN_CONSULT_NOT_COPY.md`. This reports the outcome,
including the prediction that came out backwards.

## The hypothesis under test

The archive had only ever been used as a **string**: copy a continuation when a long unique
match exists, else say nothing. On real prose that fired 0/120 even with the material
present. The correction: use the archive as a **distribution** — take a *short* context so
it matches in many places, aggregate what followed into a next-token distribution, and let
the corpus vote. Two output channels: the output distribution, and the residual stream.

## Result 1 — the residual stream gains nothing

Host: 10-layer 275M model, real 1/64 corpus, document-disjoint eval.

| configuration | bits/byte | vs model alone |
|---|---:|---:|
| model alone | 1.02989 | — |
| **best of the whole (layer, weight) grid** | 1.02986 | **-0.000026**, CI [-0.00069, +0.00064] |
| trained 640-parameter diagonal map | 1.02976 | -0.00013, CI vs scalar straddles 0 |
| placebo: random vote, same norm | 1.02994 | +0.00005 |
| **shuffled corpus** | 1.02948 | **-0.00041 (16x the real corpus)** |

The best cell in the entire sweep moves bits/byte by one part in 40,000, and its interval
is ~27x wider than the effect. **The shuffled corpus appears to do better than the real
one.** The control worked: there is no corpus signal in this channel.

`lambda = 0` is **bit-identical to the frozen model** (logits identical, 0 mismatching
elements), so the machinery is not at fault.

## Result 2 — output mixing is actively harmful

| mixing weight | change in bits/byte |
|---|---:|
| 0.1 | **+0.0130** [+0.0073, +0.0186] |
| 0.3 | **+0.0952** [+0.069, +0.131] |
| 1.0 | **+0.9309** [+0.741, +1.128] |

Every weight makes it worse, monotonically. Letting the corpus vote on the output is not
neutral; it destroys the model's distribution.

## Result 3 — the dose-response is INVERTED, and that is the finding

Pre-registered: gain rises with the number of matched places. Measured, bucketed by set size:

| matched set size | effect on bits/byte |
|---|---:|
| 0-2 | -0.0006 |
| 2-16 | +0.00003 |
| 16-106 | -0.0006 |
| **106+ (largest sets)** | **+0.0018, the worst** |

**The more places a context matches, the worse the corpus vote performs.** The prediction is
refuted in the direction that teaches something.

## The wall, stated once

> **A context that matches everywhere is a common phrase. What follows a common phrase is
> uninformative, so a large matched set means generic context, not good evidence. The
> informative case is the rare one — and the rare case gives a matched set of 6, or none.**

Set statistics on real text at 8 bytes of context: **34% of positions match nothing,
median set size 6**, mean 158 dominated by the degenerate cases.

This is the same wall reached from three directions:

| interface | what it demanded | result |
|---|---|---|
| **copy a string** | a long unique match | fired 0/120 on real prose |
| **retrieve a passage** | the passage contains the answer | +3.3 EM (n.s.) present, **-8.2 EM absent** |
| **consult a set** | many agreeing places | no gain, and **worse as the set grows** |

Findability and informativeness are anti-correlated. That is one wall, not three.

## Honest limits

6 evaluation documents, one 275M host, one seed, and the context-length sweep did not run
(only 8 bytes). This is a strong hint, not a burial. But three independent arms agree in
direction, and the inversion is a measurement rather than a null.

## What this leaves

Writing a **fixed aggregate** of similar contexts into the model does not work, because the
average of what follows a common phrase is the average of everything. The remaining version
is a **learned** writer: not "average the continuations", but learn what to read from the
corpus and how to write it into the stream, trained against the language objective. That is
the tiny learned gate of the original design — and it is the only route this evidence leaves
open.

# Plan: consult, do not copy

Written **before** the wave reports, so the claim cannot be reshaped around the results.

## The error this corrects

Every previous interface used the archive as a **string**: copy a continuation when a long
unique match exists, otherwise say nothing. Measured consequence on real text: the copy
path fired **0/120** on documents that were present in the store, exactly once each.
"Two places must agree" cannot be satisfied by a document stored once, and a long unique
match is rare in prose.

That result was **an interface limitation, not evidence about the corpus.** The corpus
demonstrably carries predictive signal: it saves **35% of the bits** on post-cutoff text.
Compression uses the archive as a *distribution*. Generation was only ever allowed to use
it as a *string* — its argmax, with everything else refused.

So the programme concluded "the archive cannot inform" from a test that only let it
answer "yes, these exact bytes" or "no comment".

## The hypothesis

> **A short context matches in many places; the aggregate of what followed those places is
> a better next-token distribution than the model's alone. The SET is the signal, not any
> single member of it.**

This is the operator's framing: the continuable things are not one exact suffix but **a set
of interesting regions**, and the useful object is their aggregate.

Two ways to spend that aggregate:

| arm | where the corpus writes | why |
|---|---|---|
| **A. output mixing** | the output distribution | cheap, and it is the channel compression already proved |
| **B. residual-stream injection** | the model's internal stream, at depth L | the operator's point: the corpus becomes a fourth writer alongside attention and MLP, not a replacement |

Arm B is the headline. If the corpus can influence the residual stream at a chosen depth, it
is participating in the model's computation rather than competing with its output.

## Pre-registered predictions, with falsifiers

| # | prediction | falsifier |
|---|---|---|
| P1 | output mixing lowers bits/byte where the corpus can help | no (k, lambda) beats the model on the sweep |
| P2 | the gain **rises as k shrinks**, because the matched set grows | gain flat or falling in set size |
| P3 | **shuffled corpus destroys the gain** | gain survives shuffling -> the mechanism is not the corpus, wave void |
| P4 | `lambda = 0` is **bit-identical** to the frozen model | any difference at lambda = 0 |
| P5 | residual injection beats the model at some (L, lambda) | no layer/lambda beats it while output mixing does |
| P6 | **mid-depth beats first and last layer** | monotone in depth either way |
| P7 | a **placebo vector** (same norm, random vote) gives no gain | placebo gains as much as the real vote |
| P8 | gain rises monotonically with set size and agreement | flat or non-monotone |
| P9 | out-of-domain text shows exactly zero gain | any gain where the corpus cannot help |
| P10 | positions with no matches show exactly zero gain | any gain at \|S\| = 0 |

## Why this is worth doing even if it fails

If mixing a set beats the frozen model on bits/byte **and** the shuffled control kills it,
then the corpus can be used during generation, and every "cannot inform" conclusion in this
programme is withdrawn as an artefact of the copy interface.

If it fails, the finding is equally sharp: **a corpus can beat a model at scoring and still
be unusable at generation**, which would be a real and publishable asymmetry — and it would
mean the compression result and the generation result measure genuinely different things.

Either outcome is worth the compute. The failure mode I will not accept is a gain that
survives its own shuffled-corpus control.

## Practical constraints

Real 1/64 stores and their text, document-disjoint split with a hash receipt, GPU bf16
forwards with the device printed, paired bootstrap CIs over documents, per-lane
pre-registration graded item by item.

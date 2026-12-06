# Note: the archive contains futures — sample them and play them out

## The observation

Every occurrence in an interval is a **real position in the corpus**, not a count:

```
I_d = { p_1, …, p_k }                       k real occurrences of this context
futures_i = corpus[p_i : p_i + L]           the actual continuation at each
```

Reading them costs O(1) per byte — sequential memory access, no inference. So for any
context the archive hands over a **set of real continuation strings**, not merely a
distribution over the next byte.

**We have been using its first byte and throwing the rest away.** The archive is a phrase
model; our gate treats it as a bigram.

## Deterministic extension

If all `k` futures agree for the first `L` bytes, emit `L` bytes for free — and `L` is
*verified*, being the longest common prefix of the run heads (the m14 LCP structure already
in the codebase):

> all 137 occurrences of this 1,024-byte context continue identically for 41 bytes.

This repairs the fatal flaw of the copy channel. That version copied **one byte** on a
dominance rule, was wrong **7.29 %** of the time, and had no way to notice. This version
copies until the futures **disagree**, and the disagreement is observable — so the escape is
priced *by construction* rather than hoped for:

```
gated_x   : 1-byte copy, dominance rule, unverifiable boundary, 7.29 % wrong
LCP copy  : L-byte commitment, agreement rule, boundary = the disagreement
```

The earlier result ("the copy channel is dead") is therefore about *unverified 1-byte
copying*, not about copying.

## The model's role inverts: verifier, not generator

The archive proposes `k` candidate futures; the host scores them in **one batched forward**
(`k × L` tokens — at 9 k tok/s, 8 candidates × 64 bytes is ~60 ms). No beam search, no
sampling loop, no parallel models. We already know the host's opinion of any given
continuation; nobody has asked it about a *phrase*.

Parallel rollouts are needed only when the archive has **no** futures: out-of-corpus text, or
empty intervals — exactly the regime where there is nothing to propose anyway.

## Why this is more than an optimisation

The gate is a one-byte correction. The archive can answer for **64 bytes** with internal
consistency — formatting, syntax, quotation structure, the way a citation continues. That
information appears nowhere in a 1-byte histogram and no gate feature will recover it. It is
the difference between knowing the next-letter distribution and knowing the shape of the
sentence.

## Predictions, written before the experiment

1. **The largest remaining gains are multi-byte**, concentrated at positions where the
   one-byte prediction is ambiguous but the phrase is not — next byte a coin flip while the
   following thirty bytes are locked.
2. **The lift will be largest on the most repetitive sub-corpora** (code, licences, markup,
   tables). Common Pile is 31 named sources with wildly different repetitiveness, so this is
   checkable per source rather than in aggregate.

## Bound, stated plainly

For text the corpus has never seen, the futures set is empty and this contributes nothing.
It is a mechanism for *exact and near-exact structure*, not for reasoning. Any claim built on
it must carry the archive's content, which is why the near-duplicate-excluded domain-swap
experiment remains the gate on the whole programme.

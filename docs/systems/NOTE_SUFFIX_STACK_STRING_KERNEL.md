# Note: the suffix stack is a string kernel, and we are using the crudest weighting of it

## The state

At position `t`, consultation carries a **set of suffix-array intervals**, one per depth:

```
state_t = { (lo_d, hi_d) : d ∈ D }

I_d = { p : corpus[p−d : p] = context_t[−d:] }      every corpus position whose
                                                    previous d bytes match ours
```

`extend(node, b)` descends to the child labelled `b`; `relax` pops to an ancestor with
enough support. So the state is a **stack of pointers into the suffix array**, advanced in
O(1) per byte, living in the index rather than in the model.

## The identity that matters

Define the string kernel over corpus positions `p`:

```
K_t(p) = Σ_d  α_d · 1[ p ∈ I_d ]
```

**`I_d` is the level set of the depth-`d` term.** The ladder is not approximating a kernel —
the intervals *are* the kernel's supports, and they nest:

```
I_D ⊆ I_{D−1} ⊆ … ⊆ I_1
```

## What we actually compute

```
q_t(x) = q_{d*}(x),        d* = the deepest level with support above a threshold
```

That is `α` set to a **one-hot by a hard rule**. Everything else in the kernel is discarded
— even though every shallower level is *already materialised on the ancestor stack*, for
free.

## The multi-state version

```
q_t(x) = Σ_d π_d(t) · q_d(x),        q_d(x) = (counts of x in I_d) / |I_d|
```

with `π` produced by the same four-parameter gate. This costs no extra lookup: the levels
already exist. It costs only the weights — four extra scalars globally, or ~20 if `π` is
made a function of position features.

## This is a solved problem in a different literature

`q_d` at increasing `d` is a higher-order n-gram estimate nested inside a lower-order one,
and mixing them is **interpolated smoothing**: Jelinek–Mercer, Witten–Bell, Kneser–Ney.
Two results transfer directly:

1. **Interpolation beats backoff.** Backoff is the known-weaker option, and it is what we
   have been doing. Kneser–Ney's contribution was showing that how you weight the *lower*
   orders matters as much as the higher-order counts.
2. **The right weights are functions of support size** — absolute discounting is a
   rule-of-thumb for `π_d ∝ f(|I_d|)`. Which means `π` is a function of quantities we
   already compute at every position: `|I_d|`, `width_d`, `eof_d`.

So this is not a new mechanism. It is **suffix-array interpolation with a learned,
feature-conditioned discount instead of a fixed one**.

## Predictions, written before the experiment

* Interpolation beats hard backoff, and the gain concentrates at **depth transitions** —
  where a deep match has just appeared or just broken. There the stack holds one very deep,
  tiny interval and one shallow, fat one, and picking the deep one is close to a coin flip.
* The **top-surprisal decile** improves most, because that is where the deepest match is
  usually weakest in support.
* A *fixed* Kneser–Ney-style discount captures most of the gain. If a *learned* `π` beats it
  substantially, then the archive's reliability is genuinely position-dependent — the same
  finding the gate already encodes.

## The recurrence, stated for the record

```
state_{t+1} = descend(state_t, x_t)
```

A finite machine whose state is a set of pointers into a 100 GB structure, advanced one byte
at a time, with **no growth in the sequence dimension**. The recurrence runs over the corpus,
not over the sequence. That is a multi-state memory that grows with the archive and cannot be
reproduced by attention over the context window, because attention has no corpus-wide pointer
set.

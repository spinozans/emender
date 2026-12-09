# Two channels, one interaction: the prefix makes room, the closing cue fills it

The `reas-ablate` controls, n=400, frozen scorer, identical ids throughout.
This supersedes the additivity guess in `CORRECTION_INSTRUCTION_CONFOUND.md`.

## The 2x2, complete

|  | closing: "then give the answer as a short span copied from a passage" | closing: "Reply with just the span" |
|---|---|---|
| **no prefix** | `noinstr_tail` **42.25** [37.4, 47.1] | `len0` **40.00** [35.2, 44.8] |
| **1 content-free prefix** | `dummy` **57.25** [52.4, 62.1] | `dummy_tail` **71.00** [66.6, 75.5] |

**Wording effect: +2.25 with no prefix (a wash), +13.75 with a prefix.** The two
channels do not add; they interact.

## And the wording is inert when the prefix is grounded

| prefix | verbose closing | terse closing |
|---|---:|---:|
| 2 reasoning sentences (grounded) | 68.25 [63.7, 72.8] | **67.95** [62.8, 73.1] *(n=312)* |
| 1 content-free sentence | 57.25 [52.4, 62.1] | **71.00** [66.6, 75.5] |

So the terse cue pays **+13.75 when the prefix carries no information** and
**nothing (−0.30) when it does**.

## The mechanism this implies

> **The prefix makes room; the closing cue fills it.** A preamble opens a
> generation the model would otherwise collapse into an immediate answer, and the
> closing instruction then specifies the *shape* of what goes in that room. Either
> alone is worth little — a cue with no room scores 42.25, room with no cue scores
> 57.25 — and together they reach 71.00.

The practical form: a grounded prefix supplies its own shape directive implicitly
(it demonstrates the task), so an explicit terseness cue adds nothing; an empty
prefix supplies no shape at all, so the cue is carrying the entire instruction and
is worth 13.75 points.

## Consequence for the shipped recipe

An arm that generates **no reasoning** — one fixed sentence plus a terse cue —
reaches **71.00**, statistically tied with two grounded reasoning sentences at
**68.25** (CIs overlap), while generating one sentence instead of two and needing
no reasoning stage at all. It must be re-measured at n=1,200 paired before it
ships, but if it holds, the recipe gets cheaper and simpler.

## The composition negative

`quote2` — quote the answer sentence, then narrow the question, then answer —
scores **46.75** [41.9, 51.6], far below either component alone (`copy` and the
narrowing arm). Composing two individually-good directives is not additive, and in
this case it is strongly negative. Together with the `elogen` hybrid losses and the
SQuAD windowing result, that is now **three independent instances of composing
good parts making a worse system**.

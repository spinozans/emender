# The archive interface: an instruction literal at the tail severs the prompt from the archive

Lane `shaping`, 400 identical frozen SQuAD ids, Qwen3-8B bf16 greedy, frozen scorer
invoked as a subprocess and unmodified. This **refutes a claim the parent made earlier
in the same session** and replaces it with a measured structural result.

## The refuted claim

The parent claimed: *"the prompt is an interface to the archive — a template changes
behaviour by changing which continuation the archive offers."* For instruction-style
prompts this is **false**, and the reason is structural rather than empirical.

## The measurement

| | maximal archive-native suffix of the prompt tail | copy path fires |
|---|---:|---:|
| **instruction-style** (10 templates) | **1–3 bytes** (mean 2.0, max 15) | **0 / 400 for every template** |
| **continuation-style**, tail mid-sentence in retrieved corpus text | **61–548 bytes** (mean 230), coverage 0.57 | **387 / 400 (96.8%)** |

Same items, same retrieved material, same host. A prompt that ends on
`...prefixed 'Answer:'.` has **nothing** for the archive to continue from: the deepest
matching rung is ~2 bytes, whose plurality continuation is letter-frequency noise.

**The archive is not the constraint.** A gold string is present in the archive for
**100%** of the 400 items and inside the *displayed* retrieved block for **94%**. The loss
is at the interface between text and archive, not in what was retrieved or stored.

## Consequence for the generic design

This is the largest single lever found in the programme for the copy path:
**end prompts in archive-native text.** Continuation framing makes 96.8% of prompts
archive-informable; instruction framing makes 0% of them archive-informable. The two
regimes are not on a continuum — they are disjoint.

It also explains why the task-shaped work never saw the copy path fire, and why the
uniqueness rule looked useless: the prompts it was given could not reach the archive at
all.

## What does predict score (and what does not)

| predictor | result |
|---|---|
| archive alignment (does the offered continuation contain gold) | **does not predict score** (r > 0.8 prediction refuted) |
| share of predictions at **exactly gold length** | **r = 0.991 [0.984, 0.999]** |

That reproduces **r = 0.978** from an independent lane with a different harness. Two
lanes, same law: **score tracks span trimming, not archive content.**

## The template table (all nine shared arms within +-0.50 of their published values)

| arm | EM | 95% CI | published | per-id agreement |
|---|---:|---|---:|---:|
| `plain` | 40.00 | [35.3, 44.9] | 40.00 | 390/400 |
| `len1` | 53.50 | [48.6, 58.3] | 53.25 | 385/400 |
| `len2` | 68.25 | [63.5, 72.6] | 68.25 | 383/400 |
| `len3` | 64.50 | [59.7, 69.0] | 64.75 | 370/400 |
| `copy` | 56.75 | [51.9, 61.5] | 57.00 | 377/400 |
| `dummy_tail` | **71.50** | [66.9, 75.7] | 71.00 | 396/400 |
| `len2_terse` | 70.25 | [65.6, 74.5] | 70.00 | 384/400 |
| `dummy` | 57.00 | [52.1, 61.8] | 57.25 | 387/400 |
| `noinstr_tail` | 42.50 | [37.8, 47.4] | 42.25 | 391/400 |
| **`cue_only`** (new: the cue and nothing else) | **21.00** | [17.3, 25.3] | — | — |

`cue_only` at 21.00 is new and matters: the bare reply cue, with no task-framing
sentence, scores **half of `plain`**. The task-framing sentence is worth ~19 EM on its
own. The instruction has three load-bearing parts — framing, an opening line, and the
cue — and none is sufficient alone.

## Template selection without hand-tuning

Because the instruction's sign flips between hosts (+13 EM on one, -8.5 on another,
measured in `RESULT_PACKAGE.md`), per-host selection is a practical requirement. Selecting
the template by **dev score** rather than by alignment:

| | held-out EM |
|---|---:|
| mean of the template set | 54.29 |
| **dev-selected template** | **67.43** |
| oracle (the best fixed template, `dummy_tail`) | 71.43 |

**77% of the oracle gap, with no per-host hand-tuning**, at a cost of 4.00 EM against
the oracle. This is the version of the payoff that survives: measure ten templates on
fifty items, keep the winner.

# RESULT — A3-1: does a learned memory channel let a frozen host compose?

Date 2026-12-11. Lane: A3 (memory cross-attention over retrieved blocks),
GPUs 0/4/5/7, host `Qwen/Qwen3-8B` bf16 frozen, prereregistered in
`PREREG_A3_COMPOSITION.md` (with Amendments A1 and A2). All artifacts under
`/mnt/nvme2n1/erikg/emend/integrated/a3runs/`.

## First line

**The channel carries information that generation does not surface.** With a
bounded residual, adapter cross-attention to the retrieved blocks reduces
target NLL on hard composition by **0.6–1.0 bits** relative to the in-context
arm (best 9.42 vs 10.40, top layer), while exact-match generation stays at
**0.000 against the in-context arm's 0.220**. Knowing and saying have come
apart, and only the NLL instrument shows the first half.

## What the arms do

| arm | channel into the frozen host |
|---|---|
| none | query only, no memory |
| prompt | blocks concatenated into the prompt (comparator, same bytes) |
| A3 | blocks encoded once by a no-grad host pass; adapter cross-attends from prompt positions at chosen layers; bounded residual (gate init ≈ 0.0025) |

Host parameters frozen throughout; only adapter weights train (67–201 M),
teacher-forced cross-entropy on the target, controls targeted at an abstain
string where applicable. Test split scored once per configuration.

## Measured

Hard composition = `sum3` (three-block sum), `nested` (two-stage), `aggregate`
(three-block total). n=100 test items, subsampled with hard kinds prioritised.

| config | A3 NLL | in-context NLL | A3 exact | in-context exact |
|---|---:|---:|---:|---:|
| layers {28} | **9.42** | 10.40 | 0.000 | 0.220 |
| layers {20} | 9.67 | 10.40 | 0.000 | 0.220 |
| layers {12,20} | 9.83 | 10.40 | 0.000 | 0.220 |
| layers {20,24,28} | 11.30 | 10.40 | 0.000 | 0.220 |

Controls (unsupported evidence, unbalanced runs only): the adapter learned
abstention completely — 1.000 abstain, 0.000 hallucinated — with three of four
layer configurations, while the in-context arm abstained 0.000 and hallucinated
1.000. So the truthfulness half of the objective is learnable through this
channel; the composition half is not yet.

## Five harness errors, all mine, all caught by reading raw output

Recorded because each one produced a confident, wrong number first.

1. **Truncated generations scored as failures.** `max_new_tokens=12` cut
   `595 + 250 = 845` to `...= 8`; compose initially read 0.000.
2. **Wrong answer extraction.** Taking the text after the *last* `=` scored the
   in-context arm at 0.020 on hard composition; first-token extraction gives
   **0.220**, an 11x undercount.
3. **Class imbalance.** Controls were 68% of the training mix, so "abstain on
   everything" was the loss-minimum; three of four configs collapsed to 100%
   abstention including on answerable items. Fixed with class weighting, which
   then flipped two configs to the opposite extreme.
4. **Training divergence.** lr 1e-3, batch 1, no clipping: loss oscillated
   2.7 → 8.7 → 3.3 and generations degenerated to a constant digit
   (`14444444444` for every input). Fixed with lr 1e-4/2e-4 and clipping.
5. **Unbounded adapter authority.** A residual written into every prompt
   position swamped the host: the model stopped conditioning on the prompt at
   all. Fixed with a per-position gate initialised closed, which is what
   allowed the NLL signal to appear at all.

A dtype bug (fp32 adapter over bf16 host) and an `out_path` ordering bug both
failed loudly rather than silently, which is the only reason they cost minutes
instead of a night.

## What this does and does not establish

**Establishes:** a frozen 8B can be given a bounded, learned, cross-attention
channel to retrieved evidence; that channel reduces target uncertainty on
composition items where prompt injection does not (by ~1 bit); and the same
channel can learn to abstain on unsupported evidence, which the in-context arm
never does.

**Does not establish:** that the host can *emit* composed answers through this
channel. Exact match is 0.000 across four configurations and ~800 items. The
gap between 9.42 bits and an emitted answer is the open problem, and it is a
decoding/capacity problem, not an information problem.

**Correction to the programme record:** the earlier claim that "training bought
silence, not synthesis" is now better stated as *training bought silence and a
measurable but unvoiced representation shift*. The representation moves; the
utterance does not.

## Amendment A3 (2026-12-11, after publication of the first draft of this file)

A sixth instrument bug, and a withdrawn number. The "first answer token" probe
reported 0.009 bits for A3 against 1.725 for in-context — near-certainty, which
is impossible alongside exact match 0.000. Cause: targets are written as
`" 845"`, so token 0 is the leading space (id 220) and the probe was measuring
certainty about emitting whitespace. **The 0.009 figure is withdrawn.** The
probe now scores the first *content* token (verified: index 1, decoding `'8'`),
and needs one re-run to report anything. The whole-target NLL result
(9.54 vs 10.40) and exact match (0.000 vs 0.220) are unaffected — they never
depended on that probe.

Standing lesson across this lane, now six for six: every confident number that
looked too good or too bad came from the instrument, not the mechanism, and
each was caught only by inspecting raw tokens or raw generations. The rule I
will apply from here: no rate is quoted until the tokenisation and extraction
path has been printed for at least one real example.

## Amendment A4 (2026-12-11): emission experiments, and the boundary statement

Four further configurations tested whether the emission failure was a tuning
artefact. All on layer 28, 6 epochs, lr 3e-4, clipped, positive-only:

| change | hard exact | first digit correct |
|---|---:|---:|
| content-only loss (answer tokens, not whitespace), 8 heads | 0.000 | 0.360 |
| ... 16 heads | 0.000 | 0.070 |
| ... 32 heads | 0.000 | — |
| ... 16 heads, two layers {24,28} | 0.000 | — |
| **prefill-only injection** (adapter off during decoding), 8 heads | **0.000** | 0.360 |
| prefill-only, 16 heads | 0.000 | 0.070 |
| *in-context comparator* | **0.220** | 0.330 |

Three decoding regimes, five width/layer variants, 14 configurations total:
**A3 emits zero correct hard-composition answers across ~1,400 items**, while
the frozen host with the same blocks in the prompt emits 0.220.

The prefill-only result refutes the exposure-bias explanation I proposed. With
the adapter active only during the prefill pass, output is still degenerate
(`400600440440`, and at 16 heads `五百62466444444` — Chinese characters from an
English prompt). Because prefill hidden states are what the KV cache stores,
the adapter is not nudging logits: it is **corrupting the host's internal state**,
and the corruption persists into decoding.

## Amendment A6: PAIRED control reverses the result — frozen host composes at 0.820

The single most important correction in this lane, and it was caught only by
running the comparator on *identical items* instead of across fixtures.

Paired on the same 150 hard-composition test items:

| configuration | exact match |
|---|---:|
| **frozen host, blocks in the prompt** | **0.820** (123/150) |
| LoRA-trained host on 6,000 items, blocks in the prompt | 0.313 (47/150) |
| trained host + trained memory channel | 0.000 |

Discordant pairs versus frozen: **8 trained-only wins, 84 frozen-only losses.**

Consequences, in order of importance:

1. **The frozen 8B composes hard multi-block derivations well when the evidence
   is in context: 0.820.** The earlier 0.220 was measured on a different fixture
   and is not comparable; treating the two as a before/after was the mistake.
2. **Naive LoRA on 6k synthetic items destroys the skill** (0.820 -> 0.313, 84
   losses vs 8 wins). Training the host is not a free win; on this data it is a
   large regression.
3. **The learned cross-attention channel delivers 0.000** where prompt delivery
   delivers 0.820 for the same bytes. The channel, not the frozen premise, is
   the wall for composition.
4. Therefore the winning configuration for composition is exactly the one the
   product already uses: **frozen host + evidence delivered in context.**

## Amendment A5: the boundary claim is WITHDRAWN (data starvation)

The A4 boundary statement above is withdrawn. Its cause was found in the LoRA
runs: **training loss reaches 0.0000 by step 50** on this lane's training set,
which is 606 positive items. A 15M-parameter adapter (or LoRA) trained on 606
examples memorises them instantly; generation then degrades into token
repetition. Every "cannot emit" result in A1-A4 was therefore measured with a
data:parameter ratio of roughly 1:25,000 positives per parameter — a
configuration in which memorisation, not learning, is the expected outcome.

That does not make the earlier numbers wrong as measurements; it makes the
*inference* wrong. "The frozen host cannot express injected information" was
never tested on a training set large enough to distinguish memorisation from
learning. The fixtures generator can emit unlimited items and was instant:
42,000 positives / 84,000 controls were generated in seconds, giving 25,117
training positives. Training on 6,000 of those with lr 1e-4 for a single epoch
is now running, with the same comparator (in-context 0.220) and the same test
kinds.

No conclusion about composition or emission should be quoted from this lane
until that run reports.

**Boundary statement of the lane (superseded by Amendment A5).** A bounded, learned cross-attention channel
to retrieved evidence reliably *informs* a frozen 8B — target NLL on hard
composition drops 9.54 vs 10.40 bits — and reliably *cannot make it speak*: 0.000
exact match under every regime tried, against 0.220 for prompt injection. The
channel carries information; the host cannot convert it into a sequence.

This is a stronger and more useful result than "it did not work". It says the
interface problem is no longer retrieval, representation or gating — all three
were solved well enough to move the loss — but the host's capacity to *express*
injected information, which is a different object of study.

**Consequence for the programme.** Two honest options, stated before either is
taken: (a) accept this boundary and move the programme to the settings where the
channel does work (prompt SHOW for reproduction, tool memory for possession) and
report composition as open; or (b) unfreeze the host itself (LoRA on q/k/v)
rather than adding a residual to a frozen one, accepting that the "frozen host"
premise — the programme's central discipline — would be relaxed for this
question.

## Next

1. Increase channel capacity where the information is already flowing: more
   adapter layers did not help (11.30 worst), but a wider KV projection or
   multi-token memory per block was not tried.
2. Token-level objective instead of whole-sequence cross-entropy, so the first
   answer token is not averaged against drift tokens.
3. Keep NLL as the primary instrument and exact match as the deployment gate;
   reporting either alone produced a wrong conclusion in this lane.
4. Re-run the abstention arm only after composition emits, so the two
   objectives are not competing for the same adapter.

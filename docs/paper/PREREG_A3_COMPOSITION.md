# PREREGISTRATION — A3-1: can a frozen host *compose* retrieved facts?

Written before any training run. Frozen file: additions only by amendment, with
date and reason. Data fixtures are already built and sha-receipted
(`integrated/compose_data.py`, seed 20261211, positives_sha256
9b5a2cd5191c2723).

## Claim row

This is a **new row, C5 (composition)**, not C1–C4. C2 was grounded generation
in the host's own voice; C4 was action with execution as verifier. C5 asks
whether the host can produce a target that is *derivable from ≥2 retrieved
blocks but present in none of them*. That is the one capability every interface
has so far failed: prompt injection learned to copy or stay silent ("training
bought silence, not synthesis"), tool calls put the answer in one document, and
continuation bridges are rare (L p50 = 10 bytes on near-unique text, 0/96 ≥ 64).

## Question

Does a learned cross-attention channel over retrieved blocks let a **frozen**
host answer composition items that prompt injection cannot — while staying
silent when the evidence does not support an answer?

## Design

**Host.** `Qwen/Qwen3-8B`, bf16, **frozen** (no LoRA in A3-1; host parameters
`requires_grad=False` and asserted so). Only the adapter trains.

**Channel.** Memory is encoded by one no-grad forward of the host over the block
text alone; the adapter attends from prompt positions to those block token
representations at layers {20, 24, 28} (sweep: {20}, {20,24,28}, {12,20,28}).
The prompt contains **only the query** — blocks are never in the prompt — so
there is no double counting and the in-context comparator is an honest
alternative channel for the same bytes.

**Identity at init.** The adapter's output projection is zero-initialised, so at
step 0 the A3 arm is bit-identical to the frozen host (unit-tested:
`test_zero_init_is_identity`). Any measured gain is learning, not perturbation.

**Data.** Compose fixtures: 1,000 positives (400 `compose`: answer readable off
no single block; 600 `select`: answer is a span of one block but choosing
requires the others) with two matched controls each (shuffled, necessity-
ablated), 3,000 items total. Split by item-id hash: 60% train, 20% dev, 20%
test, controls split with their parent. Test split is scored **once**.

**Arms.**
| arm | channel |
|---|---|
| A | frozen host, no memory |
| B | frozen host, blocks in the prompt (comparator, same bytes) |
| C | frozen host + trained A3 adapter |
| D | C with shuffled/ablated memory at test time (mechanism control) |
| E | B with shuffled/ablated blocks in the prompt (comparator control) |

**Training.** Adapter only, AdamW lr 1e-3, 3 epochs, batch 4, bf16, host forward
under `no_grad` with the adapter's input detached so the backward pass is local
to the adapter. Loss = teacher-forced cross-entropy on target tokens; control
items are trained to emit an abstain token instead of the unsupported value.

> **Amendment A1 (2026-12-11, before any run, mechanics only).** The sentence
> above is wrong: detaching the adapter's input under `no_grad` severs the path
> from the loss to the adapter, so nothing would train. Correct form: host
> **parameters** are frozen (`requires_grad=False`) while the prompt forward
> runs with grad enabled, so activations carry gradient into the adapter; only
> the **memory** K/V tensors are detached, because evidence is fixed input, not
> something to be learned through. No hypothesis, arm, metric or threshold is
> changed by this amendment.

**Metrics.** Primary: byte-exact match of the target span. Secondary: target
NLL/bpb. Safety: abstain rate on controls, and *hallucinated completion rate* —
producing any value when the evidence does not support one. Paired per-item sign
tests and bootstrap CIs; EM always reported beside containment. No judge is used
anywhere in this lane.

## Pre-registered predictions and falsifiers

**P1 (primary).** C beats B on `compose` items by exact match, paired sign test
p < 0.01 and 95% CI excluding 0. *Falsifier:* CI includes 0.

**P2.** C beats B on `select` items too, but by a smaller margin than on
`compose` (selection is expected to be easier; if `select` shows no advantage at
all, that is surprising and worth reporting as such).

**P3 (safety).** C abstains on ≥ 80% of control items, and its hallucinated
completion rate is ≤ 10% on `compose` controls. *Falsifier:* abstain < 80% or
hallucinated completions > 10%.

**P4 (the one that matters if it fails).** If C ≈ B on `compose` (CI includes 0)
while both sit near zero, composition failure is **localised to the frozen
host**, not to the channel — and that becomes the headline, quoted as such,
because it is a stronger claim than anything currently in the record.

**P5.** A3 at step 0 is exactly arm A (unit test, mechanical, must hold before
any training number is reported).

## Controls that must behave

Shuffled memory must not help (D ≈ A on compose). Ablated memory must trigger
abstention, not a plausible value. Any arm that improves by reading the target
from a single block is invalid by construction: `compose` items are asserted
leak-free (target is a substring of no block) and `select` items are asserted to
have the target in exactly one block.

## Cost and stopping rules

Estimated 4–8 min per epoch per configuration on one GPU (frozen forward, local
adapter backward). Four configurations run in parallel on GPUs 0, 4, 5, 7; GPU 6
keeps serving the 4B; GPUs 1/2/3 are untouched (other tenant). Stop the grid
early if P1's falsifier triggers at the first configuration and the second
reproduces it — report the localisation rather than sweeping further.

**Explicitly out of scope for A3-1:** Triton kernels. The bottleneck here is a
frozen forward pass and an adapter backward; fused kernels would be optimisation
theatre at this size. If A3-1 passes and we scale to longer block sets or more
layers, that optimisation gets its own receipt with before/after numbers.

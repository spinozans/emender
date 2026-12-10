# The interface arc, closed: channel open, corpus effect real but 0.8% of capacity, and the gate is the remaining problem

Final document of the generation-interface arc. All claims audited by an independent
reviewer against raw artifacts; merge verdict "OK with notes". Pre-registrations graded
honestly, including the refutations.

## The four numbers that close the arc

| configuration | held-out bits/byte | sign test | corpus-driven? |
|---|---:|---|---|
| fixed wiring + perfect information | -0.00006 (null) | - | - |
| **learned writer + perfect information (oracle)** | **-0.14307 [-0.161, -0.127]** | **200/200, p=1.2e-60** | (one-hot truth) |
| **learned writer + real corpus evidence (k=8)** | **-0.00112 [-0.00175, -0.00053]** | **114/200, p=0.056** | **YES - shuffle collapses it to -0.00012** |
| learned writer, smallest viable (10k params) | -0.00025 | - | NO - scramble reproduces it (-0.00029) |

## Finding 1 — the channel is open, and the gate can learn selectivity when the signal is strong

The oracle writer (49,345 params) gains **15.3% of all bits**, and the gain is provably
evidence content: the gate learned to open exactly where the host is wrong
(**r(g, host-wrongness) = +0.93**); forcing g=1 collapses the gain to -0.007; the
wrong-byte control turns catastrophic (+1.62 bpb); gate-off is bit-identical in every cell;
the host state sha256 is unchanged with zero host gradients.

**So gates CAN learn selectivity** - when the evidence is strong enough to make it worth
learning.

## Finding 2 — the corpus effect is real, tiny, and unsafe in its current form

The real-corpus writer (41,154 params) gains **-0.00112 bpb - 37x the best fixed
configuration**, L6 CONFIRMED - and the shuffle control proves it is corpus-driven
(collapses to -0.00012, CI containing 0). Per-position attribution shows the gain lives
exactly where the corpus beats the host (-0.0056 bits/pos) and reverses to harm (+0.0075)
where it does not.

But it fails its own pre-registered bars, honestly reported:

- **L2 REFUTED**: the per-document sign test gives 114/200, p=0.056 - just short.
- **L4 REFUTED**: the gate is a near-constant that opens with |S| - the exact feature the
  nulls said to distrust.
- **Safety controls FAIL**: the placebo gate never closes (mean g 0.12), and on
  out-of-domain text the writer does **+0.011 bpb of harm** because the gate stays open.

## The reconciliation the reviewer forced

The `select` lane (smallest viable writer) concluded "the corpus cannot be used at this
interface, even with learning" - because its own gain was reproduced by scrambled evidence.
The reviewer named this the wave's weakest claim and pointed at its falsifier, already in
`writer`'s data: **the larger writer's gain is real and corpus-driven.** Both are true at
their own scales:

> At 10k parameters the corpus signal is invisible (scramble reproduces it). At 41k with
> proper training, a real corpus-driven effect emerges at **0.8% of the channel's
> capacity**. The signal exists; it is just ~100x weaker than what fills the channel.

## The final statement of the problem

| component | status |
|---|---|
| the channel (residual stream + learned write) | **OPEN - 0.143 bpb capacity, verified** |
| the evidence (similarity lookup, k=8) | **real but 0.8% of capacity; anti-correlated findability/informativeness** |
| the gate | **learns selectivity only when the signal is strong (oracle r=0.93); with weak signal it opens on |S| and never closes - and harms OOD** |

The remaining problem is precise and known: **the gate, not the channel and not the
existence of the signal.** A gate that stays closed on out-of-domain text and opens only
where the corpus beats the host would convert the -0.00112 into a safe effect; the
attribution table says the raw material for that decision exists (the KL feature separates
the -0.0056 positions from the +0.0075 ones). Whether a gate can learn it from 100x-weaker
signal is the open question - and it is a training-set-construction problem, not an
architecture problem.

## Corrections to earlier documents in this arc

- `RESULT_CONSULT.md` concluded "the corpus cannot be used at this interface": **overstated**.
  Correct statement: a hand-specified interface cannot use it; a learned one extracts a
  real, small, currently-unsafe effect.
- `RESULT_ORACLE_CHANNEL.md` asked "what can fill the channel": the answer at k=8
  similarity is **0.8% of capacity**, measured.

## What survives for the paper

1. **Scoring**: the corpus saves 35% of the bits. Replicated, controlled.
2. **The channel**: -0.14307 bpb capacity through a learned residual-stream write,
   unanimous sign test. New.
3. **The corpus effect in generation**: real (shuffle-controlled), 37x the fixed interface,
   0.8% of capacity, unsafe as-is (OOD +0.011 harm). New, honestly bounded.
4. **The wall**: findability vs informativeness, measured three ways (entropy 0.92->1.94
   bits with set size; retrieval possession/selection; gate anti-selectivity).
5. **Output shaping**: 40->71 EM. Unrelated to the corpus, and the cheapest win in the
   programme.

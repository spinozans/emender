# The channel is open: a learned writer moves 0.143 bits/byte; the wiring was the wall

The decisive experiment of the interface arc. Host frozen throughout (asserted
`requires_grad == False` on every parameter; state_dict sha256 identical before and after
training). Document-disjoint split: 600 train / 100 dev / 200 test, from the never-indexed
side. Pre-registration graded: L1 CONFIRMED.

## The result

| writer | held-out bits/byte delta | sign test |
|---|---|---|
| fixed wiring + perfect information (consult wave) | -0.00006 [CI touches 0] | - |
| **learned writer + perfect information (oracle)** | **-0.14307 [95% CI -0.16074, -0.12735]** | **200 / 200 documents, p = 1.2e-60** |

Same channel. Same perfect input. **The only difference is that the map from evidence to
residual perturbation was learned.** Best cell: inject at layer 8 of 10, rank 32, writer
under 1e6 parameters. Every cell in the (layer, rank) grid beats the host with CI strictly
below zero.

## What this establishes

1. **The residual-stream channel is OPEN.** The consult wave's oracle null (-0.00006) was
   a WIRING failure - the hand-chosen fixed projection could not carry even one-hot truth.
   A learned projection carries it at -0.143 bpb, a 15.3% reduction on a 0.934 baseline.
2. **-0.14307 bpb is the channel-capacity ceiling** for this host and corpus - the bound on
   every learned writer in this programme. Any real evidence source can now be scored
   against a measured ceiling instead of against nothing.
3. **The operator's residual-stream framing was right**; the fixed-vector content was
   wrong. The corpus as a fourth writer into the stream is viable as an architecture. What
   it is fed is the open question.

## The other half of the answer (from the same wave)

The learned gate trained on REAL corpus evidence (k=8 similarity matches) learned the
OPPOSITE of selectivity: it opens LESS where the evidence is informative (r = -0.247,
0/150 documents positive) and MORE the larger the match set (r = +0.774) - the exact
feature the nulls said to distrust. Its -0.00025 gain is fully reproduced by SCRAMBLED
evidence (-0.00029), and the gate never closes (open-rate 1.000, min g = 0.40).

**So: the channel can carry information, but nothing similarity-matching can supply is
worth carrying.** The gap - 0.143 of capacity against ~0 of corpus signal - is the precise,
measured statement of the problem any future evidence source must solve.

## What would fill the channel

The oracle writer consumed `concat(onehot(b_true), mean_embedding_of_tokens_containing(b_true))`.
It learned WHERE (layer) and HOW (rank-32 projection) to write a byte into the stream. Any
candidate evidence source must supply, per position, something closer to "the true next
byte" than the model's own belief - which similarity lookup cannot do, because
findability and informativeness are anti-correlated (measured: entropy of the matched
continuations rises 0.92 -> 1.94 bits as the set grows).

Candidate sources worth testing against this ceiling, in order:

1. **A retrieval-then-READ signal at the right position** - not "what follows similar
   text" but "what the retrieved document asserts here" (the read channel measured +3.3 EM
   present / -8.2 absent; if its information could be written as a vector, the channel
   exists to carry it).
2. **A second model's belief at low-confidence positions only** - the KL feature is
   already in the gate inputs, and the oracle shows per-position selective writing works.
3. **The corpus as a prior over RARE contexts only** (|S| small), where the entropy
   measurement says the votes are most informative - the gate must simply learn to open
   there, which is a training-set construction problem, not an architecture problem.

## Honest limits

One host (275M, byte-level BPE, 10 layers), one corpus region, one seed. The 15.3% figure
is relative to a small model on in-container Pile. Capacity on an 8B host is unmeasured -
though the `votecore` lane's Qwen3-8B harness can measure it. The oracle writer is not a
product; it is a bound. Its value is that the bound is now a number.

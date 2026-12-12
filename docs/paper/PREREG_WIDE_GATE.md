# Pre-registration: whole-model LoRA with an Emender hook (G1 vs G2)

Date: 2026-12-12. Motivated by the A3/A5/A6 corrections in `RESULT_A3_1.md`.

## Question

The frozen host already composes hard multi-block answers at **0.820** when
the exact blocks are delivered in the prompt (frozen control; paired n=150).
The open question is not whether LoRA can teach arithmetic; it is whether
light whole-model adaptation can teach the host to operate an **Emender hook**
in its ordinary forward path, and specifically whether a wider gate is the
missing capacity.

This run is **not** the earlier cross-attention design:

| | earlier A3 / L-series | this run |
|---|---|---|
| delivery | new cross-attention organ | Emender blocks + hook in forward path |
| host training | frozen, or LoRA but no hook | **whole-model LoRA, with hook** |
| gate | scalar `sigmoid(-6)` | G1 scalar, G2 **64-wide** |
| training data | 606 / 6,000 synthetic | real retrieved Pile spans + absent negatives |
| reference | in-context 0.220 (wrong fixture) | **0.820 frozen prompt**, paired |

## Data

`integrated.retrieval_data` samples the 10 GB source tape and asks xsa
(`c10g-k6.sxi2`, stride 1/64) for a short suffix of the context. Context and
target are real bytes. Memory blocks are match-local windows from other
documents, clipped to their own m15 boundaries. The target document and all
block documents are document-disjoint by construction (70/15/15). A positive
requires the target bytes to be present in a retrieved block; a control has
the same query shape with the target demonstrably absent, and requires
`ABSTAIN`.

The pilot uses 8-byte targets. The raw yield at 16 bytes was 13/3,000 random
positions, so the mining receipt is reported with the result; scarcity is not
hidden. Mining used four detached workers; test-only shards were added (with
a restart-safe client and shorter-suffix policy excluded after a timeout
incident) until the held-out split had 408 positives / 764 controls. Merged
data are 2,257 positives / 1,620 controls: train 1,719/709, dev 130/147,
test 408/764. Every split's target and block documents are exactly disjoint.

The test read is the same 600-item stratified sample for every configuration
(208 positive / 392 control; deterministic selection), plus the same 150
hard compose guardrail items.

For `span` items two exact rates are reported before unblinding: strict full
output equality, and prefix-exact (the requested span is emitted, then the
model may drift). The latter is analogous to the established numeric-answer
extraction and prevents a correct answer followed by drift from being scored
as wrong.

## Arms

G1: `gate_width=1`. G2: `gate_width=64`. Identical seeds, data, optimizer,
target layers, LoRA rank 64 on all linear projections, and alternating
prompt/hook delivery (`--train-arm both`). Only the gate differs.

Both arms are evaluated in both delivery modes, plus a no-memory floor.

## Metrics and bars

- Primary: exact match on held-out real-retrieval positives; paired G2-G1
  exact McNemar / discordant pairs, 95% CI.
- Secondary: control accuracy (correct abstain) and hallucination rate; NLL
  and first-content-token bits.
- **Guardrail**: the frozen host scores 0.820 on the 150 hard compose items.
  A trained arm below 0.750 on those same items fails the guardrail, no matter
  what it gains on retrieval.
- A supposed win counts only if the positive's exact answer was present in a
  memory block (positive) or absent (control), which the fixture guarantees.

## Decision rule

- G2 > G1 by >= 5pp with no >2pp rise in control hallucination, and G2 >=
  prompt on the same items: **positive for the wide hook**, continue to
  composed retrieval with real index blocks.
- G1 ~= G2: gate width is not the bottleneck; stop this direction.
- Either arm regresses the compose guardrail: the objective, not the gate, is
  the problem; stop and repair before further training.
- Any position/emission claim must be paired with raw generation inspection.
  A rate without inspected tokens is not quoted.

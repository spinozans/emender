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
documents, clipped to their own m15 boundaries.

**Two earlier pilots were stopped before their test generations were read.**
First, raw Pile continuation has low redundancy at 16 bytes (13/3,000 valid
future targets elsewhere). Second, a naive fix required the target to appear
anywhere in a +/-window; that is not evidence of continuation. xsa positions
are match **starts**, and the instructed frozen ceiling on that construction
was prompt 0.2115 versus no-memory 0.2067 (n=208): the blocks barely helped.
The first G1/G2 training pair was terminated and their outputs are invalid.

The valid construction is:

* **Aligned labels:** target = source bytes at `position + suffix_len`, where
  `position` is the matched suffix start. A block is positive only if its own
  continuation at that boundary equals the target.
* **Target/memory role pools:** a deterministic 20% of document IDs is the
  reserved target pool; the other 80% is the shared memory pool. Target-pool
  documents are never evidence in any split. Train/dev/test receive disjoint
  source target documents (70/15/15); retrieval for all splits sees the same
  memory pool distribution instead of a thinned 15% test slice.
* **Absent controls:** same query and retrieved blocks, but no memory block
  has the target continuation at its match boundary; the required output is
  `ABSTAIN`.

The final eval sample, held fixed across every arm, uses the same deterministic
stratified subset and the same 150 hard compose guardrail items. Actual counts
and mining yields are written to the merge receipt.

For `span` items two exact rates are reported on raw generations: strict full
output equality, and prefix-exact (the requested span is emitted, then the
model may drift). Prefix-exact is analogous to the established numeric-answer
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

## Amendment A2 (final before G1/G2): controlled consensus labels

The raw-source continuation fixture was abandoned after an instructed-ceiling
check (prompt 0.2115 vs no-memory 0.2067) and a document-boundary audit.
`docstarts probe` gives `(start, offset_in_doc)`, not a document length; the
XSEP map (`/mnt/nvme2n1/erikg/pilemap100/seps.bin`) is the authority for the
true end, excluding framing bytes. `integrated.docs.DocBounds` now validates
against `docstarts probe` (1,606,585 documents in the 10 GB head) and has a
synthetic separator/head-cut regression test.

The final task is **evidence-consensus emission** over real index matches:

* query suffix and candidate positions come from the real `c10g-k6` index;
* each block is clipped to its true XSEP document range and contains a
  `<MATCH_END>` marker at `match_start + suffix_len`;
* if all matched memory-pool continuations are identical, the label is that
  exact 8-byte continuation; otherwise the label is `ABSTAIN`;
* every item has exactly six blocks: consensus witnesses (repeated) or every
  conflicting continuation plus repeats. Block count therefore carries no
  class information;
* query documents are split 70/15/15 and are target-role-isolated from the
  shared memory-role pool. The same memory distribution is used in all splits.

This is explicitly **not natural-source continuation or composition**. It is
a controlled integration/emission test whose labels are computable from the
provided evidence. A follow-up must restore natural retrieval-composed
answers before claiming C5.

Metrics are strict and prefix-exact emission, control abstention, NLL,
first-content-token bits, raw generations, and the compose guardrail in both
raw and chat interfaces. `correct_prefix` is the primary emission metric
because strict equality counts a correct span followed by drift as wrong.

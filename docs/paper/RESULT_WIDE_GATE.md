# Result: whole-model LoRA can use prompt evidence; the wide cross-attention
# gate does not earn its place

> **Scope correction.** This 8-byte consensus task is a mechanism probe only.
> It is not useful generation and is not evidence that Emender can write,
> code, research, or compose natural answers. The real-task track is in
> `REAL_BENCHMARKS.md`; do not quote this file as task-level value.

Date: 2026-12-12. Host: Qwen3-8B (development host), bf16, thinking disabled
through the chat template. Claim row: **controlled evidence-consensus
emission**. This is not natural multi-block composition and must not be
labelled C5 without qualification.

## Question

Can a pretrained host be taught, end-to-end with whole-model LoRA, to use an
Emender hook in its forward path, and does giving that hook a 64-wide
per-position gate make a difference?

The comparison forced four earlier mistakes into the open:

1. A scalar gate on a frozen host tested a new organ, not host adaptation.
2. An aligned-but-unlabelled objective collapsed to `ABSTAIN`.
3. "Positive" blocks whose answer occurred anywhere in a window were not
   evidence of a continuation.
4. `docstarts probe` returns `(start, offset_in_doc)`, not document length.
   Treating it as length clipped every block at the match start.

The final fixtures use the XSEP map that built the index
(`/mnt/nvme2n1/erikg/pilemap100/seps.bin`) for exact text boundaries. The
reader validates against both `docstarts probe` and the container count
(1,606,585 documents in the 10 GB head), excludes framing bytes, and has a
synthetic head-cut regression test.

## Final controlled task

File: `/mnt/nvme2n1/erikg/emend/integrated/consensus/merged.json` (dev /
model selection) and `fresh_test.json` (one final read).

* Query suffixes and candidate positions come from the real 10 GB
  `c10g-k6.sxi2` index (18 ms-class retrieval path; no latency claim is made
  from this experiment).
* Each block is clipped with exact XSEP document ranges and has a
  `<MATCH_END>` marker inserted at `match_start + suffix_len`.
* If all memory-pool continuations after that marker agree, the target is
  those exact bytes. If they disagree, the requested output is `ABSTAIN`.
* Every item has exactly six blocks. Consensus witnesses are repeated;
  conflicting controls contain every distinct continuation plus repeats.
  Block count cannot identify the class.
* Query documents are 70/15/15 train/dev/test. A separate 20/80
  target/memory role split prevents any target-pool document from being used
  as memory evidence. The memory pool is shared, so all splits see the same
  retrieval distribution.
* Model selection used dev. The final test is 640 positive / 640 control
  fresh items generated with new seeds; 300/300 were scored once after the
  configuration was frozen.

This is a controlled integration test: the label is computable from the
provided evidence and does not require inferring what an unseen source
document "would have" said. Natural multi-block composition remains open.

## Extraction and metrics

`generated = decode(new_token_ids)`; a positive is scored by

```
generated.strip().startswith(expected.strip())
```

The requested answer is an arbitrary 8-byte span and the model was not given
an EOS token after it, so it often emits the correct span and then drifts.
Full-string strict equality is 0.000 for every trained positive arm and is
reported as a secondary number. Prefix exact is the pre-registered primary
emission metric. Controls use exact `ABSTAIN` detection. Raw examples:

```
target 'verning'  generated ' verning p ermissions a nd ABSTAIN. AB'   prefix=True
target 'vice hav' generated ' vice hav\n e made Havit a leader. With any' prefix=True
target 'jplist.j' generated ' jplist.jqurery-ui-bundle.min.css"'      prefix=True
```

## Development results (dev n=137 positive / 163 control)

All arms share the same host, chat interface, marker format and data. `hook`
means the cross-attention Emender channel; `prompt` means exact blocks
serialized into the context; `none` means the query alone.

### Positive-only training: does the host learn to emit at all?

| training | prompt positive | hook positive | none positive |
|---|---:|---:|---:|
| frozen | 0.453 | 0.007 | 0.007 |
| scalar, both paths, positive-only | 0.942 | 0.102 | 0.109 |
| **wide gate, both paths, positive-only** | **0.949** | 0.109 | 0.124 |
| prompt-only LoRA | 0.861 | 0.029 | 0.029 |

Wide versus scalar in this paired setting: hook 2 wide-only wins vs 1
scalar-only win, p=1.0; prompt 4 vs 3, p=1.0. **Width has no measurable
effect.**

The auxiliary memory objective is not useless: wide joint positive training
beats prompt-only LoRA in the prompt path by 12 wins to 0
(p=0.00049; 0.949 vs 0.861). That is evidence about **training**, not about
direct inference through the hook.

### Forced hook-only training: can the channel be made necessary?

| gate | hook positive | none positive | hook NLL bits | none NLL bits |
|---|---:|---:|---:|---:|
| scalar | 0.109 | 0.102 | 18.12 | 18.04 |
| wide | 0.095 | 0.095 | 17.87 | 17.82 |

When the prompt path is removed from training, the channel is simply not
used: hook and no-memory are identical. This is the strongest boundary.

### Joint shuffled training: restore abstention without erasing emission

The first joint run put all positives before all controls (the fixture's
storage order) and produced universal `ABSTAIN`: positive 0.000, control
1.000 for every arm. That was an objective-order failure, not a gate result.
Deterministic interleaving fixed it.

| joint scalar | joint wide |
|---|---:|
| prompt positive 0.883 | 0.788 |
| prompt control 0.988 | 0.975 |
| hook positive 0.073 | 0.036 |
| none positive 0.029 | 0.022 |

Paired prompt positive: scalar 20 wins, wide 7 wins, p=0.019. The scalar
joint model was frozen as the final configuration; the wide model was not
carried to the fresh test.

## Fresh test (300 positive / 300 control; one read)

| configuration | positive prefix | positive abstain | control abstention |
|---|---:|---:|---:|
| frozen, prompt | 0.537 | 0.107 | 0.023 |
| **joint scalar, prompt** | **0.890** | 0.053 | **0.997** |
| joint scalar, direct hook | 0.103 | 0.093 | 1.000 |
| joint scalar, no memory | 0.027 | 0.953 | 0.990 |
| frozen, no memory | 0.013 | 0.703 | 0.690 |

Mean target NLL (bits): prompt 1.17; direct hook 13.57; no memory 19.74.

Paired contrasts (exact sign test, two-sided; paired bootstrap 95%):

* **Frozen prompt -> joint prompt, positives:** 123 joint-only wins vs 17
  frozen-only wins, p=5.17e-21, delta +0.353 [0.287, 0.417].
* **Frozen prompt -> joint prompt, controls:** 292 joint-only wins vs 0,
  p=2.51e-88, delta +0.973 [0.953, 0.990].
* **Joint direct hook -> no memory, positives:** +0.076; 25 hook-only wins
  vs 2 no-memory-only wins, p=5.65e-6. The hook is not literally unused in
  the joint model, but its direct effect is small.
* **Joint prompt -> direct hook, positives:** 237 prompt-only wins vs 1
  hook-only win, p=1.08e-69.

The frozen hook and no-memory rows are bit-identical measurements, as
required for the zero-init identity check.

**Control caution.** The no-memory arm also scores 0.990 on the control
class. The control number therefore demonstrates a learned answer-class
prior under this instruction; it is not, by itself, evidence that the model
checks consensus across passages. The memory-use claim rests on the
positive-side separation (0.890 prompt vs 0.027 no memory), where the answer
is not available without the evidence.

## What this says

1. **The whole-model LoRA experiment was run.** The host was not kept frozen.
   It can learn the token-delivered evidence task well: 0.949 prefix in the
   positive-only joint objective and 0.890 in the final joint model.
2. **The wide cross-attention gate is not the right interface here.** Forced
   hook-only use produces no benefit over no memory. In joint training the
   direct hook helps a little (0.103 vs 0.027 on the fresh test), but exact
   token delivery is 0.890 and wins 237 paired items to 1.
3. **Width gives no positive result.** It is neutral in positive-only
   training and worse in the complete objective (prompt 0.883 scalar vs
   0.788 wide, p=0.019). There is no justification for carrying the larger
   gate forward.
4. **What wins is the Emender structure with a trained renderer:** exact
   match-local archive evidence, explicit boundary formatting, and learned
   host integration through ordinary tokens. The auxiliary memory path may
   improve training, but replacing the token path with a learned injection
   channel is the wrong trade.
5. **The old "frozen host cannot emit" claim should not be revived.** It was
   based on starved/misaligned data. Likewise, this result does not close
   natural composition. Compose a task whose answer needs facts from two
   real documents, keep the retrieval and role isolation, and use this same
   trained prompt renderer before claiming C5.

## Artifacts

* Final checkpoint: `a3runs/E1_joint_scalar.ckpt.pt`
  (sha256 in `receipt_wide_final.json`).
* Fresh result files:
  `a3runs/Z0_frozen_fresh.jsonl`, `a3runs/Z1_joint_scalar_fresh.jsonl`,
  and adjacent `a3_summary_*.json`, `a3_nll_*.json`.
* Development files `D0_*`, `D1_*`, `D2_*`, `D3_*`, `E1_*`, `E2_*`,
  `H1_*`, `H2_*`, and the aborted `C1_*`/`C2_*` objective-order failure.
* Pre-registration and amendments: `docs/paper/PREREG_WIDE_GATE.md`.

# The thinking-host repair is clean; thinking does not close the reads-but-doesn't-use gap

Lane `thinkhost3` (third attempt; two predecessors died mid-design). 8 cells: {Qwen3-8B,
Qwen3-14B} x {thinking on, off} x {blocks, no blocks}, 48 extraction ids, cap 2048, greedy,
detached PPID=1. Audit-first discipline; the receipt's first line is the audit result.

## 1. The repair: ZERO corruptions — the route is unblocked

The fused-word audit — re-implemented from the method description in
`AUDIT_TOKEN_MASK_DEFECT.md` and validated three ways, including reproducing the **105
corruptions** on the voided lanes' chains and flagging only project identifiers on clean
chains — finds **0 corruptions across all 384 outputs** of the repaired interface. The
corrected interface fired **0/384 commits** (the poison-safe default, as pre-registered:
commits need depth-1024 verbatim holds that ~120-token answers cannot reach), and the
archive (blocks + prompt only) is **sha256-asserted unchanged after every generation**.

The defect that voided `thinkhost`/`thinkhost2` — the token-admission bug that corrupted
878 outputs — is fixed and audited. **The thinking-host route, including terminal-bench,
is no longer blocked by a defect.** That was the only route in this programme closed by a
bug rather than a measurement; it is now closed by measurement instead, below.

## 2. H1 REFUTED: thinking does not shrink the containment-to-use gap

| cell | EM | containment |
|---|---:|---:|
| 8B, no-think, blocks | 0.000 | 0.500 |
| 8B, think, blocks | **0.000** | **0.500** |
| 14B, no-think, blocks | 0.000 | 0.521 |
| 14B, think, blocks | **0.000** | **0.479** |

**EM is exactly 0.000 in all 8 cells.** The frozen reference's formatting-dead EM
replicates under thinking; use-conversion is zero everywhere. The gap the lane existed to
test is unchanged: the models read (containment ~50 %) and do not extract, whether or
not they deliberate first. Deliberation does not teach span discipline — which is the
trim law again (r = 0.991): EM is an output-shape metric, and no reasoning length changes
the shape of what is emitted.

## 3. The cost, measured

Thinking costs **4.6–5.9x tokens and 4.3–4.9x wall clock**; the chain is 81–84 % of
thinking output while final answers stay ~120–160 tokens in every cell. And the H4
selection prediction **inverted**: the 14B is *both faster and cheaper per thinking
answer* than the 8B. Best host per the labeled secondary (containment-benefit per second):
**14B no-think** overall; 8B-think among thinking hosts.

## The standing picture

| question | answer |
|---|---|
| was the thinking route closed by our own bug? | yes — now repaired, audited at 0 corruptions |
| does deliberation convert reading into answers? | **no — EM 0.000 across all 8 cells** |
| what does thinking cost? | ~5x tokens, ~4.5x wall clock, for zero measured gain on this task |
| terminal-bench | **unblocked** — a corruption-zero thinking host now exists |

The remaining thinking question is the tournament's T2: on long-form document work —
where deliberation has room to matter beyond span shape — blind judges compare
thinking-on vs thinking-off at identical blocks. That is the one place thinking could
still earn its 5x cost.

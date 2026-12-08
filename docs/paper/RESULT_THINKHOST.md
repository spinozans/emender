# Thinking host + session archive: the chain gets captured — result (2026-12-06)

*Lane `thinkhost`: Qwen3-8B in thinking mode, greedy, 4096-token chain cap;
session archive indexed with the task material AND the chain as it grows
(virtual context); S3 commit regime. Receipt:
`/mnt/nvme2n1/erikg/emend/thinkhost/RECEIPT.md` (N=8/32 pairs, verdict stable:
8/8 same direction, A/A floor zero).* Partial: 24 session pairs still running.

## The verdict — context route stays closed, by a new mechanism

1. **The session archive changes final-answer accuracy — catastrophically for
   the worse.** Paired API-name recall 0.537 → **0.000**; 8/8 pairs flip the
   same direction (sign-flip floor: 0). Final answers: 17/20 frozen → 0/8.
2. **Every committed byte is verbatim-true (9,907/9,907) — and that is exactly
   the problem.** The chain quotes itself; the session archive contains the
   chain; so every self-quote is "verified" against the archive — circular.
   The S3 hard check passes perfectly while accomplishing nothing.
3. **Self-anchoring budget exhaustion.** No tight loops (top 8-gram ≤1.4% of
   positions) but aggregate loop8 0.90–0.95 (vs frozen 0.44–0.87) and 8/8
   chains cap at 4096 tokens **without reaching the answer rung**. The commits
   (≈1,200 per chain) crowd out the reasoning; the model fills its budget
   copying verbatim-true spans and never answers.

## The design error, stated plainly

The poison rule from `ctxindex` — **index the prompt/material, NEVER the
model's own output** — was known and measured (3:1 loop tail). This lane's
design (mine) indexed the chain as it grew, reasoning that S3's verbatim-truth
requirement would make own-output commits safe. It did not: **verification
against a self-inclusive archive is circular; "verbatim-true" is the wrong
criterion when the reference contains the self.** The poison rule is not
superseded by S3 — it is *reinforced*: truth-checking does not sublimate
scope-checking.

## What this licenses the paper to claim

- The context route for thinking hosts, **as configured here, is closed by
  measurement**: the archive captures the chain rather than supplying recall.
  The propose-verify hypothesis (the chain can argue with archive suggestions
  as text) fails at the emission level — commits happen in the
  LogitsProcessor, before any "reasoning" can arbitrate.
- The generation-safety law gains a boundary: verbatim-truth of committed
  bytes is **necessary but insufficient**; the archive's scope (material-only,
  never own output) is the load-bearing safety condition. S3's verification
  only protects against archives that cannot include the model's own words.
- **The honest open cell:** material-only session indexing (poison-rule
  compliant), chain never indexed — the product configuration ("read the
  novel first" without self-reference). Untested here; the failure above does
  not speak to it.

## Prediction grading

- (b) "zero degenerate loops, all commits verbatim-true" — half-right: truth
  held 9,907/9,907, but "no degeneration" is refuted in spirit (budget
  exhaustion is a new degeneration mode).
- (c) "modest positive on dependency-code, near-null on long-doc QA" —
  **refuted in the collapse direction**; task2 half still running.
- (d) "memory not ideas; no structural degeneration" — refuted: the archive
  captured the chain's structure entirely.

## Update — the compliant config (thinkhost2, assembled 2026-12-06)

Material-only scope (chain never indexed) removes the capture mode
(`copies=0` in every row) — **and the chain still collapses**: task1 final
answers 17/20 -> 6/20, API recall 0.537 -> 0.138; task2 12/12 -> 0/12, all
twelve capped at 4096 with loop8 0.952. The route is different, the
destination identical: **the byte-consistent MASK spends the chain's budget**
(mask share 0.94 of positions on task2). Two configs, two mechanisms, one
conclusion: **material-only scope is necessary but not sufficient — the mask
itself must go.** Every arm that blends loses (here, Kotava, LAMBADA scoring,
the Elo league); every arm that points-and-commits or stays silent wins or
ties. The pure-copy thinking arm (material-only + S3, no mask) is plan item E3
and remains the one untested combination.

## Final, complete (2026-12-08, all 64 arm-samples banked)

The chain-inclusive config finished overnight. Full paired result:

| task | final answers, frozen → session | paired | capped at 4096 | loop8 |
|---|---|---|---:|---:|
| task1 (dep code) | **17/20 → 0/20** | 0 gained / 17 LOST | 15% → **100%** | 0.571 → 0.838 |
| task2 (long-doc QA) | **12/12 → 0/12** | 0 gained / 12 LOST | 0% → **100%** | 0.402 → 0.953 |

API-name recall 0.537 → **0.000**. Not one item improved; 29 of 32 parallel
answers destroyed; every single chain spent its entire 4096-token budget
without producing an answer. The "material-only" config (previous section)
lost 13 of 20 and 12 of 12 — same direction, slightly less extreme, with the
mask rather than self-capture as the mechanism. **Both configurations are
catastrophic; the difference is only which mechanism consumes the budget.**

## RETRACTION (2026-12-08, after reading the actual generations)

**The accuracy numbers above are not a valid measurement of the archive, and
the task2 comparison is WITHDRAWN.** Reading the chains rather than the
metrics shows the session arm's text is *corrupted*, not degenerate:

| item | arm | text |
|---|---|---|
| qa01 | frozen | "Okay, let's try to figure out this question. The user is asking about the ctxindex lane's receipt in the Q2 protocol…" (clean) |
| qa01 | session | "ich is the **numberseduced** from the index bytes in the archive of **tracted ations** (2.7b MB). First step is to located the **relevantaryst**…" (fused words) |
| dep01 | frozen | terminates correctly with `def solve(...)` after 6,060 bytes |
| dep01 | session | one paragraph repeated **69x** to the cap (16,812 bytes, 26 distinct lines) |

**Cause (this lane's defect, ours):** the forcing path tests candidate tokens
with `consistent_ids(pred)` — byte-prefix consistency against the archive's
predicted bytes — with **no word/token-boundary state**. On a token-level host
this permits tokens that begin mid-word, so forced spans are recomposed without
their separators ("numbers" + "educed"). `tokfix` established the byte-level
version of this discipline for the byte host; this lane reused the machinery on
Qwen3-8B and did not re-derive the boundary guard.

**Consequences, stated plainly:**
1. The task2 half of the table above is invalid — it scored malformed text.
2. The task1 loop (69x) is a real degeneration and is consistent with the
   previously measured poison rule, but its 0/20 figure is contaminated by the
   same path and must not be quoted as an archive effect.
3. **"The mask itself must go" — my earlier conclusion — is now SUSPECT:** it
   may be measuring this glue defect rather than a property of masking. Any
   claim about the mask regime on token hosts requires a boundary-correct
   implementation first.
4. **Not affected:** the shipped S3 path (prompt-only scope, verified
   span-commit, byte-exact copy) which measured fidelity 1.000 and won the Elo
   league. It never forces mid-word token sequences; it commits verified spans.

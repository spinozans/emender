# RESULT — Phase 4: terminal work, the verification loop, the creative cell, and the loop

Five lanes, five pre-registered question sets, all receipts on nvme under
`/mnt/nvme2n1/erikg/emend/{phase4,train/loopgen}/`. Adversarial review verdict:
**OK with notes** — receipts match raw artifacts (recomputed independently);
caveats folded in below. Phase judge budget: 768/1000 scored calls spent
(verify 544, creative 224; tpilot/tmain mechanically graded, 0).

## First lines

- **TPILOT** (Qwen3-14B, 32-task screen): P-T1 SATISFIED-at-boundary — easy tier
  30.0% (3/10) at the band's upper edge (medium 8.3%, hard 0.0%); action
  hallucination 19.2% pooled (16.0% ex-artifact), highest on easy (39.8%).
- **TMAIN** (2×2 on the 16-task calibrated slice): **P-T2 FALSIFIED — thinking-on
  does not beat thinking-off; per the frozen rule, thinking is closed everywhere
  and the product ships without it.** Every arm solves exactly 4/16 = 25.0%
  [10.2, 49.5]; P-T3 archive null (p=0.69); P-T4 action-hallucination null
  (18.3% vs 19.9%, p=0.50). Thinking costs ~6.7× completion tokens.
- **VERIFY** (active hallucination-suppression loop): the mechanical verification
  is real, fast, cheap (4,727 `xsa mem` queries, 1.47 ms each, full audit
  trail, 0.5% of wall) — **and the revision pass does not obey it**: judged
  unsupported-claim rate moved −2.5pp (below the ~10pp instrument floor,
  P-V1 REFUTED); verified share of final claims 60.9% vs a 90% bar (P-V3
  REFUTED); quality not ruined (P-V2 SUPPORTED). **The frozen 8B host kept
  67% of mechanically-UNVERIFIED claims as fact.**
- **CREATIVE** (the untested thinking×creative cell): **NULL both ways** —
  creative continuation −0.44 [−1.10, +0.11]; grounded proposals +0.25
  [−0.51, +1.39] (underpowered at n=8). A/A floor clean.
- **LOOPGEN** (T7, trained loop vs single-consult): **SUPPORTED — loop-A64 bpb
  0.09103 vs single 0.46250 / volume-matched 0.46466 on PRESENT (Δ −0.37,
  120/120, p=0), at 8× consults / ~1.4× wall.** The volume-matched control
  isolates the mechanism: **the loop's value is refresh positioning, not block
  volume.** Trained silence FAILED on the loop model (absent +0.161 / partial
  +0.144 bpb) — ftread's silence does not transfer across training recipes.

## The thinking scoreboard (final, all four task shapes)

| cell | verdict |
|---|---|
| extraction (48 items, 8 cells) | null — EM 0.000 everywhere |
| grounded docwork (40 pairs, blind) | negative — −0.51 [−0.99, −0.08] |
| pure creative continuation (16 pairs) | null — −0.44 [−1.10, +0.11] (caveated) |
| grounded proposals (8 pairs) | null — +0.25 (underpowered) |
| terminal (16 tasks × thinking on/off) | null — 25.0% = 25.0%, 8 discordant pairs 4+/4−, p=0.64 |

Thinking costs 4.6–6.7× tokens everywhere measured. **It is closed everywhere
we have measured it. The product ships without it.** Any future case for
thinking requires fresh evidence in a cell no measurement here has reached.

## The archive story completes: task shape decides, not memory

The program's two positive archive results and its two nulls now line up as a
single statement about task shape:

- **Verbatim-use tasks (docwork, present continuation, present EM)**: gated-show
  wins 181:3; unsupported claims 20.8–45.3pp below no-store; present +3.33 EM;
  loop-A64 collapses continuation bpb 0.46→0.09. The frozen host converts shown
  bytes into output.
- **Action tasks (terminal, possession 100% by construction)**: task-start
  archive context does not move solve rates or action-hallucination
  (18.3% vs 19.9%), and **the agent never once consulted the on-demand lookup
  (0/32 archive runs)**. The information was possessed and shown; it did not
  convert into better acting.
- **Compliance tasks (verify loop)**: the store can mechanically name every
  ungrounded claim in ~ms; the frozen host keeps 67% of them anyway.

**The archive is used when the task is to reproduce what is shown, ignored
when the task is to act, and disobeyed when it is told what is false.**
Detection is solved everywhere; compliance is the wall — and the one measured
exception (ftread's trained silence, refusals 0.0%) shows the wall is a
frozen-host wall, not a law of nature. The loopgen result adds the second
genuinely open frontier: the loop model is loud (not silent) off-possession,
so the loop's −0.37 bpb is conditional on possession holding.

## Reviewer caveats (kept)

- Creative thinkon answers carried a stray `>` prefix (split-on-tag artifact)
  — the creative null is caveated; the thinking-closed conclusion rests on
  docwork (clean, CI-excluded), extraction (clean), and terminal (clean).
- TPILOT's slice is thin: 3/10 at the band edge (CI ~[7%, 65%]); TMAIN's
  control cell measured the slice's own base rate (25.0%) rather than
  assuming the screen's 30%.
- P-V2's BT orientation was not pinned in prereg; graded conservatively.
- TMAIN's 5th arm graded GAP: arm set frozen pre-measurement, and the loopgen
  model is an 8B adapter vs the 14B harness host.

## Process record

Nine transport deaths across the phase (stream body timeouts; a raw think
close-tag in any streamed output terminates the transport — five lanes died
on or around tag-byte echoes). Zero lost measurements: every death inherited
frozen predictions, runs, and receipts from disk; the parent fixed the
tag-parser test suite itself using char-code-built bytes so the fatal
sequence never traversed a stream. Detached PPID=1 discipline held throughout;
the vLLM server survived every parent-side failure.

## Open frontiers (unchanged, now sharper)

1. **Adjacent-material synthesis** — related-but-not-verbatim value remains
   unwon by every interface, frozen or trained.
2. **Compliance** — a host that obeys mechanical verification (the 67% number)
   or acts on shown structure (terminal 0-lookups) would flip two nulls; the
   ftread recipe proves silence is trainable, nothing yet proves obedience is.
3. **The loop off-possession** — refresh positioning is a measured winner
   where possession holds; a loop that goes quiet when it doesn't is unbuilt.
4. **Beyond-100 GB** — waiting on the 1.31 TB index build.

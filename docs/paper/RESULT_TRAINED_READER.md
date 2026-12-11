# The gap was representation, not use; training bought silence — not synthesis

Lane `ftread`: 20M-token LoRA fine-tune of Qwen3-8B on the read-use-ignore mixture
(45 % present / 25 % absent / 30 % mismatch), frozen comparator first at identical
match-local blocks, paired ids, sign tests, A/A. Bpb-primary reporting per the mid-wave
correction.

## Finding 1 — the biggest number belongs to the BLOCK FIX, not to training

Continuation, present stratum (truth in the store and in the block), bits/byte:

| arm | bpb |
|---|---:|
| no-store (frozen) | 0.7918 |
| **frozen + match-local blocks (gated)** | **0.0836** |
| frozen, head-1500 blocks (the generic2 shape) | Δ was **−0.0017** (nothing) on the same ids |
| trained + match-local blocks | **0.0247** |

With the right 1500 bytes, the FROZEN host converts reading into using at
**+0.7083 bpb [+0.6735, +0.7451], 120 W / 0 L, p = 1.5e−36** — no training required. The
"reads but does not use" conclusion was an artifact of showing the model the head of a
document when the continuation lived in its middle. Training sharpens the use (0.0836 →
0.0247, 3.4x closer to zero) but **the conversion itself was never broken.**

(Extraction EM stays 0.000 everywhere, frozen and trained, containment 16.9 % → 21.0 %:
that cell is formatting-dead without the span cue — the trim law, again, and the cue is a
per-host add-on, not part of the generic pipeline.)

## Finding 2 — partial possession was NOT won: training bought silence, not synthesis

The cell only training could plausibly win (truth absent, topically adjacent document
present):

| host | bpb delta vs no-store |
|---|---|
| frozen, always-show adjacent block | **−0.0140 harm**, p = 4.5e−05 |
| **trained** | **−0.0014, p = 0.71 — noise** (per-id 79 W / 40 L vs frozen, p = 0.00045) |

The trained model reliably ignores material that is adjacent-but-wrong — a real,
significant improvement over the frozen host — **but finds no positive value in adjacent
material either.** T3 as pre-registered ("trained > frozen > no-store on partial
possession") is REFUTED: the ordered positive chain did not materialize. Synthesis from
related-but-not-verbatim material remains the unwon case.

## Finding 3 — trained silence replaces the hand gate

| stratum | frozen always-show | trained |
|---|---:|---:|
| absent | −0.0138 (p = 7.3e−05) | **−0.0014 (p = 0.41)** |
| mismatch (unrelated block) | −0.0078 (p = 2.3e−05) | −0.0018 (p = 0.002) |
| refusals | 1.6 % | **0.0 %** |

The 30 % mismatch component of the training mixture worked exactly as designed: the
trained host ignores wrong blocks without any hand-written gate. **Learned silence is the
training product of this wave** — it does what the entity-coverage gate did, without the
gate.

## The corrected picture of the whole arc

| conclusion (earlier) | correction |
|---|---|
| "the frozen host reads but does not use" | **representation artifact** — with match-local blocks the frozen host uses the store at −89 % bits; T1 as worded measured the block shape, not the host |
| "only training can win partial possession" | training buys silence there, not value; **synthesis from adjacent material is genuinely open** |
| "the gate is a hand rule we must tune" | training replaces it (absent harm → noise, refusals 0 %) |
| EM 0.000 = the model cannot use blocks | EM 0.000 = **formatting**, as the trim law said; bpb on the same blocks collapses 0.79 → 0.08 |

## What remains genuinely open

1. **Adjacent-material synthesis** — the one cell no interface, frozen or trained, has
   won. It is the real research frontier of the possessed-corpus programme.
2. **The loop lane** (`loopgen`, still training) — whether consult-during-generation adds
   anything over one consult before it.
3. **Tournament T3** — blind judges on document work, where the trained reader gets its
   final test.

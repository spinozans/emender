# Kotava: the "never seen before" experiment — result (2026-12-06)

*Does attaching an archive of a language the host provably never saw make it
suddenly good at that language? Lane `kotava`, following the `unseenlang`
screen's GO verdict. Receipt: `/mnt/nvme2n1/erikg/emend/kotava/RECEIPT.md`.*

## Setup

Host: frozen Olmicro-2.7B (sha `0a81ef94…`), which produces **zero** Kotava
vocabulary free-form — Kotava is an a-priori constructed language, so nothing
transfers from the Romance pretraining distribution. Archive: 29.6 MB,
25,246 Kotava train documents (byte-exact v10 container, single-file route,
sha `3268393a…`), **cal excluded** (the first smoke exposed that an
in-container cal makes the gate fit measure memorization: λ → 0.998; fixed by
holding cal out). Test: held-out documents, disjoint from train and cal.
Four arms on identical rows; gate4 fitted on cal only.

## The verdict: no — and the sign is the other way

| arm | held-out bpb | vs frozen |
|---|---:|---:|
| frozen | 1.2908 | — |
| hybrid (shipped consult, fitted gate) | 4.2038 | **+226%** |
| S3-copy variant | 1.5538 | **+20.4%** |

Free generation: the shipped commit regime (λ≥½ ∧ depth-1024 ∧ LCP≥16)
committed **0 bytes on 0 of 25 held-out passages**; exact-continuation@120
stayed at the frozen host's 0/25. Off-support output is **byte-identical to
frozen** (identity rate 1.000, in-corpus 4-gram share 0.9631 in both arms).

## Why — the mechanism ledger

- **Cross-document redundancy in Kotava is shallow.** 92% of held-out
  positions answer only at rung 4 (short boilerplate); depth-1024 support
  exists at ~1.4% of positions. Kotava held-out text is *not* highly
  self-repeating across documents.
- **The gate is flat on Kotava.** The shipped features do not discriminate
  trust here: λ̄ = 0.646 fires λ≥½ at 99.2% of supported positions — a
  trusting constant, not a detector.
- **At shallow rungs the citation oracle forks.** The archive's
  cross-document top-1 byte accuracy is **0.646 — worse than the frozen
  host's 0.765**. Mixing toward a worse oracle at 92% of positions costs
  bits (mask@4: 1.489 vs host 1.29), and committed LCPs that fork away from
  the held-out document mask the true token catastrophically
  (copy@4: 249.7 bpb).

## The two headline findings

1. **The host beats the citation oracle out-of-corpus — on a language it
   never saw.** 0.765 vs 0.646 next-byte accuracy. The byte-level host
   generalizes character and word-shape structure from its Latin-script
   pretraining; the archive's shallow cross-document matches fork
   semantically. This is the two-kinds-of-knowledge result at its sharpest:
   outside the corpus's deep support, *generalization beats citation*, and
   a trusting mixture of the two is worse than either alone.

2. **The commit regime's safety held perfectly in the worst case for it.**
   On genuinely unseen text the regime stayed silent — no hallucinated
   Kotava, no false commits, byte-identity off-support. The deployment
   switch does exactly what it was designed to do: it never commits where
   the archive cannot verify. (In teacher-forced scoring it committed at
   92/36,086 positions, mostly forking — and even there, first-byte argmax
   lifted 0.413 → 0.815: the depth-1024 condition identifies genuinely
   supported positions, but continuation forks confirm the LCP rule is
   doing the safety work.)

## Controls

- Gate-zero **fails the literal bit-exact bar with a fully quantified bf16
  renormalization residue**: 2 ppm bpb, 1/36,086 argmax flips, 0 verdict
  flips — no archive leakage, documented per the stop-check discipline
  rather than silently trusted (the λ=0 path re-applies a log-softmax).
- Frozen arm reproduced bit-identically across two independent runs; no
  container/gate pairing mismatch anywhere (serve command lines verified).

## Prediction grading (pre-registered in the lane's PREDICTIONS.md)

- (a) lift 50–70%: **falsified** — sign reversed.
- (b) committed generation verbatim-true where host produced none:
  **falsified vacuously** — the regime commits nothing on unseen text.
- (c) exact-continuation from ~0 to substantial: **falsified** (0/25).
- (d) no grammar transfer off-support: **held** — byte-identity 1.000.

## What this licenses the paper to claim

- The post-cut and in-corpus gains are gains on text the mechanism can
  *verify*. They do **not** generalize to genuinely-unseen, weakly-redundant
  language material: **"never seen before" cuts both ways — the host never
  saw the language, and the archive never saw the held-out documents.**
- Capability-from-archive at the *task* level requires deep support
  (verbatim witnesses) or an archive that beats the host's own
  generalization — on small-corpus naturalistic text, neither holds.
- The product story is unaffected and now better-bounded: the archive is
  for **exact recall of material it holds** (prompt-indexed, session, or
  corpus-witnessed), not for teaching the model new domains wholesale.
- A new boundary for the deployment law: a fitted gate can be a *trusting
  constant* on out-of-distribution material — deployment should carry an
  OOD detector or fall back to the structural switch alone.

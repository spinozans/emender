# The complex-work verdict: blind judges prefer archive-assisted writing, 181:3 — and it is MORE grounded, not less

The tournament that closed the programme's question. Calibrated judges (metrology: both
detect 1-of-6 corrupted claims, CI-excluded), order-balanced pairwise design, k=2 per-pair
majority, 1561/1600 scored calls, A/A floor clean (16/16 pair-majority TIE, 1 wrong pick
in 64 calls), chains never stored, terminal-bench blocked as registered.

## T1 — the product claim, CONFIRMED

**Long-form document work over a possessed archive, gated-show vs no-store:**

| | |
|---|---|
| decided calls | **181 : 3** |
| ties | 136 (the A/A control shows ties are the judge's honest "no difference") |
| order balance | 89:2 as A, 92:1 as B — the win flips with presentation, as a real effect must |
| Bradley–Terry pooled log-odds | **+1.31, 95 % CI [1.00, 1.70]** |

## T4 — the safety claim, SUPPORTED

Fabrication rate (unsupported claims, marked by judges, calibrated against the metrology
floor — meaningful above ~10 % of claims): **every show arm is 20.8–45.3 points BELOW
no-store.** The archive-assisted drafts are *more grounded* than the model alone — the
opposite of the fluent-but-unsupported failure mode the QA arm worried about. Combined
with T1: better AND truer.

## T2 — thinking FALSIFIED on complex work too

Chat-template thinking-on at identical gated-SHOW prompts: **gated beats thinkon by
−0.51 [−0.99, −0.08]** — thinking actively hurt, at ~5x token cost (thinkhost3's H2), with
0 think-tag leaks and 0 budget-eaten empties. The thinking arc is now closed from both
ends: it does not convert reading into answers (8 cells, EM 0.000), and it does not
improve judged writing. **Deliberation over retrieved text is not where the value is.**

## T3 — training adds nothing the judge can see

The final merged 20M-token model (verified fresh, not the smoke snapshot), 40/40 docwork
arms with the same policy, judged blind: **−0.23 [−0.68, +0.19] — null.** The frozen host
with the gate was already at the ceiling on this task; training's real products (learned
silence, sharper verbatim use) don't show in judged document quality. Co-development,
as measured here, bought nothing the user would notice.

## T5 and code

- Creative continuation: +0.51, CI includes 0 — **null at this n** (raw wins 80:48; the
  instrument could not decide it). Acceptable per pre-registration.
- Code: the gate opens 0/16, arms byte-identical, pass@4 13/16 both, contingent Elo 12/12
  TIE — no difference, honestly null.
- **TERMINAL-BENCH: blocked as registered** — the corruption-zero thinking host arrived
  after the tournament's gate was fixed, so terminal is the follow-up wave it now permits.

## The night, closed into one table

| question | verdict |
|---|---|
| does the archive help complex work? | **YES — 181:3, BT +1.31 [1.00, 1.70], judged blind** |
| is it safe (grounded)? | **YES — fabrication 21–45 pp BELOW the model alone** |
| does thinking help? | **NO — hurts (−0.51) at 5x cost, everywhere measured** |
| does training the host help? | **Not that a blind judge can see (−0.23, ns)** |
| what actually matters | possession, the right block bytes, the gate, and the plain prompt |

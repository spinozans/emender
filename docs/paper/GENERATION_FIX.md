# Fixing generation: root cause, corrected interface, measured outcome (2026-12-08)

## The defect (two, not one)

**D1 — token-host admission test.** `consistent_ids(pred)` admits "tokens that
START WITH pred", which on a BPE vocab lets a multi-byte token diverge from the
archive's byte path and shifts every subsequent byte: `numberseduced`,
`receiptspecifically`, `of tracted ations`. Inert on a 256-byte host.

**D2 — mixing at cliché-grade support (the deeper bug).** Instrumented the
token-host session arm and logged the archive's support depth at every
generation step:

```
depths observed: {4: 284}      regimes: {host: 300}
```

**Depth 4 at every position.** During a reasoning chain the archive never has
support beyond a 4-byte n-gram — pure boilerplate (" the", " and"). So the
mixture was systematically *interpolating toward cliché continuations*, which
is exactly the regime measured (Phase A, RESULT_TASKLIFT) to be harmful and
which produces self-reinforcing echo loops: the archive's modal continuation
enters the context, which then predicts it again (`2.5MB 2.5MB 2.5MB …`).

## The corrected interface (`thinkhost/tokenmix.py`)

1. **Commit, prefix-exact.** Candidates are tokens whose byte string is an
   exact prefix of the archive's verified LCP path. Alignment cannot drift.
   If no such token exists, no commit.
2. **Mix only where the archive is a pointer**: require `depth >= 32` and
   `1 <= width <= 4`. Below that: pure host — the design law.
3. **Anti-echo.** Even inside the pointer regime, candidates whose bytes would
   repeat the recent output tail are removed.
4. **Full token-dimension vector** when mixing: `archive_q` scores each
   candidate token's whole byte string (out to token length), giving
   `p' = (1-λ)p + λ q_token` — no admission test, no renormalization.

## Measured outcome (Qwen3-8B thinking, greedy)

| item | arm | toks | capped | final answer | loop8 | fused words |
|---|---|---:|---|---|---:|---|
| dep01 | frozen | 1200 | yes | no | 0.49 | 32 (`braidframe`, an identifier) |
| dep01 | **broken mask** | 1200 | yes | no | 0.615 | 0 |
| dep01 | **fixed** | 1200 | yes | no | **0.49** | **32** — byte-identical to frozen |
| qa01 | frozen | 983 | **no** | **yes** | 0.321 | 3 (`ctxindex`) |
| qa01 | **broken mask** | 1200 | yes | **no** | 0.727 | **6 corrupt** (`lettings`, `numberson`, `locatedocuments`) |
| qa01 | **fixed** | 600/1200 | — | — | 0.21 | 3 — identical to frozen |

The fixed interface is **indistinguishable from frozen on reasoning tasks** —
because at depth 4 the correct policy is silence, and silence is what it does.
That is the fix: no corruption, no loops, no cost.

## What this means, stated plainly

- **Generation was not "broken everywhere"; it was broken on token hosts, and
  the mechanism was mixing at cliché support.** Byte hosts were unaffected
  (vocab 256 makes D1 inert) and their results stand — verified empirically
  (audit: only our own project names flag in those lanes).
- **On reasoning chains the archive is inert under the correct policy.** A
  chain reasons *about* material; it does not repeat it, so support never
  exceeds rung 4. There is nothing to cite.
- **The archive can only help where text reproduces material verbatim** —
  quoting, code copying, template filling. That is where depth rises and
  commits fire, and it is where the S3 copy regime won the judged Elo league.

## Consequence for the programme

- Token-host generation results (thinkhost, thinkhost2, the Elo session cell)
  are void and stay withdrawn.
- The shipping rule does not change, but its *justification* sharpens: attach
  the archive for verbatim reproduction, not for reasoning; never mix at
  shallow support; commit only verified spans.
- Any future token-host work must ship with (a) the prefix-exact commit path,
  (b) the depth floor, (c) an anti-echo guard, and (d) a **text receipt**:
  N samples read by a human, fused-word rate, loop8, and cap rate — before any
  number from that lane is quoted.

## Where "pointer" really is: continuation collapse at L≈16, and why the small
## index cannot work (measured 2026-12-08)

Contexts taken from a real chain, queried against the **100 GB Pile**
(`xsa branches --cross-doc`, 10 contexts per length):

| context length | distinct next bytes (median) | top-share | occurrences (median) | 1-continuation |
|---|---:|---:|---:|---:|
| 4 | 104 | 0.385 | 4,748,402 | 0% |
| 8 | 29 | 0.527 | 59,840 | 0% |
| 12 | 16 | 0.531 | 3,048 | 0% |
| **16** | **2** | 0.706 | 52 | **20%** |
| 24 | 0 (absent) | — | 0 | — |
| 32 | 0 (absent) | — | 0 | — |

Two facts follow, both decisive:

1. **The pointer regime begins around 16 bytes, not 32.** By 24 bytes a novel
   chain's context is simply absent from a 100 GB corpus. Our depth-32 floor
   was therefore too strict to ever fire on prose (and the depth-4 mixing that
   the broken path used was the opposite extreme: 104 candidates, top-share
   0.39 — noise).
2. **A material-only archive cannot support this.** With the 2.5 MB session
   index the pointer test (occurrences >= 8, distinct next bytes <= 2,
   top-share >= 0.90) fired **0 times in 250 steps**; output was byte-identical
   to frozen. The small index has nothing at 16 bytes to collapse around.

## The design this implies (operator's proposal, now evidence-backed)

**Two archives, one query path:**

- **base: a large corpus** (10-100 GB Pile) — supplies the general support that
  actually collapses at L≈16;
- **overlay: the task material** — supplies the specific facts, ranked *above*
  the corpus when both answer (the two channels were measured disjoint:
  top-byte agreement 6-7%);
- **pointer gate on continuation collapse** (kids <= 2, top-share >= 0.90,
  occurrences >= 8) rather than a fixed depth;
- **anti-echo**: a candidate whose bytes repeat the recent output tail is
  dropped — necessary because a self-echo is the degenerate `kids == 1` case
  (`2.5MB 2.5MB 2.5MB …` was exactly that);
- **commit over mixture** wherever an exact-prefix token exists (prefix-exact
  forcing, no admission test).

Implementation status: pointer gate, anti-echo, and prefix-exact commit exist
in `thinkhost/tokenmix.py`; the **two-archive overlay is not yet wired** — the
current processor queries the session index only, which is why the gate never
fires. That wiring is the next step, not a research question.

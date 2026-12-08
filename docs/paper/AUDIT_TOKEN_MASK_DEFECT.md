# Audit: does the `consistent_ids` defect touch our other results? (2026-12-08)

## The defect (exact)

`emend_gen/processor.py:164`

```python
def consistent_ids(self, pred):
    """Ids whose byte string does not contradict the predicted path: the
    tokens that are a PREFIX of `pred` plus the tokens that START WITH `pred`."""
```

- **Byte host (vocab 256)**: a permissive rule is inert. The only token that is
  a prefix of, or starts with, the predicted byte is that byte itself. The mask
  is therefore EXACT — emission reproduces the archive's byte path verbatim,
  and byte alignment cannot drift.
- **Token host (BPE)**: "starts with pred" admits every multi-byte token whose
  bytes begin with the predicted prefix. The chosen token can diverge from the
  archive's path mid-token, which shifts every subsequent byte — producing the
  observed misaligned spacing ("of tracted ations" for "extracted from …").

So the blast radius is exactly: **token-level hosts that force with the mask.**

## Verdict per result family

| family | host | mask in path? | affected |
|---|---|---|---|
| Olmicro ladder, postcut ladder/hosts, sizecurve, gatesize, recall, tailshape, ctxnovel, olmicheck, olmoladder, clichefloor, ladderacc, tasklift3 | Olmicro byte / OLMo-2 / Qwen (scoring only) | scoring only, and on byte hosts the rule is exact; token-host scoring lanes use no mask | **NO** |
| vocabgate, whitengate, nginject, ngmatch (probing/judging) | Qwen3-8B etc. | no masking in the scoring path | **NO** |
| gentest, charbyte, tokfix, confsamp, genpath, offswitch, ctxfeed, oogen, freshgen, gg64, kotava gen cell | Olmicro byte | mask YES but exact on byte vocab | **NO** |
| shipped S3 processor (prompt-only scope, verified span commit) | byte | commits verified spans, never forces mid-token | **NO** |
| **thinkhost** (chain-inclusive) | Qwen3-8B | mask YES | **YES — invalid** |
| **thinkhost2** (material-only) | Qwen3-8B | mask YES | **YES — invalid** |
| **elogen cell `th2-matonly`** | judged thinkhost2 text | — | **YES — verdict void** |

## What must be withdrawn or re-scoped

1. `RESULT_THINKHOST.md` accuracy numbers for both configs — withdrawn (already
   annotated in that file).
2. The conclusion **"the mask itself must go"** — re-scoped: what was measured
   is that mask forcing *with a permissive consistency rule on a token host*
   destroys output. Whether a boundary-correct mask is benign is UNTESTED.
3. The Elo league's `th2-matonly` line ("punished 0/16") — void; the text was
   corrupted. The other nine configs, and the league's winner
   (`freshgen-copyS3`), are unaffected.

## What is NOT affected, and why we can say so structurally

Every compression, scoring, recall, value-structure and generation result in
the programme ran on a **byte-level host**, where the permissive consistency
rule degenerates to the exact byte and alignment is preserved by construction.
That is a structural argument, not a stylistic one: with a 256-byte vocabulary
there is no multi-byte token in which to drift.

## Follow-up required before any further token-host work

`consistent_ids` must be re-derived for token hosts: a candidate token is
consistent only if its bytes EQUAL the predicted path prefix up to the token's
length (not merely start with it), and the emitter must track the byte offset
remaining in the current path so tokens cannot straddle a divergence. Until
that exists, no token-host generation result from this programme should be
believed — ours included.

## Empirical verification (2026-12-08, not just structural)

Detector: build a 59,504-word vocabulary from Pile head-100GB text plus the
frozen-arm chains; flag every token absent from it that splits into two real
words. Then read the flagged words rather than trusting the rate.

| lane | flagged rate | flagged words (examples) | verdict |
|---|---:|---|---|
| **thinkhost session** | 0.96% (878) | `answere`, `genepath`, `receiptspecifically`, `itssession`, `sesstion`, `rowser`, `theset` | **corruption** |
| thinkhost frozen | 0.00% (0) | — | clean |
| genpath | 5.6% (19) | `tokfix` x12, `deepseek`, `caches` | our identifiers — clean |
| gg64 | 3.8% (7) | `deepseek`, `crossref`, `freshcorpus` | our identifiers — clean |
| oogen | 1.9% (28) | `videocctv`, `trialled`, `nurseries` | normal words mis-split — clean |
| freshgen | 2.5% (8) | `crossref` x7, `deepseek` | clean |
| kotava | 4.0% (1) | `unseenlang` | our lane name — clean |
| tokfix / confsamp / charbyte / gentest | 0.16-1.6% | project names only | clean |

**Conclusion: the corruption is confined to the token-host lanes.** Byte-host
lanes produce text whose only "fusions" are our own project names and ordinary
compounds — the detector that catches 878 corruptions in thinkhost catches
none in them. The structural argument (256-byte vocabulary makes the
permissive prefix rule inert) is now confirmed empirically.

## What this does NOT excuse

The byte-host failures were real measurements of **our chosen policies**
(mask forcing, mixture interpolation), not pipeline corruption. But the
corrected interface in `thinkhost/tokenmix.py` — full token-dimension archive
distribution, prefix-exact commits, no admission test — has never been run.
Until it is, **no token-host generation result from this programme is valid**,
and the Elo league's session line must stay withdrawn.

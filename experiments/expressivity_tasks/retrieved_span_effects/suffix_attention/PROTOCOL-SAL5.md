# PROTOCOL SAL-5 — replication of X43/C14 consultation at 100 GB

**Registered before any measurement.** No role is drawn, no byte of any new
role is read, no gate is fit, until this file is committed.

## Why this experiment exists

X43's out-of-index evaluation (`x43_fork_resolved/RESULT_P100_OUT_OF_INDEX.md`)
measured, on 515,134 targets beyond byte 100 GB:

| arm | NLL (nats/byte) |
|---|---|
| `emender_consulted_off` | 2.352 |
| `emender_consulted_on` | **1.279** |
| paired gain | **1.073 nats/byte** |

The mechanism that produced it, from `PREREGISTRATION_C14_BYTE.md`, had three
parts, all of them load-bearing:

1. **A consultation at every position** — the index's full next-byte branch
   distribution (all counts + EOF) for that exact left context.
2. **A trained gate** — "confidence / log1p-context / log1p-support",
   fit on calibration, frozen before final test.
3. **Exact walk on deterministic support** — a context with nonempty
   single-byte support is *copied*, not softened; empty support abstains.

The SAL series has never run those three together. SAL-1/SAL-2 measured an
in-RAM ratio axis with no consultation at all. SAL-3 gave the transport counts
to the model as **one ungated softmax source** — no gate, no exact walk — and
found +0.00209 bpb (null). SAL-4 served a **static 512-byte prefix slot per 64
targets** — no per-position consultation, no gate, no exact walk — and found
+0.00768 bpb (positive but ~2 % of the zstd-dictionary copy channel's 0.388 bpb
on the same bytes).

So SAL-3 and SAL-4 are measurements of X43 **minus its actuators**, not
replications of it. This protocol is the replication.

## The claim under test

> On documents the archive contains, position-self-excluded, per-position
> consultation with a calibration-fitted gate and the exact singleton walk
> reduces bits per byte relative to the same host without consultation.

**Frequency is every byte.** One consultation per target position, no stride,
no sampling. This is affordable because the interval is maintained by rank
arithmetic per position (measured `xsa consult`: 3,472-5,218 positions/s on
this container, i.e. ~200-290 µs per byte). The expensive interface is
`xsa seeds`, whose cost is a *locate* per reported occurrence (~4,900 LF
steps); consultation needs no locate, so per-byte service is the cheap path.
Maintaining the suffix-automaton node incrementally along the stream
(extend-by-byte, then suffix links) is the intended index-side optimisation
and does not change anything measured here.

## Roles — fresh, document-disjoint, in-container

Drawn from the container registry, excluding **every** role of SAL-3 and SAL-4
(fit and probe of each), and excluding calibration/test overlap by
construction:

| role | documents | use |
|---|---|---|
| `fit` | 512 | host training only |
| `cal` | 128 | gate fitting only |
| `test` | 128 | scoring only, opened after the gate is frozen |

Split by document; no document appears in two roles. Salt:
`sal5-in-container-v1:`, rank-minimum (the campaign's standard role rule),
deduplication by first occurrence. Every access carries the X3-verified
`--exclude-source` position-self exclusion.

## Target positions

For every document of `cal` and `test`, every position with
`1 <= depth_in_doc <= 4096` contributes one target: the byte at that position,
predicted from the left context cut at the document base (≤1024 bytes), with
the position's own occurrence excluded. Targets are the bytes; no packing, no
crossing of document boundaries, vocabulary 256.

## Consultation payload

`xsa consult --container … --corpus … --windows … --output … --exclude-source`,
v3 rows: per position `hist` (256 counts), `width`, `eof`, `ctxlen`, flags.
Rows whose `boundary_exact` bit is clear are refused (fail closed), exactly as
the SAL-3 transport qualification requires. The pass is receipted with its
journal and row-file sha.

## Host

The SAL-3/C14 byte model (`SalLM`), 2 seeds (5751, 5752), 2048 updates on the
`fit` role, identical geometry and order across arms, TF32 off, CPU-side data.
The host is trained **before** any `cal` or `test` byte exists.

## Arms (scored on identical `test` targets)

| arm | definition |
|---|---|
| `dense` | host only |
| `consult` | consultation alone: `hist` normalised over bytes, `eof` as END mass, order-0 from the index, no host |
| `gated` | mixture `(1-λ)·p_host + λ·p_consult`, `λ` from the gate below |
| `gated_x` | `gated` plus the **exact singleton walk**: positions with nonempty single-byte support (`width > 0`, exactly one byte with count > 0, `eof == 0`) are copied at that byte; positions with empty support (`width == 0`) abstain to the gate's mixture |

### The gate (fit on `cal` only, then frozen)

Three features per position, exactly C14's family: `confidence = max_count/width`,
`log1p(ctxlen)`, `log1p(width)`. A logistic weight `λ = σ(w·x + b)` with
`w` (3) and `b` fit by minimising `cal` NLL of the mixture, on the **host's own
calibration NLL**, with `w`, `b` sealed as a receipt (sha) before any `test`
byte is read. The gate is fit twice, once per seed, against that seed's host.

## Decision rule (fixed now)

`gated_x − dense` on `test`, per seed, with a paired bootstrap CI over
documents:

* **REPLICATED** — CI excludes zero, both seeds agree in sign, and the gain is
  at least 0.05 bits/byte.
* **WEAK** — CI excludes zero, both seeds agree, gain < 0.05 bits/byte.
* **NOT REPLICATED** — otherwise (CI spans zero, or seeds disagree).

The X43 magnitude (1.073 nats/byte ≈ 1.55 bits/byte) is reported for
comparison but is **not** the bar: X43 was one seed with no CI, on a different
host and a different index composition, and its own document flags that the
in-region/out-of-index difference is operational rather than identified. The
bar here is a directional, CI-clear, two-seed replication on document-disjoint
in-container text.

Strata reported with exact denominators: total; **singleton support**
(the exact-walk stratum); **fork** (`width > 1`); **empty support**
(`width == 0`, the abstain stratum); nonempty-zero-target.

## Honest controls

* `consult` alone is reported, so a gain that is fully explained by the index
  without the host is visible.
* `gated` without the exact walk isolates the walk's contribution.
* zstd-3 plain and zstd-3 + full-100 GB dictionary on the same test bytes, as
  in SAL-4, so the copy-channel reference is on the page next to the model's.

## Budget and discipline

Cap 3,000 card-s (consult and gate fitting are CPU; the GPU only trains the
hosts and scores). Staged leases on GPUs 0/1, no automatic retry, every stage
root-caused and receipted, charges from sealed lease evidence. The `test` role
is opened once, after the gate receipt exists, and scored once. Failure
continues under a new stage name; nothing is silently retried.

## Amendment 1 (registered before any role was drawn)

**Host.** The host is a compact causal byte transformer implemented in
`sal5.py` (`Host`): 128 wide, 4 pre-norm attention blocks, learned positions,
causal context ≤ 2048 bytes (`CTX=2048`, `STRIDE=1024`), trained on the fit
role only, 2048 updates, AdamW 3e-4, two seeds (5751, 5752), identical order.
It is **not** `SalLM`. Reason: the arms mix host and consultation *per
position*, which needs each position's model distribution; `SalLM`'s interface
is coupled to the SAL-3/4 pack (per-window m/h tensors and a 64-target
layout), and reconstructing per-position model probabilities through it would
add a second, unrelated source of error to the thing being measured.

This is a deviation from the registered text and is recorded as one. It does
not touch the mechanism under test: the gate mixes two distributions and the
exact walk copies deterministic support, both of which are host-agnostic. All
cross-arm comparisons are within this host, so the contrast remains paired.

**Consultation spine** is 1024 bytes (C14's budget), cut at the document base;
the host's causal context is independent of it and is never given the
consultation.

**The gate** is fit by L-BFGS on the calibration split against the mixture
NLL, per seed, over the three registered features standardised on
calibration; the fitted weights are sealed with their sha before the test
marker is touched.

**Strata** are computed from the consultation rows only (support width, EOF),
never from the test targets, so stratum membership cannot leak a label.

## Amendment 2 (before host training, after the consult receipts)

**Boundary-inexact rows abstain.** The consult receipt for `cal` reports
523,706 `boundary_exact_rows` and **582** `boundary_inexact_rows` (flag bit 4,
the boundary-UNAWARE conflated answer). "Fail closed" means those 582
positions are **excluded from every consultation-derived quantity** — arm,
gate feature and stratum alike — and answered by the host alone. The pass
itself is not discarded: 99.89 % of positions carry exact answers, and the
counts are receipted. No other row is dropped, and no inexact row is used.

Measured on this container: consult `cal` 12,476 positions/s, `test`
comparable — the per-byte frequency is real, and the interface is the cheap
one.

## Amendment 3 (before any test byte is scored)

**Evaluation alignment.** Each document is scored in `STRIDE=1024` chunks; for
chunk starting at position `a` the model reads up to `CTX=2048` bytes ending at
`a+1024` and its **last 1024 outputs** are the positions `a+1 … a+1024`, each
carrying the causal context the geometry declares. A CPU check asserts that the
target recorded at position `p` is byte `b[p]` for every document and every
chunk (alignment PASS), so the four arms are compared at identical positions.

The sealed host weights are unchanged; this amendment fixes only which
positions the *scorer* records.

## Amendment 4 (registered before the test role is scored)

**The consultation is a DEPTH LADDER with backoff — this is C14's mechanism
and the SAL-5 first version omitted it.**

`xsa consult` answers exactly one context length and has no backoff
("no backoff, no second context length"), and `--left` is a *flag*, not a
windows-file field. A single deep pass therefore consults an almost empty
index. Measured on the `cal` role (524,288 positions, spine cut at the
document base, position-self-excluded), support width > 0 at:

| spine depth | positions with support |
|---|---|
| 1024 | **6.88 %** |
| 32 | 23.29 % |
| 16 | 75.74 % |
| 8 | 98.40 % |
| 4 | 100.00 % |

`test` (not yet scored): 24.36 / 76.52 / 98.45 / 99.99 %.

SAL-5 now serves the ladder `DEPTHS = (1024, 32, 16, 8, 4)` for both roles and
**telescopes**: at each position the deepest depth with nonempty support is
used, and the position abstains only when the whole ladder is empty. The gate
features are that depth's `confidence`, the *log1p of the depth actually used*
(C14's log1p-context) and `log1p(width)`.

This single omission is the likely explanation for the whole SAL series'
small effects: at a fixed deep spine the index is empty at ~93 % of positions,
so there was nothing to consult and no gate could have helped.

Every pass is receipted per depth (`consult-<role>-d<d>.json`), and the census
above is sealed in `complete.json`.

## Amendment 5 (before the result was read: scoring defects and their fix)

Four defects were found in the scoring tail after `document-losses.npz` had already been
written and **before** any result number was published. None of them changes a stored loss;
all of them change how the stored losses are summarised, so they are recorded here rather
than in the result.

1. **`zstd_price` never ran.** `sal5.zstd_price` called `sal3.dict_bytes()`, which *returns a
   provider function* rather than the bytes, so `zstd -D <function>` raised `TypeError` and
   stage `run6` died at step 5 with `complete.json` unwritten. Fixed: the provider is called,
   and a non-bytes return is refused by type.
2. **The contrast sign convention was inverted.** `quality()` computed `arm − dense`, so a real
   improvement printed as a negative number and `primary_positive` read false regardless of the
   evidence. Fixed to the SAL-4 convention: `gain = loss(baseline) − loss(arm)`, positive means
   the arm needs fewer bits. `decision` now states the registered rule's outcome
   (`REPLICATED` / `WEAK` / `NOT REPLICATED`) rather than a boolean.
3. **The headline table did not share a denominator.** The 48 empty-support positions carry
   `NaN` for `consult`/`gated`/`gated_x` (registered abstention) but are finite for `dense`, so
   a plain `nanmean` scored `dense` on 524,288 positions and the consulted arms on 524,240.
   Fixed: the headline bpb and every contrast are computed on the **paired set** (the positions
   where all arms are finite), the abstention rule is asserted to be exactly `width == 0`, and
   each arm's own-support figure is kept beside it, labelled for reference only.
4. **The scoring tail is re-landed from the stored artefact, not re-measured.** `sal5seal.py`
   reads `document-losses.npz` and `gate.json`, re-asserts their shapes and sha, recomputes
   `quality`, and prices the reference codec on the same test bytes step 5 would have used. It
   opens no role, refits nothing, and spends zero card-seconds. The stored losses are
   byte-identical to those step 4 wrote; the sha of both inputs is recorded in the receipt.

The `zero_target` stratum reports `Mean of empty slice` warnings because no position in this
population has nonempty support with a zero-count target; its denominator is 0, so its numbers
are omitted rather than reported as NaN.

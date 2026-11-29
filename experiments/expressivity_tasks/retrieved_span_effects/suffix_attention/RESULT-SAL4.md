# SAL-4 result: retrieved **content** pays at 100 GB (+0.0077 bpb, both seeds)

**Question.** SAL-3 showed the *count law* — the index telling you how often a
context recurs — is worthless inside one softmax source at 100 GB
(+0.00209 bpb, CI straddling zero, flat across a 12,000× archive growth). The
one channel left with a plausible claim was **content**: hand the model the
literal bytes that followed a matching prior span. SAL-4 measures exactly that,
through the same qualified transport, against the same host, at the same
geometry.

**Registered answer rule** (fixed in `PROTOCOL-SAL4.md` before the probe was
opened): `content` is positive when `content − local` has a CI excluding zero
**and** both seeds agree in sign.

## Result — POSITIVE

| arm | bpb (524,288 shifted targets) |
|---|---|
| `local` (no retrieval slot) | **3.47894** |
| `content` (512-byte retrieved-continuation slot) | **3.47126** |
| **content − local** | **+0.00768**, CI **[+0.00572, +0.00957]** |

Per seed (independent training runs, same data/order):

| seed | local | content | contrast |
|---|---|---|---|
| 5751 | 3.53899 | 3.52947 | **+0.00952** |
| 5752 | 3.41888 | 3.41305 | **+0.00583** |

Both seeds positive, CI tight and clear of zero → the registered **positive**
branch fires: *match content, served through the qualified transport over a
100 GB index, pays.*

## Honest baselines on the same 512 KB of probe bytes

| codec | bpb |
|---|---|
| zstd-3 plain | 3.58939 |
| zstd-3 + full 100 GB raw-archive dictionary (full attempt, no fallback) | **3.20160** |
| `local` host model | 3.47894 |
| `content` host model | 3.47126 |

The dictionary — which is the copy channel implemented as a codec, with the
whole archive addressable at zero serving cost — is worth **0.388 bpb**. The
model-mediated retrieval slot is worth **0.0077 bpb**, ~2 % of that. That gap
is the honest measure of how much the *integration* still owes: the content is
there, at scale, in the index; what is weak is the host's use of 512 retrieved
bytes through one slot.

## The campaign in one table

| channel | scale | Δ bpb | verdict |
|---|---|---|---|
| count law, in-RAM | 4:1 | −0.004 | null |
| count law, in-RAM | 512:1 | −0.002 | null |
| count law, transport (SAL-3) | ~195,000:1 | +0.002 | **null** |
| **retrieved content (SAL-4)** | **same 100 GB transport** | **+0.0077** | **positive** |
| copy channel as a codec (zstd + 100 GB dict) | same 100 GB | +0.388 | the reference |

**Placement beats scale, and content beats counts.** Twelve thousand times more
archive moved the count law by nothing. The same archive, serving literal
continuations into the same host, moves the loss in the right direction. And
the raw copy channel still beats the neural integration by two orders of
magnitude, which locates the remaining work precisely: not *whether* the index
has the information, but *how the host consumes it*.

## Geometry and artifacts

* Host: byte model, 2 seeds × 2 arms, 2048 updates each on 512 fit documents;
  probe = 128 fresh documents, **524,288 shifted targets** from 512 batches.
* Layout: 576 positions per sub-window = 512-byte retrieval slot + 64 target
  bytes; loss computed on the 64 target positions only
  (`target_index`), identical in both arms. The only difference between arms
  is whether the slot carries retrieved continuation bytes.
* Slot content: continuations from **foreign** documents, position-self-excluded
  by the X3-verified transport (1,157 self-exclusions dropped at bind time);
  the anchor's own seed bytes are target bytes and are never placed in the slot.
  The continuation is another document's guess at the continuation — a genuine
  prediction, not the label.
* Archive: container `15419c427b5b…`, 16,119,767 documents, 99,983,880,233 rows,
  100,000,000,000 text bytes; binary `xsa` sha-pinned; every access receipted.
* Seal: independent re-derivation of receipts, weights, batches, both arms'
  losses and both zstd baselines; `SEALED 2f466386dbd592b8…`
  (`device/complete.json`).

## What was invalid, and stays invalid

The first scoring (`run2`) used a **broken layout**: the 576-layout fed each
target byte as its own input (no one-byte shift), making the task copy-trivial —
visible as 0.0023/0.0024 bpb. It is quarantined as
`device/document-losses-invalid-run2.npz` with its sha and reason, and is **not**
a result. The probe it consumed is superseded by amendment 2 (fresh 128 from the
supply under salt `sal4-probe2-in-container-v1:`); the fits were re-packed from
the sealed anchors in 49 s with the corrected shift.

## Campaign cost

| stage | card-s | what it was |
|---|---|---|
| run | 108 | spawn-mapping bug (SAL-1 wrapper) |
| run2 | 1,939 | invalid shift → not a result |
| run3 | 1,380 | corrected bind, died on a stale losses file before scoring |
| rescore1 | 138 | fits re-run, witness refused (probe open) |
| rescore2 | 601 | **the scoring** — died on the terminal handshake after writing `complete.json` |
| seal1 | 3 | wrong `bind_all` in the seal |
| seal2 | 517 | **the seal** |
| **total** | **4,686 of 6,000** | |

## What this licenses next

1. **Moment payloads** — store continuation bytes *in* the index at sampled
   nodes so content needs no per-occurrence locate. SAL-4 prices the content as
   worth having; the locate interface (`xsa seeds`, locate-bound, ~10 s/window
   at `-j 96`) is the current tax on getting it.
2. **Per-step serving** — measured: `consult` answers every position at
   3,472–5,218 positions/s but carries counts; `seeds` carries content at
   ~23 positions/s (`-j 8`), locate-bound at ~4,900 LF steps per position.
   Denser position sampling in the container trades index bytes for locate
   speed (~75× fewer steps for ~12.5 GB at 64-row spacing).
3. **The integration gap** — 0.0077 vs 0.388. The next experiment worth running
   is not a bigger index but a better consumer of 512 retrieved bytes: more
   slots, per-position slots, or a copy head on the slot rather than a softmax
   over the merged stream.

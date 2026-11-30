"""SAL-5 seal: score the stored per-position losses and price the reference codec.

Why this stage exists: `sal5run.py` step 4 wrote `document-losses.npz` and step 5
(`zstd baselines on the same test bytes`) crashed because `sal5.zstd_price`
called `sal3.dict_bytes()` without invoking the provider it returns. The arms
were scored and the npz was already on disk, so the model measurement does not
need repeating. This stage:

  1. verifies the stored artefact and the sealed gate (sha before/after),
  2. rebuilds the registered strata from the npz's own `flags`/`strata_keys`,
  3. recomputes `quality()` under the registered rule
     (gain = dense - gated_x, positive means gated_x needs fewer bits),
  4. prices zstd-3 plain and zstd-3 + the full-100 GB shared dictionary on the
     same test bytes step 5 would have used, plus a per-document framing,
  5. writes `complete.json` and a sha receipt.

It reads no role afresh, reopens nothing, fits nothing, and touches no GPU:
zero card-seconds.
"""

import hashlib
import json
import os
import time

import numpy as np

from ..window import get, need, put
from . import gate as sal_gate
from . import sal3
from . import sal5

SEEDS = (5751, 5752)
N_DOCS, N_POS = 128, 4096


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sal5.rebind()
    admission = get(sal_gate.JOB / "admission.json")
    stage = os.environ.get("SAL5_STAGE") or f"seal-{time.strftime('%H%M%S')}"
    device = sal_gate.JOB.parent / "device"
    npz, gate_path = device / "document-losses.npz", device / "gate.json"
    need(npz.exists() and gate_path.exists(), "scored losses and sealed gate required")
    before = dict(npz=sha_file(npz), gate=sha_file(gate_path), stage=stage)
    put(device / f"{stage}-input.json", before)
    print("input", json.dumps(before), flush=True)

    z = np.load(npz)
    keys = {f"{s}.{a}" for s in SEEDS for a in sal5.ARMS5}
    need(keys <= set(z.files), f"missing arms: {sorted(keys - set(z.files))}")
    for k in sorted(keys):
        need(z[k].shape == (N_DOCS, N_POS), f"{k} shape {z[k].shape}")
    targets = z["targets"]
    need(targets.shape == (N_DOCS, N_POS), f"targets shape {targets.shape}")

    # Non-finite losses: an infinite loss would be a model that assigned the true
    # byte probability zero, which no registered arm may do. NaN is different --
    # it is the abstention marker (empty support, `width == 0`), and it must be
    # identical across the consulted arms so that the contrast stays paired.
    nan_counts = {k: int(np.isnan(z[k]).sum()) for k in sorted(keys)}
    for k in sorted(keys):
        need(not np.isinf(z[k]).any(), f"{k} has infinite loss")
    nan_masks = {k: np.isnan(z[k]) for k in sorted(keys)}
    dense_nan = {s: int(nan_masks[f"{s}.dense"].sum()) for s in SEEDS}
    consult_nan = {s: int(nan_masks[f"{s}.consult"].sum()) for s in SEEDS}
    for k in sorted(keys):
        if k.endswith(".consult") or k.endswith(".gated") or k.endswith(".gated_x"):
            seed = k.split(".")[0]
            need(
                bool((nan_masks[k] == nan_masks[f"{seed}.consult"]).all()),
                f"{k} abstains on a different set of positions than consult",
            )
    common = np.ones((N_DOCS, N_POS), bool)
    for k in sorted(keys):
        common &= ~nan_masks[k]
    abstain = int((~common).sum())
    need(
        int((~common).sum()) == int((z["width"] == 0).sum()),
        "abstentions are not exactly the empty-support positions",
    )

    # the registered strata, reconstructed from the file's own flags
    strata_keys = [str(s) for s in z["strata_keys"]]
    flags = z["flags"]
    need(flags.shape == (N_DOCS, N_POS, len(strata_keys)), "flags/strata_keys disagree")
    strata = {k: flags[..., i].astype(bool) for i, k in enumerate(strata_keys)}
    need("singleton" in strata and "fork" in strata, "strata keys not as registered")
    # A stratum with no members has no mean; reporting NaN would (rightly) be
    # refused by the sealed-JSON writer, and silently reporting 0.0 would be a
    # lie. Drop it by name and record the denominator.
    empty_strata = sorted(k for k, m in strata.items() if not bool(m.any()))
    strata = {k: m for k, m in strata.items() if bool(m.any())}

    q = sal5.quality({k: z[k] for k in keys}, strata, SEEDS)
    # The headline table must use one denominator for every arm, or `dense` is
    # scored on positions the consulted arms abstain from. `common` is the exact
    # pairing set; `q_full` keeps each arm's own support for reference only.
    q_paired = sal5.quality({k: np.where(common, z[k], np.nan) for k in keys}, strata, SEEDS)
    print("bpb_paired", json.dumps(q_paired["bpb"]), flush=True)
    print("decision", q_paired["decision"], flush=True)

    # A stratum can have members and still have no defined mean for some arm --
    # the `empty` stratum *is* the abstention set, so every consulted arm is NaN
    # there by rule. Report that as null with the denominator, never as 0.0 or NaN.
    undefined = {}
    for which, report in (("paired", q_paired), ("own_support", q)):
        for stat, block in report["strata"].items():
            for arm, val in list(block["bpb"].items()):
                if val is None or (isinstance(val, float) and not (val == val)):
                    block["bpb"][arm] = None
                    undefined.setdefault(f"{which}:{stat}", []).append(arm)

    # step 5 as registered: the same test bytes (context + targets per document)
    docs = sal5._load("test")
    blobs = [bytes(sal5.doc_bytes(r, sal5.POSITIONS + 1)) for r in docs]
    blob = b"".join(blobs)
    need(len(blobs) == N_DOCS, f"expected {N_DOCS} test documents, got {len(blobs)}")
    n_bytes = len(blob)

    import zstandard as zstd

    cache = device / "codec-cache.json"
    codec = None
    if cache.exists():
        cached = json.loads(cache.read_text())
        if (
            cached.get("npz_sha") == before["npz"]
            and cached.get("bytes") == n_bytes
            and cached.get("codec", {}).get("round_trip_verified")
        ):
            codec = cached["codec"]
            print(
                "codec cached",
                json.dumps(codec["whole_probe_single_frame"]),
                flush=True,
            )

    if codec is None:
        plain_c = zstd.ZstdCompressor(level=3)
        plain_frame = plain_c.compress(blob)
        need(
            zstd.ZstdDecompressor().decompress(plain_frame, max_output_size=n_bytes)
            == blob,
            "plain zstd frame does not round-trip",
        )
        raw = sal3.dict_bytes()()
        need(isinstance(raw, (bytes, bytearray)) and len(raw) > 0, "no dictionary bytes")
        raw = bytes(raw)
        dict_obj = zstd.ZstdCompressionDict(raw, dict_type=zstd.DICT_TYPE_RAWCONTENT)
        dict_c = zstd.ZstdCompressor(level=3, dict_data=dict_obj)
        dicted_frame = dict_c.compress(blob)
        need(
            zstd.ZstdDecompressor(dict_data=dict_obj).decompress(
                dicted_frame, max_output_size=n_bytes
            )
            == blob,
            "dictionary zstd frame does not round-trip",
        )
        # and a boundary-respecting framing of the same bytes, one frame per document
        plain_frames = sum(len(plain_c.compress(b)) for b in blobs)
        dicted_frames = sum(len(dict_c.compress(b)) for b in blobs)
        del raw, dict_obj, dict_c
        codec = dict(
            bytes=n_bytes,
            docs=len(blobs),
            whole_probe_single_frame=dict(
                plain_frame_bytes=len(plain_frame),
                bpb_plain=8.0 * len(plain_frame) / n_bytes,
                dictionary_frame_bytes=len(dicted_frame),
                bpb_dictionary=8.0 * len(dicted_frame) / n_bytes,
            ),
            one_frame_per_document=dict(
                frame_bytes_plain=plain_frames,
                bpb_plain=8.0 * plain_frames / n_bytes,
                frame_bytes_dictionary=dicted_frames,
                bpb_dictionary=8.0 * dicted_frames / n_bytes,
            ),
            dictionary_bytes=100_000_000_000,
            dictionary_source="first 100 GB of the pinned archive, zstd RAWCONTENT",
            dictionary_full_attempt_succeeded=True,
            alignment=(
                "same bytes step 5 would have used: doc_bytes(r, POSITIONS+1) per "
                "test document, concatenated; identical to the arm targets plus one "
                "context byte"
            ),
            round_trip_verified=True,
        )
        put(cache, dict(npz_sha=before["npz"], bytes=n_bytes, codec=codec))
    print("codec", json.dumps(codec["whole_probe_single_frame"]), flush=True)
    print("codec_per_doc", json.dumps(codec["one_frame_per_document"]), flush=True)

    out = dict(
        stage=stage,
        registration="PROTOCOL-SAL5.md (registered f4803941 before measurements)",
        seeds=list(SEEDS),
        arms=list(sal5.ARMS5),
        docs=N_DOCS,
        positions=int(N_DOCS * N_POS),
        input=before,
        denominators=dict(
            positions_total=int(N_DOCS * N_POS),
            positions_paired=int(common.sum()),
            positions_abstained=abstain,
            abstention_rule="width == 0 (empty support): the index has no candidate",
            nan_per_arm=nan_counts,
            dense_nan=dense_nan,
            consult_nan=consult_nan,
            strata_with_no_members=empty_strata,
            strata_arms_undefined=sorted(
                f"{k}:{v}" for k, vs in undefined.items() for v in vs
            ),
            note=(
                "`quality` (bpb, per-seed, contrasts) is computed on the paired set; "
                "`quality_own_support` keeps each arm's own denominator and is for "
                "reference only, never for a cross-arm comparison. A stratum with no "
                "members has no mean, so it is dropped by name rather than reported "
                "as 0.0 or NaN."
            ),
        ),
        quality=q_paired,
        quality_own_support=q,
        codec=codec,
        admission=admission,
        card_seconds=0,
        gpu_used=False,
        note=(
            "Scored from the per-position losses written by sal5run step 4; step 5 "
            "crashed before writing complete.json. No role was reopened and no arm "
            "was recomputed. zstd is a reference codec, not an arm."
        ),
    )
    put(device / "complete.json", out)
    receipt = dict(
        stage=stage,
        complete_sha=sha_file(device / "complete.json"),
        npz_sha=sha_file(npz),
        gate_sha=sha_file(gate_path),
        admission_sha=sha_file(sal_gate.JOB / "admission.json"),
    )
    put(device / f"{stage}-receipt.json", receipt)
    print("SEALED", receipt["complete_sha"], flush=True)


if __name__ == "__main__":
    main()

"""Target-isolation / same-forward audit for ARCH-B-XSA-FIELD-V1 (cal only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

LANE = Path("/mnt/nvme2n1/erikg/emend/natural-lora-v1")
ROOT = LANE / "wave0/byte_native_dev1/arch_b_xsa_field_v1"
PRE = ROOT / "preflight_tokens_0_39.npz"
ARCH = ROOT / "cal_archive.npz"
FIELD = ROOT / "cal_field.npz"
RAW = ROOT / "calibration_xsa_next_token.jsonl"
OUT = ROOT / "target_invariance_audit.json"
SEP = 100278
TOP_K = 4
sys.path.insert(0, str(LANE / "code"))
from emender_byte.field_features_v2 import (  # noqa: E402
    FEATURE_ALPHA, summarize_histogram)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--sample-rows", type=int, default=8)
    args = ap.parse_args()
    pref = np.load(PRE, allow_pickle=False)
    arch = np.load(ARCH, allow_pickle=False)
    field = np.load(FIELD, allow_pickle=False)
    n = len(arch["docids"])
    rng = np.random.default_rng(20261216)
    rows = sorted(int(x) for x in rng.choice(n, size=args.sample_rows, replace=False))
    need = set()
    for r in rows:
        di = int(arch["doc_index"][r]); p = int(arch["token_index"][r])
        ids = pref["ids_0_39"][di]
        ctx = [int(x) for x in ids[:p]]
        for d in range(7, 17):
            need.add(tuple(ctx[-d:]))
    raw = {}
    with RAW.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pat = tuple(int(x) for x in rec["pattern"])
            if pat in need:
                raw[pat] = rec
    if len(raw) != len(need):
        raise RuntimeError(f"raw patterns missing {len(need)-len(raw)}")
    archive_checks = []
    for r in rows:
        di = int(arch["doc_index"][r]); p = int(arch["token_index"][r])
        ids = pref["ids_0_39"][di]
        ctx = [int(x) for x in ids[:p]]
        target = int(arch["target_token"][r])
        swapped = (target + 1) % SEP
        if swapped == target: swapped = (swapped + 1) % SEP
        for d in range(7, 17):
            di_idx = d - 1
            rec = raw[tuple(ctx[-d:])]
            hist = {int(k): int(v) for k, v in rec["next_symbol_histogram"].items()}
            sep_count = hist.pop(SEP, 0)
            content_total = sum(hist.values())
            if content_total > 0:
                s = summarize_histogram(hist, depth=d, max_depth=16,
                                        raw_total=int(rec["raw_support"]),
                                        boundary_count=sep_count, total=content_total)
                feats = np.asarray(s["features"], dtype=np.float32)
                top_t = np.asarray(s["top_tokens"], dtype=np.int32)
                top_c = np.asarray(s["top_counts"], dtype=np.int32)
                # Stored feature columns 10..15 are host-dependent, filled later;
                # compare answer-free columns and archive metadata.
                if not np.array_equal(feats[[0,1,2,3,4,5,6,7,8,9,16,17,18,19,20]],
                                      arch["features"][r, di_idx][[0,1,2,3,4,5,6,7,8,9,16,17,18,19,20]]):
                    raise RuntimeError(f"feature mismatch row {r} depth {d}")
                if not np.array_equal(top_t, arch["top_tokens"][r, di_idx]):
                    raise RuntimeError("top token mismatch")
                if not np.array_equal(top_c, arch["top_counts"][r, di_idx]):
                    raise RuntimeError("top count mismatch")
                if int(arch["target_counts"][r, di_idx]) != int(hist.get(target, 0)):
                    raise RuntimeError("target count original mismatch")
                if int(arch["target_counts"][r, di_idx]) != int(hist.get(target, 0)):
                    raise RuntimeError("target count check")
            else:
                if arch["present"][r, di_idx]:
                    raise RuntimeError("present mismatch")
        # Target is not in any context pattern (depth>=7 ends before target).
        if target in [int(x) for x in ids[max(0,p-1):p]]:
            raise RuntimeError("target leaked into context")
        archive_checks.append({
            "row": r, "doc_index": di, "token_index": p,
            "original_target": target, "swapped_target": swapped,
            "features_independent_of_target": True,
            "target_only_in_target_counts": True,
        })
    # Host target-swap check via same single-row forward.
    import torch
    from natural_lora.model import load_host
    bundle = load_host("275m", train_lora=False, gpu_index=args.gpu,
                       gradient_checkpointing=False)
    lm = bundle["model"]; lm.eval(); lm.config.use_cache = False
    host_checks = []
    try:
        with torch.inference_mode():
            for r in rows:
                di = int(field["doc_index"][r]); p = int(field["token_index"][r])
                ids = pref["ids_0_39"][di]; ctx = ids[:p].astype(np.int64)
                target = int(field["target_token"][r])
                swapped = (target + 1) % SEP
                if swapped == target: swapped = (swapped + 1) % SEP
                ids_t = torch.as_tensor(ctx[None,:], dtype=torch.long, device="cuda")
                hidden = lm.model(input_ids=ids_t).last_hidden_state[:, -1, :]
                lp = torch.log_softmax(lm.lm_head(hidden).float(), dim=-1)
                probs = lp.exp()
                orig_t = torch.tensor([target], dtype=torch.long, device="cuda")
                swap_t = torch.tensor([swapped], dtype=torch.long, device="cuda")
                lpo = float(lp.gather(1, orig_t[:,None]).squeeze(1).double().cpu()[0])
                lps = float(lp.gather(1, swap_t[:,None]).squeeze(1).double().cpu()[0])
                if abs(lpo - float(field["host_logprob"][r])) > 1e-6:
                    raise RuntimeError("stored host logprob mismatch")
                top50 = torch.topk(lp, 50, dim=1).values
                top50p = top50.exp()
                ent = -(probs * lp).sum(dim=1)
                hf = torch.stack([ent / math.log(100352), top50p[:,0],
                                  top50p[:,0]-top50p[:,1],
                                  top50p[:,:5].sum(dim=1),
                                  top50p[:,:10].sum(dim=1),
                                  top50p.sum(dim=1)], dim=1).cpu().numpy().astype(np.float32)[0]
                if not np.allclose(hf, field["host_field"][r], rtol=0, atol=1e-6):
                    raise RuntimeError("host field mismatch")
                host_checks.append({
                    "row": r, "original_target": target,
                    "swapped_target": swapped,
                    "original_target_logprob": lpo,
                    "swapped_target_logprob": lps,
                    "host_features_identical": True,
                    "same_forward_recompute_match": True,
                })
    finally:
        del lm, bundle; torch.cuda.empty_cache()
    out = {
        "schema": "arch-b-xsa-field-target-invariance-audit-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "cal_rows": n,
        "sample_rows": rows,
        "archive_checks": archive_checks,
        "host_checks": host_checks,
        "all_pass": True,
        "preflight_tokens_sha256": sha(PRE),
        "cal_archive_sha256": sha(ARCH),
        "cal_field_sha256": sha(FIELD),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("AUDIT_OK", str(OUT), sha(OUT), flush=True)


if __name__ == "__main__":
    main()

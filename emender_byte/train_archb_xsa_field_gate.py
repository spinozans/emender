"""Train/freeze ARCH-B-XSA-FIELD-V1 five-fold rich_independent gate ensemble."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

LANE = Path("/mnt/nvme2n1/erikg/emend/natural-lora-v1")
ROOT = LANE / "wave0/byte_native_dev1/arch_b_xsa_field_v1"
PRE = ROOT / "preflight_tokens_0_39.npz"
PRE_RECEIPT = ROOT / "preflight_receipt.json"
CAL_FIELD = ROOT / "cal_field.npz"
CAL_META = ROOT / "cal_field.meta.json"
AUDIT = ROOT / "target_invariance_audit.json"
PREREG_MD = Path("/home/erikg/emender/docs/paper/PREREG_ARCHB_XSA_FIELD_V1.md")
PREREG_JSON = Path("/home/erikg/emender/docs/paper/PREREG_ARCHB_XSA_FIELD_V1.json")
OUT_DIR = ROOT / "calibration_ensemble"
EXPECTED = {
    "prereg_md": "06fc5044b0631420338dfe54b7a6fa838ee7b473826ae8feabab44930e294efb",
    "prereg_json": "216aedc081ed899864bb15ca906fd82a0dbe8495e707729bcae2220c94ed7686",
    "preflight_receipt": "1d75a30b8a3de4aa079be1b72e565de9d757c28b5a84d570d9b58d743350d4b9",
    "preflight_tokens": "36016c308d020444c26ca269b42212b3e045e066b7e4c67a9af0aef096b0c344",
    "audit": "38a4660913cca4976a60e87c7d141b76c2225be84b10254db7a403a4dfb1f228",
    "cal_field": "0607f95c319c5e16f508f668dd218924c93b2c85d7882a467aaf413a03d06d14",
}
VARIANT = {
    "depth_features": list(range(21)),
    "host_features": list(range(6)),
    "arch": "host_cond",
    "estimator": "independent",
    "per_depth_alpha": False,
    "hidden": 12,
    "lr": 0.05,
    "weight_decay": 1e-4,
    "max_epochs": 600,
    "patience": 60,
    "standardize": True,
}
SEED_BASE = 20261216
FOLD_DOCS = [349, 348, 350, 359, 340]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    for key, path in [
        ("prereg_md", PREREG_MD), ("prereg_json", PREREG_JSON),
        ("preflight_receipt", PRE_RECEIPT), ("preflight_tokens", PRE),
        ("audit", AUDIT), ("cal_field", CAL_FIELD),
    ]:
        if sha(path) != EXPECTED[key]:
            raise RuntimeError(f"{key} hash mismatch")
    audit = json.loads(AUDIT.read_text())
    if audit.get("all_pass") is not True:
        raise RuntimeError("audit failed")
    load_pre = np.load(PRE, allow_pickle=False)
    folds_doc = load_pre["calibration_fold"]
    roles = load_pre["split_role"]
    sys.path.insert(0, str(LANE / "code"))
    from emender_byte.field_gate_v3 import (
        load_data, subset_rows, train_model, predict, metrics, save_checkpoint)
    data = load_data(CAL_FIELD)
    n = len(data["docids"])
    if n != 13968 or int(data["bytes"].sum()) != 64465:
        raise RuntimeError("cal rows/bytes mismatch")
    doc_index = data["doc_index"]
    row_fold = folds_doc[doc_index]
    counts_docs = [len(np.unique(doc_index[row_fold == f])) for f in range(5)]
    if counts_docs != FOLD_DOCS:
        raise RuntimeError(f"fold docs mismatch {counts_docs}")
    eval_docs = set(int(x) for x in np.flatnonzero(roles == 1))
    if any(int(x) in eval_docs for x in doc_index):
        raise RuntimeError("evaluation doc in calibration")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    oof_prob = np.zeros(n, dtype=np.float64)
    oof_hw = np.zeros(n, dtype=np.float64)
    oof_dw = np.zeros((n, 16), dtype=np.float64)
    fold_metrics = []
    for fold in range(5):
        tm = row_fold != fold; vm = row_fold == fold
        train = subset_rows(data, tm); valid = subset_rows(data, vm)
        seed = SEED_BASE + fold
        model, meta = train_model(train, valid, VARIANT, seed=seed)
        meta.update({
            "gate_id": "ARCH-B-XSA-FIELD-V1",
            "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
            "variant_name": "rich_independent",
            "fold": fold, "seed": seed, "depths": 16,
            "feature_size": 21, "host_size": 6,
            "train_docs": int(len(np.unique(doc_index[tm]))),
            "train_positions": int(tm.sum()),
            "valid_docs": int(len(np.unique(doc_index[vm]))),
            "valid_positions": int(vm.sum()),
            "cal_field_sha256": EXPECTED["cal_field"],
            "prereg_json_sha256": EXPECTED["prereg_json"],
            "preflight_tokens_sha256": EXPECTED["preflight_tokens"],
            "target_invariance_audit_sha256": EXPECTED["audit"],
            "queried_depths": [7,8,9,10,11,12,13,14,15,16],
            "unqueried_depths": [1,2,3,4,5,6],
        })
        ckpt = out_dir / f"fold-{fold}.pt"
        save_checkpoint(ckpt, model, meta)
        csha = sha(ckpt)
        checkpoints.append({
            "fold": fold, "path": str(ckpt), "sha256": csha, "seed": seed,
            "best_epoch": int(meta["best_epoch"]),
            "best_valid_bpb": float(meta["best_valid_bpb"]),
            "epochs_run": int(meta["epochs_run"]),
        })
        prob, hw, dw = predict(model, valid, return_weights=True)
        vi = np.flatnonzero(vm)
        oof_prob[vi] = prob; oof_hw[vi] = hw[:, 0]; oof_dw[vi] = dw
        m = metrics(prob, valid)
        fold_metrics.append({
            "fold": fold, "host_bpb": m["host_bits_per_byte"],
            "emended_bpb": m["bits_per_byte"], "delta_bpb": m["delta_bpb"],
            "documents_improved": m["documents_improved"],
            "documents": int(len(np.unique(valid["docids"]))),
            "better_worse_tied": m["better_worse_tied"],
        })
        print("FOLD_OK " + json.dumps({
            "fold": fold, "checkpoint_sha256": csha,
            "best_epoch": meta["best_epoch"],
            "best_valid_bpb": meta["best_valid_bpb"],
            "fold_delta_bpb": m["delta_bpb"]}), flush=True)
    hb = -data["host_logprob"].astype(np.float64)/np.log(2.0)
    eb = -np.log2(np.maximum(oof_prob, 1e-300))
    db = eb - hb
    bt = int(data["bytes"].sum())
    oof_summary = {
        "note": "calibration OOF diagnostic only; each fold early-stopped on its held-out fold",
        "host_bpb": float(hb.sum()/bt), "emended_bpb": float(eb.sum()/bt),
        "delta_bpb": float(db.sum()/bt), "delta_bits": float(db.sum()),
        "documents_improved": int(sum(1 for d in sorted(set(int(x) for x in data["docids"]))
            if db[data["docids"] == d].sum() < 0)),
        "documents": int(len(set(int(x) for x in data["docids"]))),
        "mean_host_weight": float(oof_hw.mean()),
    }
    oof_path = out_dir / "calibration_oof.npz"
    np.savez(oof_path, row_index=np.arange(n), doc_index=doc_index,
             docids=data["docids"], fold=row_fold.astype(np.int32),
             emended_prob=oof_prob, host_logprob=data["host_logprob"],
             host_weight=oof_hw, depth_weights=oof_dw,
             target_token=data["target_token"], target_bytes=data["bytes"])
    manifest = {
        "schema": "gate-v3-ensemble-manifest-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "development_only": True,
        "variant_name": "rich_independent", "variant": VARIANT,
        "seeds": [SEED_BASE + f for f in range(5)],
        "depths": 16, "feature_size": 21, "host_size": 6,
        "calibration_rows": n,
        "calibration_documents": int(len(np.unique(doc_index))),
        "calibration_bytes": bt,
        "fold_row_counts": [int((row_fold == f).sum()) for f in range(5)],
        "fold_doc_counts": FOLD_DOCS,
        "calibration_oof": {"path": str(oof_path), "sha256": sha(oof_path),
                            "summary": oof_summary},
        "calibration_fold_metrics": fold_metrics,
        "checkpoints": checkpoints,
        "cal_field": str(CAL_FIELD), "cal_field_sha256": EXPECTED["cal_field"],
        "cal_field_meta_sha256": sha(CAL_META),
        "preflight_receipt_sha256": EXPECTED["preflight_receipt"],
        "preflight_tokens_sha256": EXPECTED["preflight_tokens"],
        "target_invariance_audit_sha256": EXPECTED["audit"],
        "prereg_md_sha256": EXPECTED["prereg_md"],
        "prereg_json_sha256": EXPECTED["prereg_json"],
        "training_script_sha256": sha(__file__),
        "queried_depths": [7,8,9,10,11,12,13,14,15,16],
        "unqueried_depths": [1,2,3,4,5,6],
        "eligibility_width_cap": 10,
        "evaluation_touched": False,
        "gate_model_frozen": True,
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n")
    print("ENSEMBLE_FROZEN " + json.dumps({
        "manifest": str(mp), "manifest_sha256": sha(mp),
        "checkpoints": [{"fold": c["fold"], "sha256": c["sha256"]} for c in checkpoints],
        "oof_summary": oof_summary}), flush=True)


if __name__ == "__main__":
    main()

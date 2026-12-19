"""Evaluate the frozen A10 Tier-2 host-vs-emended token-field gate.

Gate ARCH-B-XSA-FIELD-V1.  Evaluation is one-shot and must not be rerun or
tuned.  Verifies every frozen hash before scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

LANE = Path("/mnt/nvme2n1/erikg/emend/natural-lora-v1")
GATE_ROOT = LANE / "wave0/byte_native_dev1/arch_b_xsa_field_v1"
PREFLIGHT_TOKENS = GATE_ROOT / "preflight_tokens_0_39.npz"
PREFLIGHT_RECEIPT = GATE_ROOT / "preflight_receipt.json"
CAL_FIELD = GATE_ROOT / "cal_field.npz"
CAL_FIELD_META = GATE_ROOT / "cal_field.meta.json"
AUDIT_JSON = GATE_ROOT / "target_invariance_audit.json"
ENSEMBLE_MANIFEST = GATE_ROOT / "calibration_ensemble/manifest.json"
EVAL_ARCHIVE = GATE_ROOT / "eval_archive.npz"
EVAL_ARCHIVE_META = GATE_ROOT / "eval_archive.meta.json"
EVAL_FIELD = GATE_ROOT / "eval_field.npz"
EVAL_FIELD_META = GATE_ROOT / "eval_field.meta.json"
PREREG_MD = Path("/home/erikg/emender/docs/paper/"
                 "PREREG_ARCHB_XSA_FIELD_V1.md")
PREREG_JSON = Path("/home/erikg/emender/docs/paper/"
                   "PREREG_ARCHB_XSA_FIELD_V1.json")

EXPECTED = {
    "prereg_md": "06fc5044b0631420338dfe54b7a6fa838ee7b473826ae8feabab44930e294efb",
    "prereg_json": "216aedc081ed899864bb15ca906fd82a0dbe8495e707729bcae2220c94ed7686",
    "preflight_receipt": "1d75a30b8a3de4aa079be1b72e565de9d757c28b5a84d570d9b58d743350d4b9",
    "preflight_tokens": "36016c308d020444c26ca269b42212b3e045e066b7e4c67a9af0aef096b0c344",
    "audit": "38a4660913cca4976a60e87c7d141b76c2225be84b10254db7a403a4dfb1f228",
    "ensemble_manifest": "630471a30f823ff38d2cf08ae2f611b51af5bb65b230afbedb5092ecac8c60a5",
    "eval_archive": "11e7e93569d47a9309cce02fb0a17a5a9c8869c10ab9f21741fad3bbb9c97bf2",
    "eval_field": "21d867c5e883293bdeb820e997e8619296be96c36f8c127a7bda7a0c9c9837ba",
}
CHECKPOINT_HASHES = [
    "dfda87dbb63d9361a6804b0f444a5db1d60907ed2f6690a83e544c2670c3dab1",
    "569b2dff760f2a5ec7002c564ece2d9215953747460cb612e4d342c81475deee",
    "6aa72a1fc870fa84add58db5ddb882713859af3e755ec741effb970d9a5b0f86",
    "8caabba9f1de0377056e3c1649b0bf0be13e145256e98cf09ef69d41c276874c",
    "db6e53e608966243238eea8f67e9df1281d435294b158605fd7cacfbc9d70168",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               default=str) + "\n")


def token_type_map() -> dict:
    """Map target token IDs to word-like/punctuation/whitespace."""
    from transformers import AutoTokenizer
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    tok_path = "/mnt/nvme2n1/erikg/emend/olmicro/models/275m/tokenizer.json"
    if hashlib.sha256(Path(tok_path).read_bytes()).hexdigest() != (
            "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300"):
        raise RuntimeError("tokenizer hash mismatch")
    tok = AutoTokenizer.from_pretrained(
        "/mnt/nvme2n1/erikg/emend/olmicro/models/275m",
        trust_remote_code=True)
    table = bytes_to_unicode()
    dec = {v: k for k, v in table.items()}

    def classify(token_id: int) -> str:
        piece = tok.convert_ids_to_tokens(int(token_id))
        if not isinstance(piece, str) or any(c not in dec for c in piece):
            return "punctuation"
        raw = bytes(bytearray(dec[c] for c in piece))
        text = raw.decode("utf-8", errors="replace")
        if text and text.strip() == "":
            return "whitespace"
        if any(ch.isalnum() for ch in text):
            return "word-like"
        return "punctuation"
    return classify


def deep_preview(ids: np.ndarray, tokenizer, n_tail: int = 24) -> str:
    tail = [int(x) for x in ids[-n_tail:]]
    try:
        return tokenizer.decode(tail, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    except Exception:
        return " ".join(str(x) for x in tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(GATE_ROOT / "eval_result.json"))
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite existing result {out_path}")
    for key, path in [
        ("prereg_md", PREREG_MD), ("prereg_json", PREREG_JSON),
        ("preflight_receipt", PREFLIGHT_RECEIPT),
        ("preflight_tokens", PREFLIGHT_TOKENS), ("audit", AUDIT_JSON),
        ("ensemble_manifest", ENSEMBLE_MANIFEST),
        ("eval_archive", EVAL_ARCHIVE), ("eval_field", EVAL_FIELD),
    ]:
        if sha256_file(path) != EXPECTED[key]:
            raise RuntimeError(f"{key} hash mismatch")
    audit = json.loads(AUDIT_JSON.read_text())
    if audit.get("all_pass") is not True or not audit.get("archive_checks") \
            or not audit.get("host_checks"):
        raise RuntimeError("target-invariance audit failed")
    ensemble = json.loads(ENSEMBLE_MANIFEST.read_text())
    if ensemble.get("evaluation_touched") is not False:
        raise RuntimeError("ensemble manifest did not freeze before eval")
    if ensemble.get("gate_model_frozen") is not True:
        raise RuntimeError("ensemble manifest not frozen")
    if len(ensemble["checkpoints"]) != 5:
        raise RuntimeError("expected five checkpoints")
    for record, expected in zip(ensemble["checkpoints"], CHECKPOINT_HASHES):
        if sha256_file(Path(record["path"])) != expected or \
                record["sha256"] != expected:
            raise RuntimeError(f"checkpoint hash mismatch fold {record['fold']}")
    field_meta = json.loads(EVAL_FIELD_META.read_text())
    archive_meta = json.loads(EVAL_ARCHIVE_META.read_text())
    if sha256_file(EVAL_FIELD) != field_meta["out_sha256"]:
        raise RuntimeError("eval_field hash mismatch")
    if sha256_file(EVAL_ARCHIVE) != archive_meta["out_sha256"]:
        raise RuntimeError("eval_archive hash mismatch")
    if field_meta.get("split") != "evaluation" or \
            archive_meta.get("split") != "evaluation":
        raise RuntimeError("eval extraction split mismatch")
    if ("limit_rows" in field_meta and field_meta.get("limit_rows") != 0) or \
            ("limit_docs" in archive_meta and archive_meta.get("limit_docs") != 0):
        raise RuntimeError("eval extraction was limited")
    with np.load(PREFLIGHT_TOKENS, allow_pickle=False) as z:
        pref = {k: z[k] for k in z.files}
    with np.load(EVAL_FIELD, allow_pickle=False) as z:
        data_raw = {k: z[k] for k in z.files}
    n_rows = len(data_raw["docids"])
    if n_rows != 13984 or int(data_raw["target_bytes"].sum()) != 64161:
        raise RuntimeError("eval rows/bytes mismatch")
    eval_docs = set(int(x) for x in np.flatnonzero(pref["split_role"] == 1))
    if not set(int(x) for x in data_raw["doc_index"]).issubset(eval_docs):
        raise RuntimeError("non-evaluation doc in eval extraction")
    if len(set(int(x) for x in data_raw["doc_index"])) != 1748:
        raise RuntimeError("eval doc count mismatch")
    if np.any(data_raw["target_token"] >= 100278) or \
            np.any(data_raw["target_token"] < 0):
        raise RuntimeError("invalid target token")

    sys.path.insert(0, str(LANE / "code"))
    from emender_byte.field_gate_v3 import (
        load_data, load_checkpoint, metrics, predict)
    data = load_data(EVAL_FIELD)
    probabilities = []
    host_weights = []
    depth_weights = []
    checkpoint_receipts = []
    for record in ensemble["checkpoints"]:
        model, meta = load_checkpoint(Path(record["path"]))
        prob, hw, dw = predict(model, data)
        probabilities.append(prob)
        host_weights.append(hw)
        depth_weights.append(dw)
        checkpoint_receipts.append({
            "fold": int(record["fold"]),
            "path": record["path"],
            "sha256": sha256_file(Path(record["path"])),
            "best_epoch": int(meta["best_epoch"]),
            "best_valid_bpb": float(meta["best_valid_bpb"]),
        })
    probability = np.mean(np.stack(probabilities, axis=0), axis=0)
    host_weight = np.mean(np.stack(host_weights, axis=0), axis=0)
    depth_weight = np.mean(np.stack(depth_weights, axis=0), axis=0)
    if not np.all(np.isfinite(probability)) or np.any(probability <= 0):
        raise RuntimeError("non-finite or nonpositive emended probability")
    if not np.all(np.isfinite(data["host_logprob"])):
        raise RuntimeError("non-finite host logprob")
    result = metrics(probability, data)
    result["mean_host_weight"] = float(host_weight.mean())
    result["mean_depth_weight"] = float(depth_weight.mean())
    result["mean_depth_weights"] = [
        float(depth_weight[:, d].mean()) for d in range(depth_weight.shape[1])]

    # Raw per-position arrays.
    host_bits = -data["host_logprob"].astype(np.float64) / math.log(2.0)
    emended_bits = -np.log2(np.maximum(probability, 1e-300))
    delta_bits = emended_bits - host_bits
    prob_path = GATE_ROOT / "eval_result.probs.npz"
    if prob_path.exists():
        raise SystemExit(f"refusing to overwrite existing {prob_path}")
    np.savez(
        prob_path,
        probability=probability,
        host_weight=host_weight,
        depth_weights=depth_weight,
        docids=data["docids"],
        doc_index=data["doc_index"],
        token_index=data["token_index"],
        target_token=data["target_token"],
        target_bytes=data["target_bytes"],
        host_logprob=data["host_logprob"],
        host_bits=host_bits,
        emended_bits=emended_bits,
        delta_bits=delta_bits,
        present=data["present"],
        target_counts=data["target_counts"],
        support=data["support"],
        totals=data["totals"],
        raw_total=data["raw_total"],
        boundary_count=data["boundary_count"],
        query_status=data["query_status"],
    )

    # Document-cluster bootstrap (20,000 resamples, fixed seed).
    docids = data["docids"].astype(np.int64)
    unique_docs = np.unique(docids)
    n_docs = len(unique_docs)
    doc_delta = np.zeros(n_docs, dtype=np.float64)
    doc_bytes = np.zeros(n_docs, dtype=np.float64)
    doc_pos = np.zeros(n_docs, dtype=np.int32)
    doc_map = {int(d): i for i, d in enumerate(unique_docs)}
    for i, d in enumerate(docids):
        j = doc_map[int(d)]
        doc_delta[j] += delta_bits[i]
        doc_bytes[j] += float(data["target_bytes"][i])
        doc_pos[j] += 1
    if np.any(doc_pos != 8):
        raise RuntimeError("expected 8 targets per evaluation document")
    rng = np.random.default_rng(20261217)
    boot = np.empty(20000, dtype=np.float64)
    for start in range(0, 20000, 1000):
        take = min(1000, 20000 - start)
        idx = rng.integers(0, n_docs, size=(take, n_docs))
        boot[start:start + take] = (
            doc_delta[idx].sum(axis=1) / doc_bytes[idx].sum(axis=1))
    ci = np.percentile(boot, [2.5, 97.5])
    pass_gate = bool(result["delta_bpb"] < 0 and ci[1] < 0)
    bootstrap = {
        "resamples": 20000,
        "seed": 20261217,
        "cluster_unit": "document",
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
        "boot_mean": float(boot.mean()),
        "gate_pass": pass_gate,
        "pass_rule": "delta_bpb < 0 AND entire 95% document-cluster bootstrap interval < 0",
    }
    result["document_cluster_bootstrap"] = bootstrap
    result["gate_decision"] = "PASS" if pass_gate else (
        "FAIL" if result["delta_bpb"] >= 0 else "INCONCLUSIVE")

    # Per-document table.
    per_doc_rows = {}
    for j, d in enumerate(unique_docs):
        take = docids == int(d)
        per_doc_rows[str(int(d))] = {
            "docid": int(d),
            "positions": int(take.sum()),
            "bytes": int(data["target_bytes"][take].sum()),
            "delta_bits": float(delta_bits[take].sum()),
            "delta_bpb": float(delta_bits[take].sum() /
                               data["target_bytes"][take].sum()),
            "better": int((delta_bits[take] < -1e-12).sum()),
            "worse": int((delta_bits[take] > 1e-12).sum()),
            "tied": int((np.abs(delta_bits[take]) <= 1e-12).sum()),
        }
    per_doc_path = GATE_ROOT / "eval_per_document.json"
    if per_doc_path.exists():
        raise SystemExit(f"refusing to overwrite existing {per_doc_path}")
    save_json(per_doc_path, per_doc_rows)

    # Diagnostics.
    present = data["present"].astype(bool)
    present_any = present.any(axis=1)
    target_counts = data["target_counts"]
    seen_any = (target_counts > 0).any(axis=1)
    deepest = np.zeros(n_rows, dtype=np.int32)
    for d in range(16):
        deepest[present[:, d]] = d + 1
    deep_idx = np.maximum(deepest - 1, 0)
    deep_support = np.where(
        deepest > 0, data["support"][np.arange(n_rows), deep_idx], 0)
    deep_max_count = np.where(
        deepest > 0, data["max_count"][np.arange(n_rows), deep_idx], 0)
    band_edges = [(0, 3), (4, 7), (8, 12), (13, 16)]
    depth_bands = {}
    for lo, hi in band_edges:
        mask = (deepest >= lo) & (deepest <= hi) if lo > 0 else (deepest == 0)
        label = f"{lo}-{hi}" if lo > 0 else "none"
        depth_bands[label] = {
            "positions": int(mask.sum()),
            "delta_bits": float(delta_bits[mask].sum()),
            "share_of_net_gain": float(
                delta_bits[mask].sum() / delta_bits.sum()) if delta_bits.sum() else 0.0,
            "better": int((delta_bits[mask] < -1e-12).sum()),
            "worse": int((delta_bits[mask] > 1e-12).sum()),
        }
    support_bands = {}
    for label, mask in [
        ("support_1", present_any & (deep_support == 1)),
        ("support_2_4", present_any & (deep_support >= 2) & (deep_support <= 4)),
        ("support_5_16", present_any & (deep_support >= 5) & (deep_support <= 16)),
        ("support_17_plus", present_any & (deep_support >= 17)),
    ]:
        support_bands[label] = {
            "positions": int(mask.sum()),
            "delta_bits": float(delta_bits[mask].sum()),
            "better": int((delta_bits[mask] < -1e-12).sum()),
            "worse": int((delta_bits[mask] > 1e-12).sum()),
        }
    seen_summary = {}
    for label, mask in [("seen", seen_any), ("unseen", ~seen_any)]:
        seen_summary[label] = {
            "positions": int(mask.sum()),
            "host_bits": float(host_bits[mask].sum()),
            "emended_bits": float(emended_bits[mask].sum()),
            "delta_bits": float(delta_bits[mask].sum()),
            "better": int((delta_bits[mask] < -1e-12).sum()),
            "worse": int((delta_bits[mask] > 1e-12).sum()),
        }

    # Token-type diagnostic.
    classify = token_type_map()
    types = {}
    unique_targets = np.unique(data["target_token"])
    type_by_token = {int(t): classify(int(t)) for t in unique_targets}
    type_arr = np.asarray([type_by_token[int(t)]
                           for t in data["target_token"]])
    for label in ("word-like", "punctuation", "whitespace"):
        mask = type_arr == label
        types[label] = {
            "positions": int(mask.sum()),
            "delta_bits": float(delta_bits[mask].sum()),
            "delta_bpb": float(delta_bits[mask].sum() /
                               data["target_bytes"][mask].sum())
            if data["target_bytes"][mask].sum() > 0 else 0.0,
            "better": int((delta_bits[mask] < -1e-12).sum()),
            "worse": int((delta_bits[mask] > 1e-12).sum()),
        }

    # Top-1 candidate diagnostics (host top1 and deepest archive top1).
    host_top1 = data["host_top20_token"][:, 0]
    host_top1_acc = float((host_top1 == data["target_token"]).mean())
    archive_top1 = np.where(
        deepest > 0,
        data["top_tokens"][np.arange(n_rows), deep_idx, 0],
        -1)
    archive_top1_acc = float(
        ((archive_top1 >= 0) &
         (archive_top1 == data["target_token"])).mean())
    seen_mask = seen_any
    seen_summary["seen"]["host_top1_accuracy"] = float(
        (host_top1[seen_mask] == data["target_token"][seen_mask]).mean())
    seen_summary["seen"]["deepest_archive_top1_accuracy"] = float(
        ((archive_top1[seen_mask] >= 0) &
         (archive_top1[seen_mask] == data["target_token"][seen_mask])).mean())

    # Raw highest-gain / highest-loss examples.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "/mnt/nvme2n1/erikg/emend/olmicro/models/275m",
        trust_remote_code=True)
    order_gain = np.argsort(delta_bits)
    examples = {"highest_gain": [], "highest_loss": []}
    for label, indices in [
        ("highest_gain", order_gain[:5]),
        ("highest_loss", order_gain[-5:][::-1]),
    ]:
        for i in indices:
            i = int(i)
            doc_index = int(data["doc_index"][i])
            p = int(data["token_index"][i])
            context_ids = pref["ids_0_39"][doc_index, :p]
            target_id = int(data["target_token"][i])
            examples[label].append({
                "row": i,
                "doc_index": doc_index,
                "docid": int(data["docids"][i]),
                "token_index": p,
                "context_tail": deep_preview(context_ids, tok),
                "target_token": target_id,
                "target_piece": tok.decode(
                    [target_id], skip_special_tokens=False,
                    clean_up_tokenization_spaces=False),
                "target_bytes": int(data["target_bytes"][i]),
                "host_logprob": float(data["host_logprob"][i]),
                "host_prob": float(math.exp(float(data["host_logprob"][i]))),
                "emended_prob": float(probability[i]),
                "delta_bits": float(delta_bits[i]),
                "deepest_depth": int(deepest[i]),
                "deepest_support": int(deep_support[i]),
                "present_any": bool(present_any[i]),
                "seen_any": bool(seen_any[i]),
            })

    coverage = {
        "positions": n_rows,
        "present_any_positions": int(present_any.sum()),
        "present_any_fraction": float(present_any.mean()),
        "mean_present_depths": float(present.sum(axis=1).mean()),
        "present_depth_fractions": [
            float(present[:, d].mean()) for d in range(16)],
        "deepest_depth_histogram": {
            str(d): int((deepest == d).sum()) for d in range(17)},
        "deepest_support_bands": support_bands,
        "boundary_count_total": int(data["boundary_count"].sum()),
        "raw_total_sum": int(data["raw_total"].sum()),
        "boundary_fraction": (
            float(data["boundary_count"].sum() / data["raw_total"].sum())
            if data["raw_total"].sum() > 0 else 0.0),
        "query_status_counts": {
            str(k): int(v) for k, v in zip(
                *np.unique(data["query_status"], return_counts=True))},
    }
    calibration_manifest = json.loads(ENSEMBLE_MANIFEST.read_text())
    payload = {
        "schema": "arch-b-xsa-field-eval-result-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "development_only": True,
        "host_pretraining_exposure": "unverified",
        "scope": "same frozen host off vs on; Architecture B xsa token-view exact depths 7..16 on eligible context-width<=10 slice; not full 16-depth or generation/task/serving/scale/G4/post-cutoff/final-U3",
        "prereg_md_sha256": EXPECTED["prereg_md"],
        "prereg_json_sha256": EXPECTED["prereg_json"],
        "preflight_receipt_sha256": EXPECTED["preflight_receipt"],
        "preflight_tokens_sha256": EXPECTED["preflight_tokens"],
        "target_invariance_audit_sha256": EXPECTED["audit"],
        "queried_depths": [7,8,9,10,11,12,13,14,15,16],
        "unqueried_forced_absent_depths": [1,2,3,4,5,6],
        "eligibility_width_cap": 10,
        "eligible_evaluation_documents": 1748,
        "excluded_evaluation_documents": 300,
        "ensemble_manifest": str(ENSEMBLE_MANIFEST),
        "ensemble_manifest_sha256": EXPECTED["ensemble_manifest"],
        "eval_archive": str(EVAL_ARCHIVE),
        "eval_archive_sha256": EXPECTED["eval_archive"],
        "eval_field": str(EVAL_FIELD),
        "eval_field_sha256": EXPECTED["eval_field"],
        "variant_name": ensemble["variant_name"],
        "variant": ensemble["variant"],
        "checkpoints": checkpoint_receipts,
        "result": result,
        "calibration_oof_diagnostic": calibration_manifest.get(
            "calibration_oof", {}).get("summary"),
        "calibration_fold_metrics": calibration_manifest.get(
            "calibration_fold_metrics"),
        "coverage": coverage,
        "target_seen_diagnostic": seen_summary,
        "depth_bands": depth_bands,
        "token_types": types,
        "top1_diagnostics": {
            "note": "candidate diagnostics only; exact full-vocabulary emended argmax not retained",
            "host_top1_accuracy": host_top1_acc,
            "deepest_archive_top1_accuracy": archive_top1_acc,
            "seen_positions": int(seen_mask.sum()),
            "seen_host_top1_accuracy": seen_summary["seen"][
                "host_top1_accuracy"],
            "seen_deepest_archive_top1_accuracy": seen_summary["seen"][
                "deepest_archive_top1_accuracy"],
        },
        "examples": examples,
        "per_row_probability_sha256": hashlib.sha256(
            probability.astype("<f8").tobytes()).hexdigest(),
        "probability_file": str(prob_path),
        "probability_file_sha256": sha256_file(prob_path),
        "per_document_file": str(per_doc_path),
        "per_document_file_sha256": sha256_file(per_doc_path),
    }
    save_json(out_path, payload)
    print("EVAL_DONE " + json.dumps({
        "gate_decision": result["gate_decision"],
        "host_bpb": result["host_bits_per_byte"],
        "emended_bpb": result["bits_per_byte"],
        "delta_bpb": result["delta_bpb"],
        "bootstrap_ci95": [bootstrap["ci95_low"], bootstrap["ci95_high"]],
        "better_worse_tied": result["better_worse_tied"],
        "documents_improved": result["documents_improved"],
        "documents": len(result["per_document"]),
        "mean_host_weight": result["mean_host_weight"],
        "out": str(out_path),
        "out_sha256": sha256_file(out_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

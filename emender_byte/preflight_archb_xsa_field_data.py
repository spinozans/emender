"""Preflight for fresh Architecture B xsa-native field gate (S3-PD shard 1).

Verifies source slices/tokens/targets/spans and creates the fresh
document-disjoint split. Data-only: no host forward, no xsa query.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LANE = Path("/mnt/nvme2n1/erikg/emend/natural-lora-v1")
sys.path.insert(0, str(LANE / "code"))
from natural_lora.stream import (  # noqa: E402
    byte_decoder, load_tokenizer, tokenize_document, verify_tokenizer_file)

SHARD = LANE / "scale/out/s3-v2/shard_00001"
DOCS = SHARD / "docs.npz"
MANIFEST = SHARD / "manifest.json"
SOURCE = Path("/mnt/nvme2n1/erikg/pile.txt")
OUT = (LANE / "wave0/byte_native_dev1/arch_b_xsa_field_v1")
EXPECTED_DOCS_SHA = (
    "b2defbd9eaf3b36874d37218778b813fb51f075925664a9626c67a6ce9113570")
EXPECTED_MANIFEST_SHA = (
    "8d226c254902ccc8bb4621f86f92748b0b0198defe23d1fc1d0aa96061a71854")
EXPECTED_TOKENIZER_SHA = (
    "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300")
EXPECTED_SOURCE_BYTES = 1307910802540


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    started = time.time()
    if sha256_file(DOCS) != EXPECTED_DOCS_SHA:
        raise RuntimeError("docs.npz hash mismatch")
    if sha256_file(MANIFEST) != EXPECTED_MANIFEST_SHA:
        raise RuntimeError("shard manifest hash mismatch")
    tok_receipt = verify_tokenizer_file("275m")
    if tok_receipt["sha256"] != EXPECTED_TOKENIZER_SHA:
        raise RuntimeError("tokenizer hash mismatch")
    if SOURCE.stat().st_size != EXPECTED_SOURCE_BYTES:
        raise RuntimeError("source size mismatch")
    tok = load_tokenizer("275m")
    dec = byte_decoder()
    with np.load(DOCS, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    n_docs = len(data["docid"])
    if n_docs != 4096:
        raise RuntimeError(f"unexpected docs {n_docs}")
    hashes = [bytes(x) for x in data["sha256"]]
    if len(set(hashes)) != n_docs:
        raise RuntimeError("duplicate content hash")
    order = sorted(range(n_docs), key=lambda i: hashes[i])
    split_role = np.zeros(n_docs, dtype=np.uint8)
    calib_rank = np.full(n_docs, -1, dtype=np.int32)
    for rank, idx in enumerate(order):
        split_role[idx] = rank & 1
        if split_role[idx] == 0:
            calib_rank[idx] = rank // 2
    calib_fold = np.where(split_role == 0, calib_rank % 5, -1).astype(np.int32)
    ids0_39 = np.zeros((n_docs, 40), dtype=np.int32)
    starts0_39 = np.zeros((n_docs, 40), dtype=np.int64)
    ends0_39 = np.zeros((n_docs, 40), dtype=np.int64)
    fd = os.open(str(SOURCE), os.O_RDONLY)
    try:
        for i in range(n_docs):
            start = int(data["start"][i])
            end = int(data["end"][i])
            raw = os.pread(fd, end - start, start)
            if len(raw) != end - start:
                raise RuntimeError(f"short source read doc {i}")
            if hashlib.sha256(raw).digest() != hashes[i]:
                raise RuntimeError(f"source sha mismatch doc {i}")
            enc = tokenize_document(raw, tok, dec)
            ids = enc["input_ids"]
            starts = enc["token_byte_starts"]
            ends = enc["token_byte_ends"]
            if len(ids) < 40:
                raise RuntimeError(f"doc {i} fewer than 40 tokens")
            if not np.array_equal(ids[24:32], data["prefix_tokens"][i]):
                raise RuntimeError(f"prefix mismatch doc {i}")
            if not np.array_equal(ids[32:40], data["target_tokens"][i]):
                raise RuntimeError(f"target mismatch doc {i}")
            if not np.array_equal(ends[32:40] - starts[32:40],
                                  data["target_byte_lengths"][i]):
                raise RuntimeError(f"target span mismatch doc {i}")
            ids0_39[i] = ids[:40]
            starts0_39[i] = starts[:40]
            ends0_39[i] = ends[:40]
            if (i + 1) % 512 == 0:
                print(json.dumps({"verified_docs": i + 1,
                                  "seconds": round(time.time() - started, 2)}),
                      flush=True)
    finally:
        os.close(fd)
    cal = split_role == 0
    ev = split_role == 1
    cal_bytes = int(data["target_byte_lengths"][cal].sum())
    ev_bytes = int(data["target_byte_lengths"][ev].sum())
    if int(cal.sum()) != 2048 or int(ev.sum()) != 2048:
        raise RuntimeError("split docs not 2048/2048")
    OUT.mkdir(parents=True, exist_ok=True)
    token_path = OUT / "preflight_tokens_0_39.npz"
    np.savez(
        token_path,
        doc_index=np.arange(n_docs, dtype=np.int32),
        docid=data["docid"],
        content_sha256=data["sha256"],
        ids_0_39=ids0_39,
        byte_starts_0_39=starts0_39,
        byte_ends_0_39=ends0_39,
        split_role=split_role,
        calibration_fold=calib_fold,
    )
    receipt = {
        "schema": "arch-b-xsa-field-preflight-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "data_only": True,
        "host_forward_performed": False,
        "xsa_query_performed": False,
        "shard": 1,
        "docs_npz": str(DOCS),
        "docs_npz_sha256": EXPECTED_DOCS_SHA,
        "shard_manifest": str(MANIFEST),
        "shard_manifest_sha256": EXPECTED_MANIFEST_SHA,
        "source": str(SOURCE),
        "source_stat_bytes": EXPECTED_SOURCE_BYTES,
        "tokenizer": tok_receipt,
        "documents_verified": n_docs,
        "all_source_sha256_match": True,
        "all_prefix_tokens_match": True,
        "all_target_tokens_match": True,
        "all_target_byte_lengths_match": True,
        "total_target_positions": int(n_docs * 8),
        "total_target_bytes": int(data["target_byte_lengths"].sum()),
        "split": {
            "rule": "lexicographic 32-byte content SHA-256 rank parity; even=calibration, odd=evaluation; calibration_rank % 5 folds within calibration",
            "calibration_documents": int(cal.sum()),
            "calibration_positions": int(cal.sum() * 8),
            "calibration_target_bytes": cal_bytes,
            "evaluation_documents": int(ev.sum()),
            "evaluation_positions": int(ev.sum() * 8),
            "evaluation_target_bytes": ev_bytes,
            "calibration_fold_doc_counts": [
                int((calib_fold == f).sum()) for f in range(5)],
        },
        "preflight_tokens_path": str(token_path),
        "preflight_tokens_sha256": sha256_file(token_path),
        "seconds": round(time.time() - started, 3),
    }
    out_json = OUT / "preflight_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print("PREFLIGHT_OK " + json.dumps({
        "receipt": str(out_json),
        "receipt_sha256": sha256_file(out_json),
        "tokens_sha256": receipt["preflight_tokens_sha256"],
        "split": receipt["split"],
        "seconds": receipt["seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()

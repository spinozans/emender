"""Architecture B xsa-native token-field extraction (fresh S3-PD shard 1).

Archive phase calls ``xsa token-view --op next-token`` over exact token-suffix
patterns depths 7..16 (depths 1..6 forced absent by pre-registration), validates
the stable schema/accounting, and writes answer-free feature arrays.
Host phase runs frozen OLMoMicro 275M BF16 single-row forwards and fills host
features.  No scoring/training here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LANE = Path("/mnt/nvme2n1/erikg/emend/natural-lora-v1")
GATE_ROOT = LANE / "wave0/byte_native_dev1/arch_b_xsa_field_v1"
PREFLIGHT_TOKENS = GATE_ROOT / "preflight_tokens_0_39.npz"
PREFLIGHT_RECEIPT = GATE_ROOT / "preflight_receipt.json"
ARCHIVE_MANIFEST = (
    LANE / "wave0/byte_native_dev1/tokenizer_sidecar_a10/manifest.json")
CONTAINER = Path("/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2")
XSA_BIN = Path("/home/erikg/sxgc/xsa/target/release/xsa")
PREREG_MD = Path("/home/erikg/emender/docs/paper/PREREG_ARCHB_XSA_FIELD_V1.md")
PREREG_JSON = Path("/home/erikg/emender/docs/paper/PREREG_ARCHB_XSA_FIELD_V1.json")
EXPECTED = {
    "preflight_receipt": "1d75a30b8a3de4aa079be1b72e565de9d757c28b5a84d570d9b58d743350d4b9",
    "preflight_tokens": "36016c308d020444c26ca269b42212b3e045e066b7e4c67a9af0aef096b0c344",
    "tier1_manifest": "15cf7a5c5df4cb91af4180360f2be2d3cf5c9fd7333366fc330c1fea3f726534",
    "xsa_binary": "0acad183d9be767d25313a0acbc8e32e27eb43394169b871ff0cd4e234dde976",
    "prereg_md": "06fc5044b0631420338dfe54b7a6fa838ee7b473826ae8feabab44930e294efb",
    "prereg_json": "216aedc081ed899864bb15ca906fd82a0dbe8495e707729bcae2220c94ed7686",
}
QUERIED_DEPTHS = tuple(range(7, 17))
UNQUERIED_DEPTHS = tuple(range(1, 7))
DEPTHS = 16
SEP = 100278
TERM = 100279
TOP_K = 4
FEATURE_ALPHA = 1.0
DEPTH_FEATURE_NAMES = [
    "log_total", "log_support", "log_raw_total", "log_boundary_count",
    "entropy_norm8", "max_prob", "log_depth", "depth_norm", "present",
    "unique_support", "host_prob_top1", "top1_log_q_over_p",
    "top1_host_max_ratio", "top1_is_host_top1", "top1_in_host_top5",
    "host_mass_top4", "top2_margin", "singleton_fraction", "simpson",
    "boundary_fraction", "log_top1_count",
]
HOST_FEATURE_NAMES = [
    "entropy_normalized", "top1_probability", "top1_margin",
    "top5_mass", "top10_mass", "top50_mass",
]
STATUS_CODE = {"OFF_CORPUS": 0, "FORCED": 1, "FORK": 2}
NOT_QUERIED = 3

sys.path.insert(0, str(LANE / "code"))
from emender_byte.field_features_v2 import (  # noqa: E402
    summarize_histogram, host_dependent_features)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check_expected():
    for key, path in [
        ("preflight_receipt", PREFLIGHT_RECEIPT),
        ("preflight_tokens", PREFLIGHT_TOKENS),
        ("tier1_manifest", ARCHIVE_MANIFEST),
        ("xsa_binary", XSA_BIN),
        ("prereg_md", PREREG_MD),
        ("prereg_json", PREREG_JSON),
    ]:
        if sha256_file(path) != EXPECTED[key]:
            raise RuntimeError(f"{key} hash mismatch")

def _token_spellings(tok_path: Path):
    from transformers import AutoTokenizer
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    tok = AutoTokenizer.from_pretrained(str(tok_path.parent), trust_remote_code=True)
    dec = {v: k for k, v in bytes_to_unicode().items()}
    cache = {}
    def spell(pat):
        out = bytearray()
        for i in pat:
            if i not in cache:
                piece = tok.convert_ids_to_tokens(int(i))
                if not isinstance(piece, str) or any(c not in dec for c in piece):
                    raise RuntimeError(f"un-decodable token {i}")
                cache[i] = bytes(dec[c] for c in piece)
            out.extend(cache[i])
        return bytes(out)
    return spell


def archive_phase(split: str, out_path: Path, exact_budget: int = 100000):
    check_expected()
    import numpy as np  # local alias already imported
    from pathlib import Path as _P
    tok_path = Path("/mnt/nvme2n1/erikg/emend/olmicro/models/275m/tokenizer.json")
    if sha256_file(tok_path) != "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300":
        raise RuntimeError("tokenizer hash mismatch")
    with np.load(PREFLIGHT_TOKENS, allow_pickle=False) as z:
        pref = {k: z[k] for k in z.files}
    split_code = 0 if split == "calibration" else 1
    doc_indices = np.flatnonzero(pref["split_role"] == split_code)
    if len(doc_indices) != 2048:
        raise RuntimeError("split docs != 2048")
    ids_all = pref["ids_0_39"]
    starts_all = pref["byte_starts_0_39"]
    ends_all = pref["byte_ends_0_39"]
    docid_all = pref["docid"]
    # Build all unique patterns for width counting (answer-free context only).
    all_patterns = []
    pat_index = {}
    doc_pattern_ids = {}
    for doc_index in doc_indices:
        doc_index = int(doc_index)
        ids = ids_all[doc_index]
        pids = []
        for p in range(32, 40):
            context = [int(x) for x in ids[:p]]
            for depth in QUERIED_DEPTHS:
                pat = tuple(context[-depth:])
                if pat not in pat_index:
                    pat_index[pat] = len(all_patterns)
                    all_patterns.append(pat)
                pids.append(pat_index[pat])
        doc_pattern_ids[doc_index] = pids
    if any(not (0 <= t < SEP) for pat in all_patterns for t in pat):
        raise RuntimeError("invalid token in pattern")
    spell = _token_spellings(tok_path)
    blobs = [spell(pat) for pat in all_patterns]
    if any(b"\x1e" in b for b in blobs):
        raise RuntimeError("token spelling contains 0x1E; byte-count record format conflict")
    bytes_path = GATE_ROOT / f"{split}_patterns_d7_16_bytes.bin"
    bytes_path.write_bytes(b"\x1e".join(blobs) + b"\x1e")
    width_stderr = GATE_ROOT / f"{split}_byte_width.stderr"
    started = time.time()
    with width_stderr.open("wb") as fe:
        wr = subprocess.run([
            str(XSA_BIN), "query", str(CONTAINER), "--patterns", str(bytes_path),
            "--count"], stdout=subprocess.PIPE, stderr=fe)
    if wr.returncode != 0:
        raise RuntimeError(f"xsa query --count failed: {width_stderr.read_text()[:1000]}")
    widths = np.full(len(all_patterns), -1, dtype=np.int64)
    for line in wr.stdout.splitlines():
        parts = line.split(b"\t")
        if len(parts) >= 3 and parts[0].isdigit():
            idx = int(parts[0])
            if not (0 <= idx < len(widths)):
                raise RuntimeError("width index out of range")
            widths[idx] = int(parts[-1])
    if np.any(widths < 0):
        raise RuntimeError("missing byte width for pattern")
    width_meta = {
        "schema": "arch-b-xsa-field-byte-widths-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "split": split,
        "patterns": len(all_patterns),
        "width_cap": 10,
        "width_sum": int(widths.sum()),
        "width_max": int(widths.max()),
        "bytes_file": str(bytes_path),
        "bytes_file_sha256": sha256_file(bytes_path),
        "xsa_binary_sha256": sha256_file(XSA_BIN),
        "xsa_query_wall_seconds": round(time.time() - started, 3),
        "widths": [int(x) for x in widths],
    }
    width_meta_path = GATE_ROOT / f"{split}_byte_widths.json"
    width_meta_path.write_text(json.dumps(width_meta) + "\n")
    # Document-level eligibility: every pattern (8 targets x depths7..16) <= 10.
    eligible_docs = []
    excluded_docs = []
    max_by_doc = {}
    for doc_index in doc_indices:
        di = int(doc_index)
        mx = max(int(widths[pid]) for pid in doc_pattern_ids[di])
        max_by_doc[di] = mx
        if mx <= 10:
            eligible_docs.append(di)
        else:
            excluded_docs.append(di)
    # Verify against pre-registered split counts/bytes.
    prereg = json.loads(PREREG_JSON.read_text())
    sp = prereg["split"]
    exp_docs = (sp["calibration_eligible_documents"] if split == "calibration"
                else sp["evaluation_eligible_documents"])
    exp_pos = (sp["calibration_eligible_positions"] if split == "calibration"
               else sp["evaluation_eligible_positions"])
    exp_bytes = (sp["calibration_eligible_target_bytes"] if split == "calibration"
                 else sp["evaluation_eligible_target_bytes"])
    exp_excl = (sp["calibration_excluded_documents"] if split == "calibration"
                else sp["evaluation_excluded_documents"])
    if len(eligible_docs) != exp_docs or len(eligible_docs) * 8 != exp_pos or len(excluded_docs) != exp_excl:
        raise RuntimeError(
            f"eligibility count mismatch {len(eligible_docs)}/{exp_docs} "
            f"{len(excluded_docs)}/{exp_excl}")
    eligible_bytes = sum(int(ends_all[di, p] - starts_all[di, p])
                         for di in eligible_docs for p in range(32, 40))
    if eligible_bytes != exp_bytes:
        raise RuntimeError(f"eligibility bytes {eligible_bytes} != {exp_bytes}")
    # Build eligible patterns and run xsa token-view exact next-token.
    patterns = []
    unique = {}
    rows = []
    for di in eligible_docs:
        ids = ids_all[di]
        for p in range(32, 40):
            context = [int(x) for x in ids[:p]]
            target = int(ids[p])
            rows.append((di, p, target, int(ends_all[di, p] - starts_all[di, p])))
            for depth in QUERIED_DEPTHS:
                pat = tuple(context[-depth:])
                if pat not in unique:
                    unique[pat] = len(patterns)
                    patterns.append(pat)
    pattern_path = GATE_ROOT / f"{split}_patterns_d7_16_eligible.jsonl"
    with pattern_path.open("w") as f:
        for pat in patterns:
            f.write(json.dumps({"pattern": list(pat)}, separators=(",", ":")) + "\n")
    out_jsonl = GATE_ROOT / f"{split}_xsa_next_token.jsonl"
    out_stderr = GATE_ROOT / f"{split}_xsa_next_token.stderr"
    cmd = [
        str(XSA_BIN), "token-view", "--container", str(CONTAINER),
        "--tokenizer-sidecar", str(ARCHIVE_MANIFEST),
        "--patterns", str(pattern_path), "--patterns-format", "jsonl",
        "--op", "next-token", "--exact-budget", str(int(exact_budget)),
        "-j", "1",
    ]
    started = time.time()
    with out_jsonl.open("wb") as fo, out_stderr.open("wb") as fe:
        proc = subprocess.run(cmd, stdout=fo, stderr=fe)
    wall = time.time() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"xsa token-view failed rc={proc.returncode}: "
            f"{out_stderr.read_text()[:1000]}")
    results = {}
    with out_jsonl.open() as f:
        for lineno, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            need = {"type", "op", "pattern_id", "pattern", "status",
                    "raw_support", "content_support", "sep_count",
                    "vocab_size", "next_symbol_histogram"}
            if not need.issubset(rec):
                raise RuntimeError(f"missing fields line {lineno}")
            if rec["type"] != "token_view" or rec["op"] != "next-token":
                raise RuntimeError("bad output type/op")
            if int(rec["pattern_id"]) != len(results):
                raise RuntimeError("pattern_id order mismatch")
            pat = tuple(int(x) for x in rec["pattern"])
            if pat != patterns[int(rec["pattern_id"])]:
                raise RuntimeError("pattern mismatch")
            raw_hist = {int(k): int(v) for k, v in rec["next_symbol_histogram"].items()}
            if not all(0 <= k <= SEP for k in raw_hist):
                raise RuntimeError("invalid histogram key")
            if TERM in raw_hist:
                raise RuntimeError("TERM present")
            raw_support = int(rec["raw_support"])
            sep_count = int(rec["sep_count"])
            content_support = int(rec["content_support"])
            if sum(raw_hist.values()) != raw_support:
                raise RuntimeError("hist sum mismatch")
            if raw_hist.get(SEP, 0) != sep_count:
                raise RuntimeError("sep mismatch")
            if raw_support != content_support + sep_count:
                raise RuntimeError("accounting mismatch")
            content_hist = {k: v for k, v in raw_hist.items() if k != SEP}
            if sum(content_hist.values()) != content_support:
                raise RuntimeError("content sum mismatch")
            exp_status = ("OFF_CORPUS" if raw_support == 0 else
                          "FORCED" if len(raw_hist) == 1 else "FORK")
            if rec["status"] != exp_status:
                raise RuntimeError("status mismatch")
            if int(rec["vocab_size"]) != 100278:
                raise RuntimeError("vocab mismatch")
            results[pat] = rec
    if len(results) != len(patterns):
        raise RuntimeError(f"output count {len(results)} != {len(patterns)}")
    # Assemble arrays for eligible rows only.
    n_rows = len(rows)
    features = np.zeros((n_rows, DEPTHS, 21), dtype=np.float32)
    top_tokens = np.full((n_rows, DEPTHS, TOP_K), -1, dtype=np.int32)
    top_counts = np.zeros((n_rows, DEPTHS, TOP_K), dtype=np.int32)
    target_counts = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    totals = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    present = np.zeros((n_rows, DEPTHS), dtype=bool)
    support_arr = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    max_count_arr = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    singleton_arr = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    simpson_arr = np.zeros((n_rows, DEPTHS), dtype=np.float32)
    raw_total_arr = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    boundary_arr = np.zeros((n_rows, DEPTHS), dtype=np.int32)
    entropy_arr = np.zeros((n_rows, DEPTHS), dtype=np.float32)
    status_arr = np.full((n_rows, DEPTHS), NOT_QUERIED, dtype=np.uint8)
    target_token_arr = np.zeros(n_rows, dtype=np.int32)
    target_bytes_arr = np.zeros(n_rows, dtype=np.int32)
    docids_arr = np.zeros(n_rows, dtype=np.int64)
    doc_index_arr = np.zeros(n_rows, dtype=np.int32)
    token_index_arr = np.zeros(n_rows, dtype=np.int32)
    row = 0
    for doc_index in eligible_docs:
        ids = ids_all[doc_index]
        for p in range(32, 40):
            context = [int(x) for x in ids[:p]]
            target = int(ids[p])
            docids_arr[row] = int(docid_all[doc_index])
            doc_index_arr[row] = doc_index
            token_index_arr[row] = p
            target_token_arr[row] = target
            target_bytes_arr[row] = int(ends_all[doc_index, p] - starts_all[doc_index, p])
            for depth in QUERIED_DEPTHS:
                d_index = depth - 1
                pat = tuple(context[-depth:])
                rec = results[pat]
                raw_hist = {int(k): int(v)
                            for k, v in rec["next_symbol_histogram"].items()}
                sep_count = int(raw_hist.pop(SEP, 0))
                content_total = int(sum(raw_hist.values()))
                raw_total = int(rec["raw_support"])
                if raw_total != content_total + sep_count:
                    raise RuntimeError("assembled accounting mismatch")
                raw_total_arr[row, d_index] = raw_total
                boundary_arr[row, d_index] = sep_count
                status_arr[row, d_index] = STATUS_CODE[rec["status"]]
                if content_total <= 0:
                    continue
                summary = summarize_histogram(
                    raw_hist, depth=depth, max_depth=DEPTHS,
                    raw_total=raw_total, boundary_count=sep_count,
                    total=content_total)
                present[row, d_index] = True
                totals[row, d_index] = content_total
                features[row, d_index, :] = np.asarray(
                    summary["features"], dtype=np.float32)
                top_tokens[row, d_index, :] = np.asarray(
                    summary["top_tokens"], dtype=np.int32)
                top_counts[row, d_index, :] = np.asarray(
                    summary["top_counts"], dtype=np.int32)
                support_arr[row, d_index] = int(summary["support"])
                max_count_arr[row, d_index] = int(summary["max_count"])
                singleton_arr[row, d_index] = int(summary["singleton_count"])
                simpson_arr[row, d_index] = float(summary["simpson"])
                entropy_arr[row, d_index] = float(summary["entropy_bits"])
                target_counts[row, d_index] = int(raw_hist.get(target, 0))
            row += 1
    if row != n_rows:
        raise RuntimeError("row assembly mismatch")
    np.savez(
        out_path,
        features=features,
        top_tokens=top_tokens,
        top_counts=top_counts,
        target_counts=target_counts,
        totals=totals,
        present=present,
        support=support_arr,
        max_count=max_count_arr,
        singleton_count=singleton_arr,
        simpson=simpson_arr,
        raw_total=raw_total_arr,
        boundary_count=boundary_arr,
        entropy_bits=entropy_arr,
        query_status=status_arr,
        target_token=target_token_arr,
        target_bytes=target_bytes_arr,
        docids=docids_arr,
        doc_index=doc_index_arr,
        token_index=token_index_arr,
        depth_feature_names=np.asarray(DEPTH_FEATURE_NAMES),
        host_feature_names=np.asarray(HOST_FEATURE_NAMES),
    )
    meta = {
        "schema": "arch-b-xsa-field-archive-extract-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "split": split,
        "documents_total": int(len(doc_indices)),
        "eligible_documents": len(eligible_docs),
        "excluded_documents": len(excluded_docs),
        "excluded_doc_indices": [int(x) for x in excluded_docs],
        "excluded_max_width_min": min(max_by_doc[d] for d in excluded_docs) if excluded_docs else None,
        "rows": n_rows,
        "target_bytes": int(target_bytes_arr.sum()),
        "eligibility_width_cap": 10,
        "queried_depths": list(QUERIED_DEPTHS),
        "unqueried_forced_absent_depths": list(UNQUERIED_DEPTHS),
        "patterns_unique": len(patterns),
        "patterns_file": str(pattern_path),
        "patterns_file_sha256": sha256_file(pattern_path),
        "byte_widths_path": str(width_meta_path),
        "byte_widths_sha256": sha256_file(width_meta_path),
        "xsa_raw_output": str(out_jsonl),
        "xsa_raw_output_sha256": sha256_file(out_jsonl),
        "xsa_stderr": str(out_stderr),
        "xsa_stderr_sha256": sha256_file(out_stderr),
        "xsa_binary": str(XSA_BIN),
        "xsa_binary_sha256": sha256_file(XSA_BIN),
        "xsa_wall_seconds": round(wall, 3),
        "exact_budget": int(exact_budget),
        "schema_id": "sxgc-arch-b-token-view-next-token-schema-v1",
        "preflight_receipt_sha256": sha256_file(PREFLIGHT_RECEIPT),
        "preflight_tokens_sha256": sha256_file(PREFLIGHT_TOKENS),
        "tier1_manifest_sha256": sha256_file(ARCHIVE_MANIFEST),
        "prereg_md_sha256": sha256_file(PREREG_MD),
        "prereg_json_sha256": sha256_file(PREREG_JSON),
        "out": str(out_path),
        "out_sha256": sha256_file(out_path),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("ARCHIVE_OK " + json.dumps(meta), flush=True)


def host_phase(split: str, archive_path: Path, out_path: Path, gpu: int = 4):
    check_expected()
    with np.load(PREFLIGHT_TOKENS, allow_pickle=False) as z:
        pref = {k: z[k] for k in z.files}
    with np.load(archive_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    n_rows = len(data["docids"])
    split_code = 0 if split == "calibration" else 1
    expected_docs = 1746 if split == "calibration" else 1748
    if n_rows != expected_docs * 8:
        raise RuntimeError(f"rows {n_rows} != {expected_docs * 8}")
    import torch
    from natural_lora.model import load_host
    bundle = load_host("275m", train_lora=False, gpu_index=int(gpu),
                       gradient_checkpointing=False)
    lm = bundle["model"]
    lm.eval()
    lm.config.use_cache = False
    device_receipt = bundle["device"]
    vocab = int(lm.config.vocab_size)
    if vocab != 100352:
        raise RuntimeError("vocab mismatch")
    print("HOST_DEVICE " + json.dumps(device_receipt), flush=True)
    features = data["features"].copy()
    host_logprob = np.zeros(n_rows, dtype=np.float64)
    host_field = np.zeros((n_rows, 6), dtype=np.float32)
    host_top20_token = np.zeros((n_rows, 20), dtype=np.int32)
    host_top20_prob = np.zeros((n_rows, 20), dtype=np.float32)
    top_host_probs = np.zeros((n_rows, DEPTHS, TOP_K), dtype=np.float32)
    top_tokens = data["top_tokens"]
    top_counts = data["top_counts"]
    totals = data["totals"]
    present = data["present"].astype(bool)
    started = time.time()
    with torch.inference_mode():
        for row in range(n_rows):
            doc_index = int(data["doc_index"][row])
            p = int(data["token_index"][row])
            ids = pref["ids_0_39"][doc_index]
            context = ids[:p].astype(np.int64)
            target = int(data["target_token"][row])
            ids_t = torch.as_tensor(context[None, :], dtype=torch.long,
                                    device="cuda")
            target_t = torch.as_tensor([target], dtype=torch.long,
                                       device="cuda")
            hidden = lm.model(input_ids=ids_t).last_hidden_state[:, -1, :]
            logits = lm.lm_head(hidden).float()
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            got = log_probs.gather(1, target_t[:, None]).squeeze(1)
            host_logprob[row] = float(got.double().cpu().numpy()[0])
            entropy = -(probs * log_probs).sum(dim=1)
            top50 = torch.topk(log_probs, 50, dim=1).values
            top50_prob = top50.exp()
            top1 = top50_prob[:, 0]
            top2 = top50_prob[:, 1]
            host_field[row] = torch.stack([
                entropy / math.log(vocab), top1, top1 - top2,
                top50_prob[:, :5].sum(dim=1),
                top50_prob[:, :10].sum(dim=1),
                top50_prob.sum(dim=1)], dim=1).cpu().numpy().astype(np.float32)[0]
            top20_vals, top20_idx = torch.topk(log_probs, 20, dim=1)
            host_top20_token[row] = top20_idx.cpu().numpy()[0]
            host_top20_prob[row] = top20_vals.exp().cpu().numpy()[0].astype(np.float32)
            host_top5_tokens = top20_idx[:, :5]
            top_tok_t = torch.as_tensor(data["top_tokens"][row:row + 1],
                                        dtype=torch.long, device="cuda")
            top_cnt_t = torch.as_tensor(data["top_counts"][row:row + 1],
                                        dtype=torch.float64, device="cuda")
            totals_t = torch.as_tensor(data["totals"][row:row + 1],
                                       dtype=torch.float64, device="cuda")
            present_t = torch.as_tensor(data["present"][row:row + 1].astype(bool),
                                        dtype=torch.bool, device="cuda")
            valid = top_tok_t >= 0
            safe_tok = torch.where(valid, top_tok_t,
                                   torch.zeros_like(top_tok_t))
            gathered = probs.gather(1, safe_tok.reshape(1, -1)).reshape(
                1, DEPTHS, TOP_K)
            gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
            top_host_probs[row] = gathered.cpu().numpy()[0].astype(np.float32)
            host_max = probs.max(dim=1).values
            host_top1_tok = probs.argmax(dim=1)
            top1_token = top_tok_t[:, :, 0]
            top1_prob = gathered[:, :, 0]
            top1_count = top_cnt_t[:, :, 0]
            host_mass_top4 = gathered.sum(dim=-1)
            is_host_top1 = ((top1_token == host_top1_tok[:, None]) & present_t)
            in_host_top5 = (
                (top1_token[:, :, None] == host_top5_tokens[:, None, :]).any(
                    dim=-1) & present_t)
            q_top1 = (top1_count + FEATURE_ALPHA * top1_prob) / (
                totals_t + FEATURE_ALPHA)
            ratio = q_top1 / top1_prob.clamp_min(1e-38)
            log_q_over_p = torch.log(ratio.clamp_min(1e-38)).clamp(
                -10.0, 10.0) / 10.0
            feats_host = torch.stack([
                top1_prob, log_q_over_p,
                (top1_prob / host_max[:, None].clamp_min(1e-38)).clamp(0.0, 1.0),
                is_host_top1.double(), in_host_top5.double(),
                host_mass_top4], dim=-1)
            feats_np = feats_host.cpu().numpy().astype(np.float32)
            features[row:row + 1, :, 10:16] = feats_np
            features[row:row + 1, :, 10:16] *= data["present"][row:row + 1, :, None].astype(np.float32)
            if (row + 1) % 256 == 0 or row + 1 == n_rows:
                print(json.dumps({"split": split, "rows_done": row + 1,
                                  "seconds": round(time.time() - started, 2)}),
                      flush=True)
            del ids_t, target_t, hidden, logits, log_probs, probs, got, entropy, \
                top50, top50_prob, top1, top2, top20_vals, top20_idx, top_tok_t, \
                top_cnt_t, totals_t, present_t, valid, safe_tok, gathered, \
                host_max, host_top1_tok, top1_token, top1_prob, top1_count, \
                host_mass_top4, is_host_top1, in_host_top5, q_top1, ratio, \
                log_q_over_p, feats_host, feats_np
    del lm, bundle
    torch.cuda.empty_cache()
    data["features"] = features
    data["host_logprob"] = host_logprob
    data["host_field"] = host_field
    data["host_top20_token"] = host_top20_token
    data["host_top20_prob"] = host_top20_prob
    data["top_host_probs"] = top_host_probs
    np.savez(out_path, **data)
    meta = {
        "schema": "arch-b-xsa-field-host-extract-v1",
        "gate_id": "ARCH-B-XSA-FIELD-V1",
        "claim_row": "C0-ARCH-B-XSA-FIELD-DEV1",
        "split": split,
        "rows": n_rows,
        "gpu_index": int(gpu),
        "device": device_receipt,
        "model_size": "275m",
        "host_forward": "single-row, no padding",
        "vocab_size": vocab,
        "seconds": round(time.time() - started, 3),
        "archive_extract": str(archive_path),
        "archive_extract_sha256": sha256_file(archive_path),
        "preflight_receipt_sha256": sha256_file(PREFLIGHT_RECEIPT),
        "preflight_tokens_sha256": sha256_file(PREFLIGHT_TOKENS),
        "out": str(out_path),
        "out_sha256": sha256_file(out_path),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("HOST_OK " + json.dumps(meta), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=("calibration", "evaluation"))
    ap.add_argument("--phase", required=True, choices=("archive", "host"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive-in", default="")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--exact-budget", type=int, default=100000)
    args = ap.parse_args()
    if args.phase == "archive":
        archive_phase(args.split, Path(args.out), args.exact_budget)
    else:
        host_phase(args.split, Path(args.archive_in), Path(args.out), args.gpu)

if __name__ == "__main__":
    main()

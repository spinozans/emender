"""Bounded four-scale XSTK2 development query/support/branch ladder.

Read-only over four accepted development XSTK2 assets and the predeclared
122-pattern set. No host-model, serving, or production claim.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

XSA = "/home/erikg/sxgc/xsa/target/release/xsa"
PATTERNS = Path(
    "/home/erikg/sxgc/gates/receipts/architecture-b/token-space-index/"
    "100gb-preflight-oracle-plan-w127/predeclared_100gb_patterns.ids")
PATTERNS_SHA = "d3139b305cc16700484cdbefb9405ff756512e2150bd3b505a2045d59a276acd"
OUT = Path(
    "/mnt/nvme2n1/erikg/emend/natural-lora-v1/wave0/byte_native_dev1/"
    "xstk2_scale_ladder_v1")
SCALES = [
    ("100MB", "/mnt/nvme2n1/erikg/w131-int-work/100m/out/t.xstk2",
     62395272, "39bf09c44e7afc48490d20867e21dc6fa5eebaf6068aa83f4e418f0641a9dc5f"),
    ("1GB", "/mnt/nvme2n1/erikg/xstk2-1gb-w131/out/1gb.xstk2",
     619998856, "bd051d5aa95b6093c7c584fd65d264e2e8aafe234ae9277a3df42d994a736ae5"),
    ("10GB", "/mnt/nvme2n1/erikg/w131-int-work/a10/out/a10.xstk2",
     6230545696, "9b8e8748d4764f9f4da2812edb9fdc04a6d502fa7aa5082044068f732caef41f"),
    ("100GB", "/mnt/nvme2n1/erikg/xstk2-100gb-w131/out/pile-head100.xstk2",
     62178216096, "12928f050edffa9493339f4c05999333ce1d6993e829f2eb908496b4dac73802"),
]
SEP = 100278
TERM = 100279


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_time(path: Path) -> dict:
    d = {}
    if not path.exists():
        return d
    text = path.read_text(errors="replace")
    for line in text.splitlines():
        if "Elapsed (wall clock) time" in line:
            d["elapsed"] = line.split(":", 1)[1].strip()
        elif "Maximum resident set size" in line:
            try:
                d["max_rss_kb"] = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif "User time" in line:
            d["user_s"] = line.split(":", 1)[1].strip()
        elif "System time" in line:
            d["sys_s"] = line.split(":", 1)[1].strip()
    return d


def parse_journal(stderr: str) -> dict:
    out = {}
    for line in stderr.splitlines():
        if line.startswith("TOKEN_VIEW_OPEN "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out[k] = v
    return out


def run_op(scale: str, index_path: str, patterns_path: Path, op: str,
           out_dir: Path, exact_budget: int = 20000):
    out_jsonl = out_dir / f"{scale}_{op}.jsonl"
    err_path = out_dir / f"{scale}_{op}.stderr.log"
    time_path = out_dir / f"{scale}_{op}.time.txt"
    cmd = [
        "/usr/bin/time", "-v", "-o", str(time_path), XSA, "token-view",
        "--token-index", index_path, "--patterns", str(patterns_path),
        "--op", op, "--exact-budget", str(exact_budget), "-j", "8",
    ]
    t0 = time.time()
    with out_jsonl.open("wb") as fo, err_path.open("wb") as fe:
        proc = subprocess.run(cmd, stdout=fo, stderr=fe)
    wall = time.time() - t0
    stderr = err_path.read_text(errors="replace")
    return {
        "op": op, "rc": proc.returncode, "wall_s": round(wall, 3),
        "out": str(out_jsonl), "out_bytes": out_jsonl.stat().st_size,
        "out_sha256": sha256_file(out_jsonl), "stderr": str(err_path),
        "stderr_sha256": sha256_file(err_path),
        "time": parse_time(time_path), "journal": parse_journal(stderr),
    }


def summarize_next(records):
    status = {}
    total_support = sep_total = 0
    max_support = 0
    nonzero = 0
    hist_sizes = []
    top_tokens = {}
    for r in records:
        status[r["status"]] = status.get(r["status"], 0) + 1
        sup = int(r["raw_support"])
        total_support += sup
        max_support = max(max_support, sup)
        if sup > 0:
            nonzero += 1
        sep_total += int(r.get("sep_count", 0))
        hist = {int(k): int(v) for k, v in r.get("next_symbol_histogram", {}).items()}
        if TERM in hist:
            raise RuntimeError("TERM in histogram")
        if sum(hist.values()) != sup:
            raise RuntimeError("hist sum mismatch")
        hist_sizes.append(len(hist))
        if hist:
            tk = max(hist, key=lambda k: (hist[k], -k))
            top_tokens[str(tk)] = top_tokens.get(str(tk), 0) + 1
    return {
        "patterns": len(records), "status_counts": status,
        "nonzero_patterns": nonzero, "raw_support_total": total_support,
        "raw_support_max": max_support, "sep_total": sep_total,
        "hist_size_max": max(hist_sizes) if hist_sizes else 0,
        "hist_size_mean": (sum(hist_sizes) / len(hist_sizes)) if hist_sizes else 0,
        "top_argmax_counts": top_tokens,
    }


def summarize_count(records):
    status = {}
    total_support = sep_total = 0
    max_support = 0
    supports = {}
    for r in records:
        status[r["status"]] = status.get(r["status"], 0) + 1
        sup = int(r["raw_support"])
        total_support += sup
        max_support = max(max_support, sup)
        sep_total += int(r.get("sep_count", 0))
        supports[int(r["pattern_id"])] = sup
    return {
        "patterns": len(records), "status_counts": status,
        "raw_support_total": total_support, "raw_support_max": max_support,
        "sep_total": sep_total, "supports": supports,
    }


def summarize_branch(records):
    status = {}
    branch_sizes = []
    other_total = 0
    for r in records:
        status[r["status"]] = status.get(r["status"], 0) + 1
        branches = r.get("branches", [])
        branch_sizes.append(len(branches))
        other_total += int(r.get("other", 0))
        if r.get("truncated"):
            raise RuntimeError("branch response truncated")
        if sum(int(b.get("count", 0)) for b in branches) + other_total > int(r["raw_support"]):
            raise RuntimeError("branch accounting mismatch")
    return {
        "patterns": len(records), "status_counts": status,
        "branch_size_max": max(branch_sizes) if branch_sizes else 0,
        "branch_size_mean": (sum(branch_sizes) / len(branch_sizes)) if branch_sizes else 0,
        "other_total": other_total,
        "sum_branch_sizes": sum(branch_sizes),
    }


def main():
    if sha256_file(PATTERNS) != PATTERNS_SHA:
        raise RuntimeError("pattern ids hash mismatch")
    patterns = [line.strip() for line in PATTERNS.read_text().splitlines()
                if line.strip()]
    if len(patterns) != 122:
        raise RuntimeError(f"pattern count {len(patterns)}")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "xstk2-scale-ladder-v1",
        "scope": "development-only read-only four-scale XSTK2 query/support/branch ladder; no serving/production/scale claim",
        "xsa_binary": XSA,
        "xsa_binary_sha256": sha256_file(Path(XSA)),
        "patterns_file": str(PATTERNS),
        "patterns_file_sha256": PATTERNS_SHA,
        "pattern_count": len(patterns),
        "exact_budget": 20000,
        "scales": {},
    }
    for scale, path, expected_bytes, expected_logical in SCALES:
        p = Path(path)
        if not p.exists() or p.stat().st_size != expected_bytes:
            raise RuntimeError(f"asset size mismatch {scale}")
        sd = OUT / scale
        sd.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"scale": scale, "phase": "start", "bytes": expected_bytes}),
              flush=True)
        scale_res = {
            "container": path,
            "container_bytes": expected_bytes,
            "expected_logical_index_sha256": expected_logical,
            "ops": {},
        }
        # Run next/count/branch on all 122 patterns.
        for op in ("count", "next-token", "branch"):
            res = run_op(scale, path, PATTERNS, op, sd)
            scale_res["ops"][op] = res
            if res["rc"] != 0:
                raise RuntimeError(f"{scale} {op} failed rc={res['rc']}")
            journal = res["journal"]
            if journal.get("logical_index_sha256") != expected_logical:
                raise RuntimeError(f"{scale} logical mismatch")
            recs = [json.loads(l) for l in Path(res["out"]).read_text().splitlines() if l.strip()]
            if len(recs) != len(patterns):
                raise RuntimeError(f"{scale} {op} record count {len(recs)}")
            if op == "count":
                scale_res["count_summary"] = summarize_count(recs)
            elif op == "next-token":
                scale_res["next_summary"] = summarize_next(recs)
            else:
                scale_res["branch_summary"] = summarize_branch(recs)
            print(json.dumps({"scale": scale, "op": op, "rc": res["rc"],
                              "wall_s": res["wall_s"],
                              "max_rss_kb": res["time"].get("max_rss_kb")}),
                  flush=True)
        # Query only patterns with support <= exact_budget (explicit filter).
        supports = scale_res["count_summary"]["supports"]
        eligible_ids = [i for i in sorted(supports) if supports[i] <= 20000]
        over_ids = [i for i in sorted(supports) if supports[i] > 20000]
        sub_patterns = sd / f"{scale}_query_eligible.ids"
        sub_patterns.write_text(
            "".join(patterns[i] + "\n" for i in eligible_ids))
        scale_res["query_eligible_patterns"] = len(eligible_ids)
        scale_res["query_over_budget_pattern_ids"] = over_ids
        scale_res["query_eligible_ids_file"] = str(sub_patterns)
        scale_res["query_eligible_ids_sha256"] = sha256_file(sub_patterns)
        res = run_op(scale, path, sub_patterns, "query", sd)
        scale_res["ops"]["query"] = res
        if res["rc"] != 0:
            raise RuntimeError(f"{scale} query failed rc={res['rc']}")
        qrecs = [json.loads(l) for l in Path(res["out"]).read_text().splitlines() if l.strip()]
        if len(qrecs) != len(eligible_ids):
            raise RuntimeError(f"{scale} query record count {len(qrecs)} != {len(eligible_ids)}")
        if res["journal"].get("logical_index_sha256") != expected_logical:
            raise RuntimeError(f"{scale} query logical mismatch")
        scale_res["query_records"] = len(qrecs)
        print(json.dumps({"scale": scale, "op": "query", "rc": res["rc"],
                          "patterns": len(eligible_ids),
                          "over_budget": len(over_ids),
                          "wall_s": res["wall_s"],
                          "max_rss_kb": res["time"].get("max_rss_kb")}),
              flush=True)
        report["scales"][scale] = scale_res
    report_path = OUT / "ladder_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("LADDER_OK " + json.dumps({
        "report": str(report_path),
        "sha256": sha256_file(report_path),
    }), flush=True)


if __name__ == "__main__":
    main()

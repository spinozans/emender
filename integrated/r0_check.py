"""Validate the planted R0/R1 fixtures against the real XSA index.

Checks the mechanism, not the model: exact support retrieval, cross-document
agreement, disagreement closure, self-exclusion, mismatch/translation-guide
failure of the exact kernel, and two-hop reachability. Writes a receipt.
"""
from __future__ import annotations

import json
from pathlib import Path

from .clusters import MatchClusterer
from .docs import DocMap
from .gate import decide_agreement
from .xsa_client import Match, OneShotPositions


def check(out_dir: Path, xsa: str, agree_bytes: int = 32) -> dict:
    meta = json.loads((out_dir / "meta.json").read_text())
    cases = [json.loads(line) for line in
             (out_dir / "cases.jsonl").read_text().splitlines()]
    source = out_dir / "corpus.bin"
    index = out_dir / "r0.sxi2"
    clusterer = MatchClusterer(xsa, str(index), str(source),
                               k_positions=32, agree_bytes=agree_bytes)
    docs = DocMap(xsa, str(index))
    gate_c = {"gate_min_mem_len": 64, "agree_min_occ": 2,
              "agree_bytes": agree_bytes}
    results = []
    try:
        for rec in cases:
            query = bytes.fromhex(rec["query_hex"])
            match, clusters = clusterer.for_query(query)
            docids = docs.doc_of(match.positions) if match.positions else {}
            support_positions = {d: [] for d in rec["support_docids"]}
            for p, d in docids.items():
                if d in support_positions:
                    support_positions[d].append(p)
            observable_support = sorted(
                rec["other_support_docids"],
                key=lambda d: support_positions.get(d, []))
            other_positions = tuple(
                p for p, d in docids.items() if d in rec["other_support_docids"])
            other = Match(match.query_len, match.mem_len, match.qoff,
                          len(other_positions), other_positions)
            ok_other, why_other = decide_agreement(other, clusterer.source, gate_c)
            ok_all, why_all = decide_agreement(match, clusterer.source, gate_c)
            row = {
                "id": rec["id"],
                "condition": rec["condition"],
                "mem_len": match.mem_len,
                "occurrences": match.occurrences,
                "positions_truncated": match.truncated,
                "support_docids_seen": sorted(
                    d for d, ps in support_positions.items() if ps),
                "other_support": sorted(rec["other_support_docids"]),
                "other_positions": list(other_positions),
                "clusters": [
                    {"docid": c.docid, "n": c.weight,
                     "signature_sha256": __import__("hashlib").sha256(
                         c.signature).hexdigest()[:12]}
                    for c in clusters
                ],
                "gate_other": why_other,
                "gate_all": why_all,
            }
            hop_checks = []
            for hop in rec.get("hops", []):
                hq = bytes.fromhex(hop["query_hex"])
                hm, _ = clusterer.for_query(hq)
                hdoc = docs.doc_of(hm.positions) if hm.positions else {}
                target = bytes.fromhex(hop["target_hex"])
                hits = [p for p in hm.positions
                        if clusterer.source.slice(
                            p + hm.mem_len,
                            p + hm.mem_len + len(target)) == target]
                hop_checks.append({
                    "mem_len": hm.mem_len,
                    "positions": list(hm.positions),
                    "docids": hdoc,
                    "target_hits": hits,
                })
            row["hops_check"] = hop_checks
            row["pass"] = validate(rec, row, match, ok_other, why_other,
                                   ok_all, why_all)
            results.append(row)
    finally:
        clusterer.close()
    receipt = {
        "meta": meta,
        "agree_bytes": agree_bytes,
        "cases": results,
        "passed": sum(1 for r in results if r["pass"]),
        "total": len(results),
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"[r0-check] {receipt['passed']}/{receipt['total']} passed", flush=True)
    return receipt


def validate(rec, row, match, other_ok, other_why, all_ok, all_why) -> bool:
    cond = rec["condition"]
    if cond == "unique":
        return row["mem_len"] == 64 and not other_ok
    if cond in ("agree3", "agree4"):
        return (row["mem_len"] == 64 and all_ok and other_ok
                and other_why.get("rule") == "agreement"
                and len(rec["other_support_docids"]) >= 2)
    if cond == "disagree3":
        return (row["mem_len"] == 64 and not all_ok and not other_ok
                and other_why["reason"] in ("continuations_disagree",
                                            "below_agreement_floor"))
    if cond == "mismatch":
        return row["mem_len"] < 64
    if cond == "translation_guide":
        return row["mem_len"] < 64
    if cond == "multihop":
        return (row["mem_len"] == 64
                and len(row["hops_check"]) == 2
                and all(h["mem_len"] == 64 and h["target_hits"]
                        for h in row["hops_check"]))
    return False


class _Unused:
    pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/r0")
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--agree-bytes", type=int, default=32)
    args = ap.parse_args()
    check(Path(args.out), args.xsa, args.agree_bytes)

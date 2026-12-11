"""Join cluster features with measured NLL to test the gate hypothesis.

For every cut we know (a) structural features of the retrieved evidence and
(b) whether showing that evidence actually helped the host (measured bits/byte,
not a proxy). At n=60 a fitted classifier would overfit, so this reports
conditional tables instead: does the structural signal *predict* benefit?

Label convention: ``delta = bpb(no-store) - bpb(show)``; positive means the
evidence helped.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_rows(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        out.setdefault(rec["id"], {})[rec["arm"]] = rec
    return out


def show_arm(corpus: str) -> str:
    return "self-included" if corpus == "in_index" else "always-show"


def band(mem_len: int) -> str:
    if mem_len >= 64:
        return "64"
    if mem_len >= 32:
        return "32-63"
    if mem_len >= 16:
        return "16-31"
    return "<16"


def analyse(features: Path, runs: Path) -> dict:
    feats = {}
    for line in features.read_text().splitlines():
        rec = json.loads(line)
        feats[rec["id"]] = rec
    scored = load_rows(runs)
    rows = []
    for rid, arms in scored.items():
        f = feats.get(rid)
        if f is None or "no-store" not in arms:
            continue
        corpus = f["corpus"]
        arm = show_arm(corpus)
        if arm not in arms:
            continue
        base, show = arms["no-store"], arms[arm]
        if base["target_nbytes"] != show["target_nbytes"]:
            continue
        rows.append({
            "id": rid, "corpus": corpus,
            "bpb_base": base["bpb"], "bpb_show": show["bpb"],
            "delta": base["bpb"] - show["bpb"],
            "mem_len": f["features"]["mem_len"],
            "occurrences": f["features"]["occurrences"],
            "n_clusters": f["features"]["n_clusters"],
            "top_share": f["features"]["top_cluster_share"],
            "entropy": f["features"]["cluster_weight_entropy_bits"],
            "ext_docs": f["structure"]["n_external_documents"],
            "ext_pos": f["structure"]["n_external_positions"],
            "self_pos": f["structure"]["has_self_position"],
        })
    out = {"rows": len(rows), "by_corpus": {}}
    for corpus in ("in_index", "fresh"):
        cr = [r for r in rows if r["corpus"] == corpus]
        if not cr:
            continue
        deltas = [r["delta"] for r in cr]
        entry = {
            "n": len(cr),
            "mean_delta": sum(deltas) / len(deltas),
            "wins": sum(1 for d in deltas if d > 0),
            "losses": sum(1 for d in deltas if d < 0),
            "mean_bpb_base": sum(r["bpb_base"] for r in cr) / len(cr),
            "mean_bpb_show": sum(r["bpb_show"] for r in cr) / len(cr),
        }
        groups = defaultdict(list)
        for r in cr:
            groups[(band(r["mem_len"]), min(r["ext_docs"], 2))].append(r["delta"])
        entry["by_mem_len_and_ext_docs"] = {
            f"mem:{k[0]}|ext_docs>=2:{bool(k[1])}": {
                "n": len(v),
                "mean_delta": sum(v) / len(v),
                "wins": sum(1 for d in v if d > 0),
                "losses": sum(1 for d in v if d < 0),
            }
            for k, v in sorted(groups.items())
        }
        out["by_corpus"][corpus] = entry
        out.setdefault("detail", {})[corpus] = cr
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",
                    default="/mnt/nvme2n1/erikg/emend/integrated/features/dev.jsonl")
    ap.add_argument("--runs",
                    default="/mnt/nvme2n1/erikg/emend/integrated/runs4b/dev-T1_block_first.jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = analyse(Path(args.features), Path(args.runs))
    summary = {k: v for k, v in result.items() if k != "detail"}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))

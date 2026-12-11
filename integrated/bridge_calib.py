"""Calibrate `xsa bridge` on planted bridges with known ground truth.

The r0 fixture contains documents whose continuations recur in *other* known
documents (agree3/agree4) and a two-hop chain (query -> bridge -> answer), so
recall against row budget is measurable instead of assumed. pf-10gb is useless
for this: it is repetitive enough that the first row examined qualifies and the
answer saturates the length cap.

Reported per budget: found rate, complete vs budget_exhausted, rows_examined
distribution, wall time, and whether the witness landed in a document other
than the excluded one (correctness, not just presence).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from .xsa_client import _argv


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, int(q * len(xs)) - 1)] if xs else None


def run(xsa: str, container: str, corpus: str, cases: list[dict],
        budgets: list[int], max_len: int) -> dict:
    out = {"container": container, "cases": len(cases), "by_budget": {}}
    for budget in budgets:
        rows = []
        for case in cases:
            cmd = [xsa, "bridge", container,
                   "--from-pos", str(case["from_pos"]),
                   "--exclude-doc", str(case["exclude_doc"]),
                   "--corpus", corpus,
                   "--max-len", str(max_len),
                   "--row-budget", str(budget)]
            r = subprocess.run(_argv(cmd), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=900)
            if r.returncode != 0:
                rows.append({"id": case["id"], "error":
                             r.stderr[-200:].decode("utf-8", "replace")})
                continue
            try:
                j = json.loads(r.stdout.decode("utf-8", "replace")
                               .strip().splitlines()[-1])
            except Exception:
                rows.append({"id": case["id"], "unparsed":
                             r.stdout[:160].decode("utf-8", "replace")})
                continue
            witness_doc = j.get("docid")
            rows.append({
                "id": case["id"],
                "found": j.get("found"),
                "complete": j.get("complete"),
                "budget_exhausted": j.get("budget_exhausted"),
                "L": j.get("L"),
                "rows_examined": j.get("rows_examined"),
                "witness_docid": witness_doc,
                "expected_docids": case["expected_docids"],
                "witness_in_expected": (witness_doc in case["expected_docids"]
                                        if witness_doc is not None else None),
                "witness_outside_excluded": (witness_doc != case["exclude_doc"]
                                             if witness_doc is not None else None),
            })
        ok = [r for r in rows if "error" not in r and "unparsed" not in r]
        out["by_budget"][str(budget)] = {
            "n": len(ok),
            "found_rate": (sum(1 for r in ok if r["found"]) / len(ok)) if ok else None,
            "complete_rate": (sum(1 for r in ok if r["complete"]) / len(ok)) if ok else None,
            "exhausted_rate": (sum(1 for r in ok if r["budget_exhausted"]) / len(ok)) if ok else None,
            "witness_hit_expected_rate": (
                sum(1 for r in ok if r["witness_in_expected"]) / len(ok)) if ok else None,
            "rows_examined_p50": pct([r["rows_examined"] for r in ok
                                      if r["rows_examined"] is not None], 0.5),
            "rows_examined_p95": pct([r["rows_examined"] for r in ok
                                      if r["rows_examined"] is not None], 0.95),
            "rows": rows,
        }
        summary = {k: v for k, v in out["by_budget"][str(budget)].items()
                   if k != "rows"}
        print(json.dumps({"budget": budget, **summary}), flush=True)
    return out


def r0_cases(fixture_dir: Path, source: Path) -> list[dict]:
    data = source.read_bytes()
    cases = []
    for line in (fixture_dir / "cases.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["condition"] not in ("agree3", "agree4", "multihop"):
            continue
        # Bridge from the first support document: its continuation should be
        # witnessed in the *other* planted documents.
        hops = rec.get("hops") or []
        if hops:
            target = bytes.fromhex(hops[1]["query_hex"])
            exclude_doc = hops[0]["docid"]
            pos = data.find(target)
            expected = [hops[1]["docid"]]
        else:
            target = bytes.fromhex(rec["query_hex"])
            exclude_doc = rec["support_docids"][0]
            pos = data.find(target)
            expected = [d for d in rec["support_docids"] if d != exclude_doc]
        if pos < 0:
            continue
        cases.append({"id": rec["id"], "from_pos": pos,
                      "exclude_doc": exclude_doc,
                      "expected_docids": expected})
    return cases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsa", default="/home/erikg/.cargo/bin/xsa-4527fc107c7f")
    ap.add_argument("--r0", default="/mnt/nvme2n1/erikg/emend/integrated/r0")
    ap.add_argument("--r2", default=None,
                    help="R2 dir: near-unique documents, mostly-failing bridges")
    ap.add_argument("--budgets", default="1,2,4,8,32")
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/receipts/bridge_calib.json")
    args = ap.parse_args()
    if args.r2:
        r2 = Path(args.r2)
        manifest = json.loads((r2 / "docs_manifest.json").read_text())
        cases = []
        for row in manifest:
            if row.get("task_id") is None:
                continue
            for frac in (0.25, 0.5, 0.75):
                span = row["end"] - row["start"]
                pos = row["start"] + int(span * frac)
                cases.append({"id": f"{row['filename']}@{frac}", "from_pos": pos,
                              "exclude_doc": row["docid"],
                              "expected_docids": []})
        print(f"[calib] near-unique cases: {len(cases)}", flush=True)
        result = run(args.xsa, str(r2 / "r2.sxi2"), str(r2 / "corpus.bin"),
                     cases, [int(x) for x in args.budgets.split(",")],
                     args.max_len)
    else:
        r0 = Path(args.r0)
        cases = r0_cases(r0, r0 / "corpus.bin")
        print(f"[calib] planted bridge cases: {len(cases)}", flush=True)
        result = run(args.xsa, str(r0 / "r0.sxi2"), str(r0 / "corpus.bin"),
                     cases, [int(x) for x in args.budgets.split(",")],
                     args.max_len)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}", flush=True)

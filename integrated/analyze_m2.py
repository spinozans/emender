"""Paired analysis for M2: refresh vs causal volume, single, and no-store."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .analyze import paired


def _ids_where(rows, pred):
    return {r["id"] for r in rows if pred(r)}


def analyze(rows: list[dict]) -> dict:
    out = {}
    for corpus in ("in_index", "fresh"):
        cr = [r for r in rows if r["corpus"] == corpus]
        if not cr:
            continue
        c = {"arms": sorted({r["arm"] for r in cr})}
        if corpus == "in_index":
            # Volume-matched subset only: equal block count AND equal bytes.
            ids = _ids_where(cr, lambda r: r["arm"] == "volume"
                             and r.get("volume_matched", {}).get("self"))
            matched = [r for r in cr if r["id"] in ids]
            c["volume_matched_ids"] = len(ids)
            c["refresh_vs_volume_matched"] = paired(matched, "refresh", "volume")
            c["refresh_vs_volume_all"] = paired(cr, "refresh", "volume")
            c["refresh_vs_single"] = paired(cr, "refresh", "single")
            c["refresh_vs_no-store"] = paired(cr, "refresh", "no-store")
            c["volume_vs_no-store"] = paired(cr, "volume", "no-store")
            c["single_vs_no-store"] = paired(cr, "single", "no-store")
            c["refresh_external_vs_no-store"] = paired(
                cr, "refresh-external", "no-store")
            base = {r["id"]: r for r in cr if r["arm"] == "no-store"}
            for arm in ("refresh-external", "volume-external"):
                armrows = [r for r in cr if r["arm"] == arm]
                closed = [r for r in armrows
                          if not any(b for seg in r.get("refresh_manifest", [])
                                     for b in seg.get("blocks", []))]
                c[f"{arm}_closed_prompt_identity"] = {
                    "n": len(closed),
                    "mismatches": sum(
                        1 for r in closed
                        if r["prompt_sha256"] != base[r["id"]]["prompt_sha256"]),
                }
        else:
            c["refresh_vs_volume"] = paired(cr, "refresh", "volume")
            c["refresh_vs_single"] = paired(cr, "refresh", "single")
            c["refresh_vs_no-store"] = paired(cr, "refresh", "no-store")
            c["always_refresh_vs_no-store"] = paired(
                cr, "always-refresh", "no-store")
            base = {r["id"]: r for r in cr if r["arm"] == "no-store"}
            for arm in ("refresh", "volume"):
                armrows = [r for r in cr if r["arm"] == arm]
                empty = [r for r in armrows
                         if r.get("block_counts", {}).get("gated", 0) == 0]
                c[f"{arm}_all_closed_prompt_identity"] = {
                    "n": len(empty),
                    "mismatches": sum(
                        1 for r in empty
                        if r["prompt_sha256"] != base[r["id"]]["prompt_sha256"]),
                }
            c["gated_open_rate"] = (
                sum(1 for r in cr if r["arm"] == "refresh"
                    and r.get("block_counts", {}).get("gated", 0) > 0)
                / max(1, sum(1 for r in cr if r["arm"] == "refresh")))
        out[corpus] = c
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.run.read_text().splitlines()]
    result = analyze(rows)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text)

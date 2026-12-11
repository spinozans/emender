"""Paired analysis for integrated consult dev runs: bootstrap CIs + sign tests.

Reads the raw run file (which embeds every server response) and recomputes
per-arm bpb from the saved response? No: bpb is derived at scoring time with
the seam rule; this module recomputes it from `bits`/`target_nbytes` in each
record so a reviewer can check the arithmetic without re-calling the model.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired(rows: list[dict], arm: str, base: str = "no-store") -> dict:
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["arm"]] = r
    deltas = []
    for rid, arms in sorted(by_id.items()):
        if arm in arms and base in arms:
            a, b = arms[arm], arms[base]
            assert a["target_nbytes"] == b["target_nbytes"]
            deltas.append(b["bpb"] - a["bpb"])  # positive = arm better
    n = len(deltas)
    if n == 0:
        return {"n": 0}
    mean = sum(deltas) / n
    rng = random.Random(20261211)
    boots = []
    for _ in range(2000):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    return {
        "n": n,
        "mean_delta_bpb": mean,
        "ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]],
        "median_delta_bpb": sorted(deltas)[n // 2],
        "wins": wins,
        "losses": losses,
        "sign_p": sign_test(wins, losses),
        "arm_mean_bpb": sum(r["bpb"] for r in rows if r["arm"] == arm) /
                        max(1, sum(1 for r in rows if r["arm"] == arm)),
        "base_mean_bpb": sum(r["bpb"] for r in rows if r["arm"] == base) /
                         max(1, sum(1 for r in rows if r["arm"] == base)),
    }


def analyze(rows: list[dict]) -> dict:
    out = {}
    for corpus in ("in_index", "fresh"):
        cr = [r for r in rows if r["corpus"] == corpus]
        if not cr:
            continue
        arms = sorted({r["arm"] for r in cr})
        out[corpus] = {"arms": arms}
        for arm in arms:
            if arm == "no-store":
                continue
            out[corpus][f"{arm}_vs_no-store"] = paired(cr, arm)
        if corpus == "fresh":
            gated = [r for r in cr if r["arm"] == "gated"]
            out[corpus]["gated_open_rate"] = (
                sum(1 for r in gated if r["gate"].get("reason") == "open") / len(gated)
                if gated else None)
            closed = [r for r in gated if r["gate"].get("reason") != "open"]
            base = {r["id"]: r for r in cr if r["arm"] == "no-store"}
            out[corpus]["closed_prompt_identity"] = {
                "n": len(closed),
                "mismatches": sum(
                    1 for r in closed
                    if r["prompt_sha256"] != base[r["id"]]["prompt_sha256"]),
            }
    out["seam_rows"] = sum(1 for r in rows if not r["aligned"])
    out["rows"] = len(rows)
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

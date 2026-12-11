"""Paired analysis for R2 action rollouts (no judge)."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .analyze import sign_test


def load_arm(run_root: Path, arm: str) -> dict[str, dict]:
    out = {}
    base = run_root / arm
    if not base.exists():
        return out
    for path in sorted(base.glob("*/result.json")):
        row = json.loads(path.read_text())
        out[row["task_id"]] = row
    return out


def task_score(row: dict) -> float:
    return 1.0 if row.get("verification", {}).get("passed") else 0.0


def subgoal_score(row: dict) -> float:
    verification = row.get("verification", {})
    checks = verification.get("checks", {})
    if not checks:
        return 0.0
    required = verification.get("required")
    if required is not None:
        if not required:
            return 0.0
        return sum(1.0 for k in required if checks.get(k)) / len(required)
    return sum(1.0 for v in checks.values() if v) / len(checks)


def paired_diff(a: dict[str, dict], b: dict[str, dict], score=task_score) -> dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    diffs = [score(b[i]) - score(a[i]) for i in ids]
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    rng = random.Random(20261211)
    boots = []
    for _ in range(2000):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    return {
        "n": len(ids),
        "mean_delta": sum(diffs) / len(diffs),
        "ci95": [boots[int(0.025 * len(boots))],
                 boots[int(0.975 * len(boots)) - 1]],
        "wins": wins,
        "losses": losses,
        "sign_p": sign_test(wins, losses),
    }


def summarize(run_specs: list[tuple[Path, str]]) -> dict:
    arms = {}
    for root, arm in run_specs:
        rows = load_arm(root, arm)
        if not rows:
            continue
        by_kind = defaultdict(list)
        for row in rows.values():
            by_kind[row["kind"]].append(row)
        arms[arm] = {
            "n": len(rows),
            "pass_rate": sum(task_score(r) for r in rows.values()) / len(rows),
            "subgoal_rate": sum(subgoal_score(r) for r in rows.values()) / len(rows),
            "mean_steps": sum(len(r.get("steps", [])) for r in rows.values()) / len(rows),
            "mean_memory_calls": sum(r.get("memory_calls", 0) for r in rows.values()) / len(rows),
            "by_kind": {
                kind: {
                    "n": len(rs),
                    "pass_rate": sum(task_score(r) for r in rs) / len(rs),
                    "subgoal_rate": sum(subgoal_score(r) for r in rs) / len(rs),
                }
                for kind, rs in sorted(by_kind.items())
            },
        }
    out = {"arms": arms, "comparisons": {}}
    if "no_memory" in arms:
        base = load_arm(next(root for root, arm in run_specs if arm == "no_memory"),
                        "no_memory")
        for root, arm in run_specs:
            if arm == "no_memory":
                continue
            rows = load_arm(root, arm)
            out["comparisons"][f"{arm}_vs_no_memory"] = {
                "pass": paired_diff(base, rows, task_score),
                "subgoal": paired_diff(base, rows, subgoal_score),
            }
    for i, (root_a, arm_a) in enumerate(run_specs):
        for root_b, arm_b in run_specs[i + 1:]:
            a = load_arm(root_a, arm_a)
            b = load_arm(root_b, arm_b)
            out["comparisons"][
                f"{root_a.name}:{arm_a}_vs_{root_b.name}:{arm_b}"] = {
                "pass": paired_diff(a, b, task_score),
                "subgoal": paired_diff(a, b, subgoal_score),
            }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/mnt/nvme2n1/erikg/emend/integrated/r2_runs")
    ap.add_argument("--run", action="append", required=True,
                    help="run_id:arm (repeatable)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    specs = []
    for item in args.run:
        run_id, arm = item.rsplit(":", 1)
        specs.append((Path(args.base) / run_id, arm))
    result = summarize(specs)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)

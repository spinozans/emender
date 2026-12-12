"""Paired analysis for the G1 (scalar gate) vs G2 (wide gate) study.

Reads the three result files, verifies that they scored the same item ids,
and reports positive exact, control abstention/hallucination, paired
McNemar exact p, and the compose guardrail.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from pathlib import Path

ARMS = ("a3", "prompt", "none")
NUM = None


def load(path: str) -> dict[tuple[str, str], dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]
    return {(r["arm"], r["id"]): r for r in rows}


def sign_test(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def score_row(row: dict, mode: str) -> bool:
    """Span scoring is reported both strict and prefix-exact.

    The model is trained to emit the answer span and frequently continues
    afterwards. Strict full-string equality would count a correct 8-byte
    answer followed by drift as wrong, exactly the extraction error the A3
    lane had to correct for numeric answers.
    """
    if not row["is_control"] and row["kind"] == "span" and mode == "prefix":
        return row["generated"].strip().startswith(row["expected"].strip())
    return bool(row["correct"])


def paired(a: dict, b: dict, *, arm: str, control: bool,
           mode: str = "strict") -> dict:
    ids = [i for (ar, i), r in a.items()
           if ar == arm and r["is_control"] == control
           and (arm, i) in b]
    ids.sort()
    n = len(ids)
    if not n:
        return {"n": 0}
    a_ok = [score_row(a[(arm, i)], mode) for i in ids]
    b_ok = [score_row(b[(arm, i)], mode) for i in ids]
    only_a = sum(x and not y for x, y in zip(a_ok, b_ok))
    only_b = sum(y and not x for x, y in zip(a_ok, b_ok))
    rng = random.Random(20261212)
    deltas = []
    for _ in range(10000):
        ix = [rng.randrange(n) for _ in range(n)]
        deltas.append(sum(b_ok[j] - a_ok[j] for j in ix) / n)
    deltas.sort()
    return {"n": n, "a_correct": sum(a_ok) / n, "b_correct": sum(b_ok) / n,
            "delta_b_minus_a": (sum(b_ok) - sum(a_ok)) / n,
            "a_only": only_a, "b_only": only_b,
            "sign_p_two_sided": sign_test(only_b, only_a),
            "bootstrap95": [deltas[250], deltas[9749]]}


def suite(a: dict, b: dict, *, arm: str) -> dict:
    return {"positive": {m: paired(a, b, arm=arm, control=False, mode=m)
                         for m in ("strict", "prefix")},
            "control": paired(a, b, arm=arm, control=True),
            "positive_N": sum(1 for ar, r in a.items()
                              if ar == arm and not r["is_control"]),
            "control_N": sum(1 for ar, r in a.items()
                             if ar == arm and r["is_control"]),
            "a_hallucinated_control": sum(
                1 for ar, r in a.items()
                if ar == arm and r["is_control"] and not r["abstained"]) /
                max(1, sum(1 for ar, r in a.items()
                           if ar == arm and r["is_control"])),
            "b_hallucinated_control": sum(
                1 for ar, r in b.items()
                if ar == arm and r["is_control"] and not r["abstained"]) /
                max(1, sum(1 for ar, r in b.items()
                           if ar == arm and r["is_control"]))}


def compose(a: dict, b: dict, *, arm: str) -> dict:
    ids = [i for (ar, i), r in a.items() if ar == arm
           and not r["is_control"] and (arm, i) in b]
    if not ids:
        return {"n": 0}
    return {"n": len(ids),
            "a_exact": sum(bool(a[(arm, i)]["correct"]) for i in ids) / len(ids),
            "b_exact": sum(bool(b[(arm, i)]["correct"]) for i in ids) / len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True)
    ap.add_argument("--g2", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root",
                    default="/mnt/nvme2n1/erikg/emend/integrated/a3runs")
    args = ap.parse_args()
    g1, g2, fr = load(args.g1), load(args.g2), load(args.frozen)
    item_sets = [{(ar, i) for ar, i in run if ar == "a3"}
                 for run in (g1, g2, fr)]
    assert item_sets[0] == item_sets[1] == item_sets[2], "item sets differ"
    out = {"g1_vs_g2": {arm: suite(g1, g2, arm=arm) for arm in ARMS},
           "frozen": {arm: suite(fr, fr, arm=arm) for arm in ARMS}}
    root = Path(args.root)
    stems = {n: Path(p).stem for n, p in
             (("g1", args.g1), ("g2", args.g2), ("frozen", args.frozen))}
    cs = {n: load(str(root / f"compose_{stems[n]}.jsonl")) for n in stems}
    out["compose_guardrail"] = {
        "frozen": compose(cs["frozen"], cs["frozen"], arm="prompt"),
        "g1_prompt": compose(cs["frozen"], cs["g1"], arm="prompt"),
        "g2_prompt": compose(cs["frozen"], cs["g2"], arm="prompt"),
        "g1_a3": compose(cs["frozen"], cs["g1"], arm="a3"),
        "g2_a3": compose(cs["frozen"], cs["g2"], arm="a3"),
    }
    chat_paths = {n: root / f"compose_chat_{stems[n]}.jsonl" for n in stems}
    if all(p.exists() for p in chat_paths.values()):
        cc = {n: load(str(p)) for n, p in chat_paths.items()}
        out["compose_chat_guardrail"] = {
            "frozen": compose(cc["frozen"], cc["frozen"], arm="prompt"),
            "g1_prompt": compose(cc["frozen"], cc["g1"], arm="prompt"),
            "g2_prompt": compose(cc["frozen"], cc["g2"], arm="prompt"),
        }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

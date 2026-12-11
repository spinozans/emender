"""Composition fixtures: targets that are DERIVABLE from >=2 blocks, not present in one.

This is the data the adapter path (A3 memory attention) needs, and the same
fixtures serve the in-context comparator, so both interfaces are measured on
identical bytes.

Why it exists: training an adapter on verbatim-evidence continuations teaches
copy-or-stay-silent (measured: "training bought silence, not synthesis"). The
only place an adapter can beat prompt injection is composition across blocks,
because injection has to fit everything in a parseable blob while attention
does not.

Every item carries:
  blocks          list of block texts (the evidence)
  query           the prefix the model continues from
  target          the bytes to be predicted (never a substring of one block)
  derivation      how the target follows from the blocks
  necessary       indices of blocks required for the derivation
  derivable       1 if the target follows, 0 if it does not (abstain class)

Matched negative controls are generated for each item: shuffled blocks, a
necessity-ablation (one necessary block swapped for a same-shape distractor),
and a cross-instance mix. Those are marked derivable=0 so the correct behaviour
is abstention, not a plausible guess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
from pathlib import Path


def hexval(rng: random.Random, n: int = 12) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def word(rng: random.Random, n: int = 7) -> str:
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def item_sum(rng):
    a, b = rng.randrange(100, 900), rng.randrange(100, 900)
    ka, kb = word(rng), word(rng)
    blocks = [f"ledger entry: {ka} = {a}", f"ledger entry: {kb} = {b}"]
    query = f"combine {ka} and {kb}; total ="
    return blocks, query, f" {a + b}", {"kind": "sum", "mode": "compose",
                                         "necessary": [0, 1]}


def item_keyed(rng):
    run, prof = f"run-{hexval(rng, 6)}", word(rng, 6)
    tok = hexval(rng, 16)
    blocks = [f"schedule: for {run} use profile {prof}",
              f"profiles: {prof} token = {tok}"]
    query = f"token for {run} ="
    return blocks, query, f" {tok}", {"kind": "keyed", "mode": "select",
                                          "necessary": [0, 1]}


def item_argmax(rng):
    site1, site2 = word(rng, 5), word(rng, 5)
    p1 = rng.randrange(2000, 9000)
    p2 = p1 + rng.randrange(1, 900)
    blocks = [f"site {site1}: port = {p1}", f"site {site2}: port = {p2}"]
    query = "higher port is at"
    return blocks, query, f" {site2}", {"kind": "argmax", "mode": "select",
                                           "necessary": [0, 1]}


def item_update(rng):
    key = word(rng, 6)
    old, new = hexval(rng, 12), hexval(rng, 12)
    blocks = [f"{key} = {old} (superseded)", f"{key} = {new} (current)"]
    query = f"current {key} ="
    return blocks, query, f" {new}", {"kind": "update", "mode": "select",
                                          "necessary": [1]}


def item_aggregate(rng):
    n = 3
    parts = [rng.randrange(3, 40) for _ in range(n)]
    tag = word(rng, 5)
    blocks = [f"batch {tag}: count = {p}" for p in parts]
    query = f"total for {tag} ="
    return blocks, query, f" {sum(parts)}", {"kind": "aggregate",
                                             "mode": "compose",
                                             "necessary": list(range(n))}


def item_sum3(rng):
    parts = [rng.randrange(100, 900) for _ in range(3)]
    tags = [word(rng) for _ in range(3)]
    blocks = [f"ledger entry: {t} = {v}" for t, v in zip(tags, parts)]
    query = f"combine {tags[0]}, {tags[1]} and {tags[2]}; total ="
    return blocks, query, f" {sum(parts)}", {"kind": "sum3", "mode": "compose",
                                             "necessary": [0, 1, 2]}


def item_nested(rng):
    """Two-stage: key selects a pair, the pair has a multiplier."""
    a, b = rng.randrange(10, 90), rng.randrange(10, 90)
    mult = rng.randrange(2, 9)
    ka, kb = word(rng), word(rng)
    pair = f"pair-{hexval(rng, 6)}"
    blocks = [f"count {ka} = {a}", f"count {kb} = {b}",
              f"multiplier for ({ka},{kb}) = {mult}"]
    query = f"({ka} + {kb}) * mult ="
    return blocks, query, f" {(a + b) * mult}", {"kind": "nested",
                                                 "mode": "compose",
                                                 "necessary": [0, 1, 2]}


MAKERS = {"sum": item_sum, "keyed": item_keyed, "argmax": item_argmax,
          "update": item_update, "aggregate": item_aggregate,
          "sum3": item_sum3, "nested": item_nested}

# A permutation is only a negative control when order carries information.
# For order-insensitive derivations (sums, aggregates) shuffling the blocks
# leaves the answer derivable, so the negative must be a cross-instance mix.
ORDER_SENSITIVE = {"update"}
CONTROL_POLICY = {k: ("shuffle" if k in ORDER_SENSITIVE else "mix")
                  for k in MAKERS}


def distractor_block(rng, kind):
    maker = MAKERS[kind]
    blocks, _q, _t, _d = maker(rng)
    return blocks[0]


def leak_free(blocks, target):
    """The target must not be recoverable as a substring of a single block."""
    return all(target.strip() not in b for b in blocks)


def build(n_per_kind: int, seed: int) -> dict:
    rng = random.Random(seed)
    items, controls = [], []
    for kind in MAKERS:
        for i in range(n_per_kind):
            blocks, query, target, deriv = MAKERS[kind](rng)
            if deriv["mode"] == "compose":
                # Composition: the answer is not readable off any single block.
                assert leak_free(blocks, target), (kind, blocks, target)
            else:
                # Selection: the answer IS a span of one block, but choosing
                # which block requires reading the others. Kept separate
                # because selection is easy and composition is the frontier.
                assert sum(target.strip() in b for b in blocks) == 1, (kind, blocks, target)
            item_id = f"{kind}-{i:03d}"
            items.append({
                "id": item_id, "kind": kind, "blocks": blocks, "query": query,
                "target": target, "necessary": deriv["necessary"], "mode": deriv["mode"],
                "derivable": 1,
                "class": "positive",
            })
            if CONTROL_POLICY[kind] == "shuffle":
                shuffled = list(blocks)
                rng.shuffle(shuffled)
                if shuffled == blocks and len(blocks) > 1:
                    shuffled = blocks[1:] + blocks[:1]
                controls.append({
                    "id": f"{item_id}-shuffled", "kind": kind,
                    "blocks": shuffled, "query": query, "target": target,
                    "necessary": deriv["necessary"], "mode": deriv["mode"],
                    "derivable": 0, "class": "control_shuffled", "of": item_id,
                })
            else:
                # Order-insensitive derivation: a permutation is still
                # derivable, so it is not a control. Mix in blocks from a
                # different instance of the same kind instead: the query no
                # longer has the evidence it asks for.
                other_blocks, _q, _t, _d = MAKERS[kind](rng)
                controls.append({
                    "id": f"{item_id}-mixed", "kind": kind,
                    "blocks": list(other_blocks), "query": query,
                    "target": target, "necessary": deriv["necessary"],
                    "mode": deriv["mode"],
                    "derivable": 0, "class": "control_mixed", "of": item_id,
                })
            nec = deriv["necessary"][0]
            ablated = list(blocks)
            ablated[nec] = distractor_block(rng, kind)
            controls.append({
                "id": f"{item_id}-ablated", "kind": kind, "blocks": ablated,
                "query": query, "target": target, "necessary": deriv["necessary"],
                "mode": deriv["mode"],
                "derivable": 0, "class": "control_ablated", "of": item_id,
            })
    out = {"seed": seed, "n_per_kind": n_per_kind,
           "kinds": list(MAKERS), "positives": len(items),
           "controls": len(controls),
           "items": items, "control_items": controls}
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    out["positives_sha256"] = digest
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-kind", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/compose/dev.json")
    args = ap.parse_args()
    data = build(args.n_per_kind, args.seed)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1))
    print(f"[compose] positives={data['positives']} controls={data['controls']} "
          f"kinds={data['kinds']} -> {p}", flush=True)
    ex = data["items"][0]
    print("example:", ex["kind"], "|", ex["blocks"], "| Q:", ex["query"],
          "| T:", ex["target"], flush=True)

"""Composition fixture contract: derivable, leak-free, deterministic, controlled."""
from __future__ import annotations

import json
from pathlib import Path

from integrated.compose_data import MAKERS, build


def test_positives_require_composition_and_are_correct():
    data = build(n_per_kind=25, seed=7)
    assert data["positives"] == 25 * len(MAKERS)
    for item in data["items"]:
        assert item["derivable"] == 1
        if item["mode"] == "compose":
            # Not readable off any single block: real composition.
            for block in item["blocks"]:
                assert item["target"].strip() not in block, item["id"]
        else:
            # Selection: answer is a span of exactly one block, but which one
            # requires the others.
            assert sum(item["target"].strip() in b
                       for b in item["blocks"]) == 1, item["id"]
        assert item["necessary"], item["id"]
        if item["kind"] in ("sum", "aggregate", "sum3"):
            nums = [int(b.split("=")[-1]) for b in item["blocks"]]
            assert str(sum(nums)) == item["target"].strip()
        elif item["kind"] == "nested":
            nums = [int(b.split("=")[-1]) for b in item["blocks"]]
            assert str((nums[0] + nums[1]) * nums[2]) == item["target"].strip()
        elif item["kind"] == "argmax":
            ports = [int(b.split("=")[-1]) for b in item["blocks"]]
            assert item["target"].strip() in item["blocks"][ports.index(max(ports))]
        elif item["kind"] == "update":
            assert item["target"].strip() in item["blocks"][1]
            assert item["target"].strip() not in item["blocks"][0]


def test_matched_controls_are_present_and_non_derivable():
    data = build(n_per_kind=10, seed=7)
    assert len(data["control_items"]) == 2 * len(data["items"])
    assert all(c["derivable"] == 0 for c in data["control_items"])
    classes = {c["class"] for c in data["control_items"]}
    # A permutation is only a valid negative for order-sensitive kinds, so
    # order-insensitive kinds get a cross-instance mix instead.
    assert "control_ablated" in classes
    assert classes <= {"control_shuffled", "control_ablated", "control_mixed"}
    assert "control_mixed" in classes
    # Every control is a twin of a positive, with the same target.
    pos = {i["id"]: i for i in data["items"]}
    for c in data["control_items"]:
        parent = pos[c["of"]]
        assert c["target"] == parent["target"]
        if c["class"] == "control_mixed":
            # Different blocks entirely: the question's evidence is absent.
            assert sorted(c["blocks"]) != sorted(parent["blocks"])
            continue
        if c["class"] == "control_shuffled":
            # A permutation: same multiset, different order. Asserting a
            # different multiset here would be wrong by construction.
            assert sorted(c["blocks"]) == sorted(parent["blocks"])
            assert c["blocks"] != parent["blocks"]
            assert len(c["blocks"]) > 1
        else:
            # Necessity ablation: contents actually change.
            assert sorted(c["blocks"]) != sorted(parent["blocks"])


def test_deterministic_by_seed():
    a = build(n_per_kind=5, seed=11)
    b = build(n_per_kind=5, seed=11)
    c = build(n_per_kind=5, seed=12)
    assert a["positives_sha256"] == b["positives_sha256"]
    assert a["positives_sha256"] != c["positives_sha256"]


def test_written_artifact_matches_builder(tmp_path):
    data = build(n_per_kind=3, seed=5)
    p = tmp_path / "dev.json"
    p.write_text(json.dumps(data))
    again = json.loads(p.read_text())
    assert again["positives"] == data["positives"]
    assert again["positives_sha256"] == data["positives_sha256"]

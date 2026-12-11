"""Planted R0/R1 fixture test against the real xsa binary."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrated.r0_check import check
from integrated.r0_fixture import build

CONST = json.loads(Path("integrated/constants.json").read_text())


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_r0_fixture_build_and_validate(tmp_path):
    out = tmp_path / "r0"
    meta = build(out, xsa=CONST["xsa"], seed=7, n_filler=4)
    assert meta["cases"] == 10
    receipt = check(out, CONST["xsa"])
    assert receipt["passed"] == receipt["total"] == 10
    assert (out / "corpus.bin").stat().st_size == meta["corpus_bytes"]
    assert (out / "r0.sxi2").exists()

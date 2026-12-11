"""Real-distractor corpus builder test (no model calls)."""
from __future__ import annotations

import json
import random
import string
from pathlib import Path

import pytest

from integrated.microtasks import build as build_r2
from integrated.r2_distractors import build as add_distractors

CONST = json.loads(Path("integrated/constants.json").read_text())


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_distractors_preserve_task_docids(tmp_path):
    r2 = tmp_path / "r2"
    build_r2(r2, xsa=CONST["xsa"], seed=11, n_per_type=1)
    rng = random.Random(0)
    alphabet = string.ascii_lowercase + " \n"
    source = tmp_path / "source.txt"
    source.write_text("".join(rng.choice(alphabet) for _ in range(200_000)))
    old_manifest = json.loads((r2 / "docs_manifest.json").read_text())
    out = tmp_path / "r2plus"
    meta = add_distractors(r2, source, out, xsa=CONST["xsa"],
                           n_chunks=4, chunk_bytes=4096, seed=3)
    assert meta["task_docids_unchanged"] is True
    new_manifest = json.loads((out / "docs_manifest.json").read_text())
    assert len(new_manifest) == len(old_manifest) + 4
    for old, new in zip(old_manifest, new_manifest):
        assert (old["docid"], old["start"], old["end"]) == (
            new["docid"], new["start"], new["end"])
        assert old["filename"] == new["filename"]
    assert new_manifest[-1]["filename"].startswith("zzz_dist_")
    assert (out / "r2.sxi2").exists()
    assert (out / "corpus.bin").stat().st_size == meta["corpus_bytes"]

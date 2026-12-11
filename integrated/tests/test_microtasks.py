"""R2 micro-task contract tests: answer leak guard, oracle, necessity, verifier."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrated.microtasks import (TASK_TYPES, _oracle_outputs, build,
                                   check_no_answer_leak, load_tasks,
                                   materialize_workspace, verify_task)

CONST = json.loads(Path("integrated/constants.json").read_text())


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_microtask_contract_and_verifier(tmp_path):
    out = tmp_path / "r2"
    meta = build(out, xsa=CONST["xsa"], seed=11, n_per_type=2)
    assert meta["tasks"] == 2 * len(TASK_TYPES)
    assert set(meta["types"]) == set(TASK_TYPES)
    tasks = load_tasks(out / "tasks.jsonl")
    corpus_files = sorted((out / "corpus").iterdir())
    corpus_texts = {i: p.read_text() for i, p in enumerate(corpus_files)}
    assert len(corpus_texts) == meta["corpus_docs"]

    for task in tasks:
        assert task["oracle_docids"], task["id"]
        leak = check_no_answer_leak(task, corpus_texts)
        assert leak["ok"], (task["id"], leak)
        ws = tmp_path / "ws" / task["id"]
        materialize_workspace(task, ws)
        empty = verify_task(task, ws)
        assert not empty["passed"]
        _oracle_outputs(task, ws)
        done = verify_task(task, ws)
        assert done["passed"], (task["id"], done)


def test_microtask_prompts_do_not_name_answer_tokens(tmp_path):
    out = tmp_path / "r2"
    build(out, xsa=CONST["xsa"], seed=12, n_per_type=1)
    for task in load_tasks(out / "tasks.jsonl"):
        for tok in task["answer_tokens"]:
            assert tok not in task["prompt"]

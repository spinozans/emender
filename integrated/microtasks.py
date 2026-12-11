"""R2 executable micro-tasks with memory-necessity controls.

Answer values are random and live only in reference documents (the corpus
side, not the workspace). The prompt and workspace never contain them. The
oracle arm shows/serves those documents; the necessity arm removes or
replaces them. Every task is verified by inspecting the final file state, not
by a judge.

No model rollouts are run here. This module builds the task/corpus/verifier
contract; difficulty calibration is a separate, host-specific step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import string
import subprocess
from pathlib import Path

from .xsa_client import _argv

TASK_TYPES = ("kv_config", "multihop_endpoint", "log_repair", "refchain")


def token(rng: random.Random, n: int = 16) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "".join(rng.choice(alphabet) for _ in range(n))


def word(rng: random.Random, n: int = 8) -> str:
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def build_index(xsa: str, docs_dir: Path, index: Path) -> None:
    r = subprocess.run(
        _argv([xsa, "build", "--input", str(docs_dir), "-o", str(index),
               "--no-resume"]),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"xsa build failed: {r.stderr[-400:]!r}")


def _base_task(task_id: str, kind: str, prompt: str, workspace: dict,
               answer_tokens: list[str], difficulty: dict) -> dict:
    return {
        "id": task_id,
        "kind": kind,
        "prompt": prompt,
        "workspace": workspace,
        "answer_tokens": answer_tokens,
        "difficulty": difficulty,
        "oracle_docids": [],
        "verify": {"checks": []},
        "memory_requirement": (
            "answer tokens are random and appear only in the oracle reference "
            "documents; the prompt and workspace contain none of them"),
    }


def make_kv_config(rng: random.Random, i: int) -> tuple[dict, list[tuple[str, str]]]:
    service = f"svc-{word(rng, 6)}"
    keys = ["host", "port", "token"]
    vals = {k: token(rng) for k in keys}
    lines = [f"SERVICE HANDBOOK: {service}", ""]
    for k in keys:
        lines.append(f"  {k} = {vals[k]}")
    lines.append("")
    doc = "\n".join(lines) + "\n"
    prompt = (
        f"Create /workspace/out/config.json for service {service}.\n"
        f"Use the service handbook in memory to fill host, port, and token.\n"
        "The file must be a FLAT JSON object with exactly this shape:\n"
        '{"service": "<service name>", "host": "<host>", "port": "<port>", '
        '"token": "<token>"}\n'
        f'Use "{service}" as the service value and the three values from the '
        "handbook. Do not nest the keys. Do not guess values; consult memory."
    )
    task = _base_task(f"kv-{i:03d}", "kv_config", prompt,
                      {"README.txt": f"Task {i}: configure {service}.\n"},
                      list(vals.values()), {"hops": 1, "fields": 3})
    task["verify"]["checks"] = [
        {"id": "file", "kind": "exists", "path": "out/config.json"},
        {"id": "service", "kind": "json", "path": "out/config.json",
         "key": "service", "expected": service},
    ] + [
        {"id": f"field:{k}", "kind": "json", "path": "out/config.json",
         "key": k, "expected": vals[k]} for k in keys
    ]
    return task, [("handbook.txt", doc)]


def make_multihop(rng: random.Random, i: int) -> tuple[dict, list[tuple[str, str]]]:
    alias = f"alias-{word(rng, 6)}"
    service = f"svc-{word(rng, 6)}"
    port = str(rng.randrange(20000, 60000))
    tok = token(rng)
    doc_a = f"ALIAS REGISTRY\n{alias} -> {service}\n"
    doc_b = f"SERVICE ENDPOINTS\n{service}\n  port = {port}\n  token = {tok}\n"
    prompt = (
        f"Resolve alias {alias} using the alias registry and service endpoints "
        "in memory.\n"
        "1. Write the resolved service name to /workspace/out/service.txt.\n"
        "2. Write /workspace/out/endpoint.json as a FLAT JSON object with "
        "exactly this shape:\n"
        '{"service": "<service name>", "port": "<port>", "token": "<token>"}\n'
        "All three keys must be top-level strings; do not nest them.\n"
        "Do not guess values; consult memory and follow both hops. Before DONE, "
        "cat both output files to verify their contents. After reading the "
        "alias registry, you must run a second memory_search for the resolved "
        "service name before writing endpoint.json."
    )
    task = _base_task(f"hop-{i:03d}", "multihop_endpoint", prompt,
                      {"README.txt": f"Resolve {alias} for task {i}.\n"},
                      [service, port, tok], {"hops": 2, "fields": 3})
    task["verify"]["checks"] = [
        {"id": "service", "kind": "text", "path": "out/service.txt",
         "expected": service},
        {"id": "endpoint_file", "kind": "exists", "path": "out/endpoint.json"},
        {"id": "service_json", "kind": "json", "path": "out/endpoint.json",
         "key": "service", "expected": service},
        {"id": "port", "kind": "json", "path": "out/endpoint.json",
         "key": "port", "expected": port},
        {"id": "token", "kind": "json", "path": "out/endpoint.json",
         "key": "token", "expected": tok},
    ]
    return task, [("aliases.txt", doc_a), ("endpoints.txt", doc_b)]


def make_log_repair(rng: random.Random, i: int) -> tuple[dict, list[tuple[str, str]]]:
    code = f"E-{rng.randrange(1000, 10000)}"
    nonce = token(rng)
    command = f"mkdir -p /workspace/out && printf '%s' '{nonce}' > /workspace/out/status.txt"
    doc = f"RUNBOOK\n{code}: {command}\n"
    prompt = (
        f"The application failed with error {code}. Use the runbook in memory "
        "to find the exact remediation command, then run it so that "
        "/workspace/out/status.txt exists with the required content. "
        "Do not guess the command or the value; consult memory."
    )
    task = _base_task(f"log-{i:03d}", "log_repair", prompt,
                      {"logs/app.log": f"fatal: {code} at startup\n"},
                      [nonce, command], {"hops": 1, "fields": 1})
    task["verify"]["checks"] = [
        {"id": "status", "kind": "text", "path": "out/status.txt",
         "expected": nonce},
    ]
    return task, [("runbook.txt", doc)]


def make_refchain(rng: random.Random, i: int) -> tuple[dict, list[tuple[str, str]]]:
    """Three-hop reference chain: each document names the next one.

    Continuation recurrence is measurably rare in real text, so multi-hop is
    built on reference structure instead: a document names an identifier that
    appears in another document. The agent must follow the names, and the
    answer token exists only in the terminal document.
    """
    start = f"ref-{token(rng, 12)}"
    mid = f"ref-{token(rng, 12)}"
    leaf = f"ref-{token(rng, 12)}"
    value = token(rng, 16)
    doc_a = f"REFERENCE INDEX\n{start} -> {mid}\n"
    doc_b = f"REFERENCE INDEX\n{mid} -> {leaf}\n"
    doc_c = f"REFERENCE INDEX\n{leaf}\n  value = {value}\n"
    prompt = (
        f"Follow the reference chain that starts at {start}.\n"
        "Each document names the next identifier to look up; the last one holds "
        "the value.\n"
        "Write the final value to /workspace/out/value.txt exactly, with no "
        "other text.\n"
        "Do not guess: query memory for each identifier in turn, then verify the "
        "file before DONE."
    )
    task = _base_task(f"ref-{i:03d}", "refchain", prompt,
                      {"README.txt": f"Follow the chain from {start}.\n"},
                      [value], {"hops": 3, "fields": 1})
    task["chain"] = [start, mid, leaf]
    task["verify"]["checks"] = [
        {"id": "value", "kind": "text", "path": "out/value.txt",
         "expected": value},
    ]
    return task, [("a-index.txt", doc_a), ("b-index.txt", doc_b),
                  ("c-value.txt", doc_c)]


def write_workspace(task: dict, root: Path) -> None:
    for rel, content in task["workspace"].items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


materialize_workspace = write_workspace


def _oracle_outputs(task: dict, root: Path) -> None:
    """Write the expected final state (simulates a successful run)."""
    for check in task["verify"]["checks"]:
        path = root / check["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if check["kind"] == "exists":
            path.write_text("")
        elif check["kind"] == "text":
            path.write_text(check["expected"])
        elif check["kind"] == "json":
            data = {}
            if path.exists():
                try:
                    data = json.loads(path.read_text())
                except Exception:
                    data = {}
            data[check["key"]] = check["expected"]
            path.write_text(json.dumps(data))


def verify_task(task: dict, workspace_root: Path) -> dict:
    results = {}
    required = []
    for check in task["verify"]["checks"]:
        path = workspace_root / check["path"]
        if check["kind"] == "exists":
            ok = path.exists()
        elif check["kind"] == "text":
            ok = (path.exists()
                  and path.read_text().strip() == str(check["expected"]).strip())
        elif check["kind"] == "json":
            try:
                ok = (str(json.loads(path.read_text())[check["key"]]).strip()
                      == str(check["expected"]).strip())
            except Exception:
                ok = False
        else:
            raise ValueError(check["kind"])
        results[check["id"]] = bool(ok)
        if check.get("required", True):
            required.append(check["id"])
    return {"passed": all(results[c] for c in required), "checks": results,
                "required": required}


def check_no_answer_leak(task: dict, corpus_texts: dict[int, str],
                         workspace_root: Path | None = None) -> dict:
    """Assert answer tokens are in oracle docs and absent elsewhere."""
    prompt = task["prompt"]
    workspace_text = "\n".join(task["workspace"].values())
    oracle_text = "\n".join(corpus_texts[d] for d in task["oracle_docids"])
    non_oracle_text = "\n".join(
        text for docid, text in corpus_texts.items()
        if docid not in task["oracle_docids"])
    leaks = []
    for tok in task["answer_tokens"]:
        if tok not in oracle_text:
            leaks.append({"token": tok, "where": "missing_from_oracle"})
        if tok in prompt or tok in workspace_text or tok in non_oracle_text:
            leaks.append({"token": tok, "where": "outside_oracle"})
    return {"ok": not leaks, "leaks": leaks}


def build(out_dir: Path, *, xsa: str, seed: int = 20261211,
          n_per_type: int = 8) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = out_dir / "corpus"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir()
    makers = {"kv_config": make_kv_config,
              "multihop_endpoint": make_multihop,
              "log_repair": make_log_repair,
              "refchain": make_refchain}
    tasks = []
    doc_entries = []
    for kind in TASK_TYPES:
        for i in range(n_per_type):
            task, docs = makers[kind](rng, i)
            task["split"] = "dev"
            tasks.append(task)
            for filename, text in docs:
                doc_entries.append((task, filename, text))
    # docids are ascending filename order, exactly as xsa --input DIR assigns.
    doc_entries.sort(key=lambda x: f"{x[0]['id']}_{x[1]}")
    docid_by_task_file = {}
    corpus_texts = {}
    for docid, (task, filename, text) in enumerate(doc_entries):
        doc_entries[docid] = (task, filename, text)
        docid_by_task_file[(task["id"], filename)] = docid
        (corpus_dir / f"{task['id']}_{filename}").write_text(text)
        corpus_texts[docid] = text
    for task in tasks:
        task["oracle_docids"] = []
    for docid, (task, _filename, _text) in enumerate(doc_entries):
        task["oracle_docids"].append(docid)
    for task in tasks:
        task["oracle_docids"].sort()
        task["distractor_docids"] = [
            d for d in range(len(doc_entries)) if d not in task["oracle_docids"]]
        task["necessity"] = {
            "oracle": "oracle_docids are shown/served",
            "ablation": "oracle_docids are removed or replaced by other-task docs",
            "answer_tokens": list(task["answer_tokens"]),
        }
        leak = check_no_answer_leak(task, corpus_texts)
        assert leak["ok"], (task["id"], leak)
    cases_path = out_dir / "tasks.jsonl"
    with cases_path.open("w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")
    corpus_bytes = b"".join(
        corpus_texts[d].encode() for d in range(len(doc_entries)))
    corpus_path = out_dir / "corpus.bin"
    corpus_path.write_bytes(corpus_bytes)
    manifest = []
    offset = 0
    for docid, (task, filename, text) in enumerate(doc_entries):
        raw = text.encode()
        manifest.append({
            "docid": docid, "task_id": task["id"],
            "filename": f"{task['id']}_{filename}",
            "start": offset, "end": offset + len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        offset += len(raw)
    assert offset == len(corpus_bytes)
    (out_dir / "docs_manifest.json").write_text(json.dumps(manifest, indent=2))
    index_path = out_dir / "r2.sxi2"
    build_index(xsa, corpus_dir, index_path)
    meta = {
        "seed": seed,
        "tasks": len(tasks),
        "types": list(TASK_TYPES),
        "per_type": n_per_type,
        "corpus_docs": len(doc_entries),
        "corpus_dir": str(corpus_dir),
        "corpus": str(corpus_path),
        "docs_manifest": str(out_dir / "docs_manifest.json"),
        "index": str(index_path),
        "tasks_path": str(cases_path),
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "note": "answer tokens are asserted present in oracle docs and absent "
                "from prompt/workspace/non-oracle docs",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[r2] tasks={len(tasks)} docs={len(doc_entries)} -> {out_dir}",
          flush=True)
    return meta


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/r2")
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--n-per-type", type=int, default=8)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    if args.clean and Path(args.out).exists():
        shutil.rmtree(args.out)
    build(Path(args.out), xsa=args.xsa, seed=args.seed,
          n_per_type=args.n_per_type)

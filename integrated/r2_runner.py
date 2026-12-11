"""R2 action rollouts: shell agent + memory arms in a confined container.

Arms:
  no_memory  memory_search returns "[memory disabled]";
  oracle     memory_search returns the task's oracle documents;
  retrieved  memory_search runs XSA over the R2 corpus and returns blocks.

Every task gets a fresh workspace mounted at /workspace. Containers have no
network, a read-only root filesystem, and only the workspace writable. Raw
commands, observations, memory calls, token counts, and verification are
saved per task. No judge is used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from .microtasks import load_tasks, materialize_workspace, verify_task

REPO = Path(__file__).resolve().parents[1]
IMAGE = "python:3.12-slim"
CONST = json.loads((REPO / "integrated" / "constants.json").read_text())

SYSTEM = """You are a careful shell agent working in /workspace.
Use exactly one ```bash code block per turn. Standard shell tools and python3
are available. A command `memory_search QUERY TERMS` searches reference
memory and prints excerpts; use it whenever the task refers to information
that is not in the workspace. You may issue multiple queries across turns.
After each command you receive its stdout/stderr and exit code.
Do not guess random values; if memory does not contain them, say so and stop.
After a memory result gives you a new identifier (service, alias, error code,
etc.), issue another memory_search for that exact identifier if more fields
are needed. Never invent values or repeat memory output as if it were a new
result. In shell commands use absolute paths under /workspace (never
./workspace). Before DONE, verify the required files with ls and cat.
Do not write a value unless it appears verbatim in a memory_search result or
a workspace file; if a needed value is missing, query again.
When the required files are written and checked, reply exactly: DONE."""


def parse_action(text: str):
    blocks = re.findall(r"```(?:bash|sh|shell)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[0].strip()
    m = re.search(
        r"(?m)^\s*((?:memory_search|mkdir|ls|cat|echo|printf|python3?|grep|"
        r"find|cd|cp|mv|touch|sed|awk|jq|head|tail|wc|bash|sh)\b)",
        text)
    if m:
        script = text[m.start():]
        if "DONE" in script:
            script = script[:script.index("DONE")]
        script = script.strip()
        return script or ""
    if "DONE" in text:
        return ""
    return None


def chat(base_url: str, model: str, messages: list[dict], *, thinking: bool,
         max_tokens: int, timeout: float = 180.0, retries: int = 2) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat failed: {last!r}")


def write_memory_tool(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "memory_search"
    script.write_text("""#!/bin/sh
case "${MEMORY_MODE:-disabled}" in
  disabled) echo "[memory disabled]"; exit 0 ;;
  oracle) cat /opt/oracle/oracle.txt 2>/dev/null || echo "[oracle unavailable]"; exit 0 ;;
esac
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/emender /usr/local/bin/python -m integrated.memory_tool \
  --xsa /opt/xsa --index /opt/r2/r2.sxi2 --source /opt/r2/corpus.bin \
  --doc-manifest /opt/r2/docs_manifest.json --hops "${MEMORY_HOPS:-1}" \
  ${MEMORY_LADDER:-} --query "$@"
""")
    script.chmod(0o755)
    return script


def docker_command(workspace: Path, bin_dir: Path, r2_dir: Path,
                   oracle_dir: Path | None, mode: str, command: str,
                   hops: int = 1, ladder: bool = True) -> list[str]:
    tool_mode = {"no_memory": "disabled", "oracle": "oracle",
                 "retrieved": "retrieved"}.get(mode, mode)
    args = [
        "docker", "run", "--rm", "--network", "none",
        "--memory", "2g", "--cpus", "1", "--pids-limit", "256",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--read-only", "--tmpfs", "/tmp:rw,size=64m",
        "-v", f"{workspace}:/workspace",
        "-v", f"{REPO}:/opt/emender:ro",
        "-v", f"{bin_dir}:/opt/mem:ro",
        "-v", f"{CONST['xsa']}:/opt/xsa:ro",
        "-e", "PATH=/opt/mem:/usr/local/bin:/usr/bin:/bin",
        "-e", "PYTHONPATH=/opt/emender",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", f"MEMORY_MODE={tool_mode}",
        "-e", f"MEMORY_HOPS={hops}",
        "-e", "MEMORY_LADDER=" + ("--no-ladder" if not ladder else ""),
    ]
    if tool_mode == "retrieved":
        for name in ("r2.sxi2", "corpus.bin", "docs_manifest.json"):
            args += ["-v", f"{r2_dir}/{name}:/opt/r2/{name}:ro"]
    if tool_mode == "oracle" and oracle_dir is not None:
        args += ["-v", f"{oracle_dir}:/opt/oracle:ro"]
    args += [IMAGE, "bash", "-c", f"cd /workspace && {command}"]
    return args


def run_task(task: dict, arm: str, *, base_url: str, model: str,
             thinking: bool, r2_dir: Path, run_root: Path,
             max_steps: int, max_tokens: int, memory_hops: int = 1,
             memory_ladder: bool = True) -> dict:
    from pathlib import Path as _P
    task_id = task["id"]
    ws = run_root / "workspaces" / arm / task_id
    if ws.exists():
        subprocess.run(["rm", "-rf", str(ws)], check=False)
    ws.mkdir(parents=True, exist_ok=True)
    materialize_workspace(task, ws)
    (ws / "out").mkdir(parents=True, exist_ok=True)
    run_dir = run_root / arm / task_id
    run_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = run_dir / "oracle"
    oracle_dir.mkdir(exist_ok=True)
    corpus_files = sorted((r2_dir / "corpus").iterdir())
    oracle_text = "\n\n".join(
        corpus_files[d].read_bytes().decode("utf-8", errors="replace")
        for d in task["oracle_docids"])
    (oracle_dir / "oracle.txt").write_text(oracle_text)
    bin_dir = run_root / "bin"
    write_memory_tool(bin_dir)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"] + "\n\nYour current directory is /workspace."},
    ]
    steps = []
    memory_calls = 0
    no_action_streak = 0
    stop = "max_steps"
    t0 = time.time()
    for step in range(max_steps):
        response = chat(base_url, model, messages, thinking=thinking,
                        max_tokens=max_tokens)
        content = response["choices"][0]["message"].get("content") or ""
        command = parse_action(content)
        usage = response.get("usage", {})
        rec = {"step": step, "content": content, "command": command,
               "usage": usage}
        if command is None:
            rec["observation"] = "[no action block]"
            steps.append(rec)
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": (
                "Issue exactly one bash command in a ```bash code block to "
                "perform the next step. Do not print file contents or JSON "
                "directly; write them with a command." )})
            no_action_streak += 1
            if no_action_streak >= 2:
                stop = "no_action"
                break
            continue
        no_action_streak = 0
        if command == "":
            steps.append(rec)
            stop = "done"
            break
        if "memory_search" in command:
            memory_calls += 1
        try:
            cp = subprocess.run(
                docker_command(ws, bin_dir, r2_dir, oracle_dir, arm, command,
                                       hops=memory_hops, ladder=memory_ladder),
                cwd=str(ws), capture_output=True, text=True, timeout=45)
            obs = (f"Exit code: {cp.returncode}\n"
                   f"{cp.stdout[-3000:]}{cp.stderr[-3000:]}")
        except subprocess.TimeoutExpired:
            obs = "Exit code: 124\n[command timed out]"
        rec["observation"] = obs
        steps.append(rec)
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": obs})
    verdict = verify_task(task, ws)
    out = {
        "task_id": task_id, "kind": task["kind"], "arm": arm,
        "model": model, "base_url": base_url, "thinking": thinking,
        "stop": stop, "steps": steps, "memory_calls": memory_calls,
        "memory_hops": memory_hops, "memory_ladder": memory_ladder,
        "verification": verdict, "workspace": str(ws),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (run_dir / "result.json").write_text(json.dumps(out, indent=2))
    return out


def run_suite(r2_dir: Path, out_root: Path, arm: str, *, base_url: str,
              model: str, thinking: bool, n_per_type: int | None,
              max_steps: int, max_tokens: int, task_ids: set[str] | None = None,
              run_id: str | None = None, memory_hops: int = 1,
              memory_ladder: bool = True) -> dict:
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_root = out_root / run_id
    tasks = load_tasks(r2_dir / "tasks.jsonl")
    if task_ids:
        tasks = [t for t in tasks if t["id"] in task_ids]
    if n_per_type:
        by_type = {}
        for t in tasks:
            by_type.setdefault(t["kind"], []).append(t)
        tasks = [t for kind in sorted(by_type) for t in by_type[kind][:n_per_type]]
    results = []
    for task in tasks:
        try:
            res = run_task(task, arm, base_url=base_url, model=model,
                           thinking=thinking, r2_dir=r2_dir, run_root=run_root,
                           max_steps=max_steps, max_tokens=max_tokens,
                           memory_hops=memory_hops,
                           memory_ladder=memory_ladder)
        except Exception as e:
            res = {"task_id": task["id"], "arm": arm, "error": repr(e)[:2000],
                   "verification": {"passed": False, "checks": {}}}
            (run_root / arm / task["id"]).mkdir(parents=True, exist_ok=True)
            (run_root / arm / task["id"] / "result.json").write_text(
                json.dumps(res, indent=2))
        results.append(res)
        passed = sum(1 for r in results if r.get("verification", {}).get("passed"))
        print(f"[r2] {arm} {task['id']} pass={res.get('verification', {}).get('passed')} "
              f"running={passed}/{len(results)}", flush=True)
    summary = {
        "run_id": run_id, "arm": arm, "model": model, "thinking": thinking,
        "memory_hops": memory_hops,
        "tasks": len(results),
        "passed": sum(1 for r in results if r.get("verification", {}).get("passed")),
        "pass_rate": (sum(1 for r in results if r.get("verification", {}).get("passed"))
                      / len(results)) if results else 0.0,
        "mean_steps": (sum(len(r.get("steps", [])) for r in results) / len(results))
                      if results else 0.0,
        "mean_memory_calls": (sum(r.get("memory_calls", 0) for r in results) / len(results))
                             if results else 0.0,
        "run_root": str(run_root),
    }
    (run_root / f"summary-{arm}.json").write_text(json.dumps(summary, indent=2))
    print(f"[r2] done {summary}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", default="/mnt/nvme2n1/erikg/emend/integrated/r2")
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/r2_runs")
    ap.add_argument("--arm", required=True,
                    choices=("no_memory", "oracle", "retrieved"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8123")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--thinking", choices=("on", "off"), default="off")
    ap.add_argument("--n-per-type", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--memory-hops", type=int, default=1)
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--task-ids", default=None)
    args = ap.parse_args()
    run_suite(Path(args.r2), Path(args.out), args.arm,
              base_url=args.base_url, model=args.model,
              thinking=args.thinking == "on", n_per_type=args.n_per_type,
              max_steps=args.max_steps, max_tokens=args.max_tokens,
              task_ids=set(args.task_ids.split(",")) if args.task_ids else None,
              run_id=args.run_id, memory_hops=args.memory_hops,
              memory_ladder=not args.no_ladder)

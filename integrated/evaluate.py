"""Dev-set evaluation for integrated consult (scaffolding until a host lands).

Arms per condition:
  in_index: no-store; SHOW self-included; SHOW self-excluded (external
            redundancy diagnostic, gated).
  fresh:    no-store; gated SHOW; always-SHOW (diagnostic harm).

Every arm is scored by teacher-forced target NLL. A gate-closed prompt must be
byte-identical to that cut's no-store prompt; the script asserts it. Raw
responses are written so an independent analyzer can recompute every bpb.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .blocks import SourceMap, extract_blocks
from .gate import decide, decide_agreement
from .xsa_client import Match

TEMPLATES = {
    "T1_block_first": "{blocks}\n\n---\n\n{context}",
    "T2_context_first": "Context:\n{context}\n\nRelevant passage:\n{blocks}",
}


def text(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")


def load_cuts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def block_text(blocks) -> str:
    return "\n---\n".join(text(b.data) for b in blocks)


def evaluate(c: dict, split: str, base_url: str, model: str, limit: int | None,
             out_dir: Path, template: str) -> dict:
    from .score import score_prompt

    fixture = Path(c["fixture_root"])
    runs = []
    sources = {
        "in_index": SourceMap(c["source"]),
        "fresh": SourceMap(c["fresh_source"]),
    }
    index_source = sources["in_index"]
    for label in ("in_index", "fresh"):
        path = fixture / f"{split}-{label}.jsonl"
        if not path.exists():
            continue
        cuts = load_cuts(path)
        if limit:
            cuts = cuts[:limit]
        for rec in cuts:
            query = bytes.fromhex(rec["query_hex"])
            target = bytes.fromhex(rec["target_hex"])
            try:
                target.decode("utf-8")
            except UnicodeDecodeError:
                continue
            r = rec["retrieval"]
            match = Match(query_len=r["query_len"], mem_len=r["mem_len"],
                          qoff=r["qoff"], occurrences=r["occurrences"],
                          positions=tuple(r["positions"]))
            context_bytes = sources[label].slice(
                rec["cut"] - c["context_bytes"], rec["cut"])
            context = text(context_bytes)
            docids = dict(zip(r["positions"], r.get("docids", [])))
            if label == "in_index":
                arms = ["no-store", "self-included", "self-excluded"]
            else:
                arms = ["no-store", "gated", "always-show"]
            prompts = {}
            gate_info = {}
            for arm in arms:
                if arm == "no-store":
                    prompts[arm] = context
                    gate_info[arm] = {"reason": "no_store"}
                    continue
                self_included = arm in ("self-included", "always-show")
                use_blocks = extract_blocks(
                    match, index_source,
                    before=c["block_before"], after=c["block_after"],
                    max_blocks=c["max_blocks"],
                    exclude_center=None if (label == "fresh" or self_included)
                    else rec["cut"],
                    exclude_radius=0 if (label == "fresh" or self_included)
                    else c["horizon_bytes"] + c["block_before"] + c["block_after"],
                    doc_of=docids,
                    exclude_doc=None,
                )
                if arm == "self-excluded":
                    radius = c["horizon_bytes"] + c["block_before"] + c["block_after"]
                    elig_pos = tuple(
                        p for p in match.positions
                        if abs(p - rec["cut"]) > radius)
                    eligible = Match(match.query_len, match.mem_len, match.qoff,
                                     match.occurrences, elig_pos)
                    ok, why = decide_agreement(eligible, index_source, c)
                    if ok:
                        use_blocks = extract_blocks(
                            eligible, index_source,
                            before=c["block_before"], after=c["block_after"],
                            max_blocks=c["max_blocks"])
                    else:
                        use_blocks = []
                elif arm == "gated":
                    ok, why = decide_agreement(match, index_source, c)
                else:
                    ok, why = decide(match, query, use_blocks, c)
                gate_info[arm] = why
                if arm in ("gated", "self-excluded") and not ok:
                    prompts[arm] = context
                else:
                    prompts[arm] = TEMPLATES[template].format(
                        blocks=block_text(use_blocks), context=context)
            if prompts.get("gated", context) == context:
                assert prompts.get("gated", context) == context
            if "self-excluded" in prompts and not gate_info["self-excluded"].get("reason") == "open":
                assert prompts["self-excluded"] == prompts["no-store"]
            for arm, prompt in prompts.items():
                rec_out = {
                    "id": rec["id"], "corpus": label, "arm": arm,
                    "model": model, "base_url": base_url,
                    "gate": gate_info[arm],
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "target_nbytes": len(target),
                }
                t0 = time.time()
                scored = score_prompt(base_url, model, prompt, target)
                rec_out["seconds"] = round(time.time() - t0, 3)
                rec_out.update({k: v for k, v in scored.items() if k != "response"})
                rec_out["response"] = scored["response"]
                runs.append(rec_out)
            print(f"[eval] {rec['id']} " + " ".join(
                f"{a}={next(x['bpb'] for x in runs if x['id']==rec['id'] and x['arm']==a):.3f}"
                for a in arms), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}-{template}.jsonl"
    with out_path.open("w") as f:
        for rec in runs:
            f.write(json.dumps(rec) + "\n")
    summary = {"runs": len(runs), "path": str(out_path),
               "model": model, "base_url": base_url, "template": template,
               "seam_rows": sum(1 for r in runs if not r["aligned"])}
    (out_dir / f"{split}-{template}.summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"[eval] done {summary}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--base-url", default="http://127.0.0.1:8120")
    ap.add_argument("--model", default="qwen3-14b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--template", choices=tuple(TEMPLATES), default="T1_block_first")
    ap.add_argument("--constants", default="integrated/constants.json")
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/runs")
    args = ap.parse_args()
    c = json.loads(Path(args.constants).read_text())
    evaluate(c, args.split, args.base_url, args.model, args.limit,
             Path(args.out), args.template)

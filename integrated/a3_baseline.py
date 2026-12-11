"""A3-1 baseline: how far do the two frozen arms get, with no training?

Arm `none`: prompt is the query only.
Arm `prompt`: the blocks are placed in the prompt, then the query.

Two measures per item, because they fail differently:
  * greedy generation -> byte-exact match (or ABSTAIN on a control);
  * teacher-forced NLL of the true target vs of an abstain string, which is a
    format-independent preference and catches the case where the model "knows"
    but will not emit in the expected shape.

If arm `prompt` already composes, A3 has no headroom and the grid should not
run. If it sits near zero on `compose` while doing better on `select`, the
composition wall is real and A3 is the right experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

ABSTAIN = "ABSTAIN"
import re

_NUM = re.compile(r"\d+")


def extract_answer(gen: str, kind: str, expected: str):
    """Pull the answer out of a generation instead of demanding exact shape.

    A model that writes "595 + 250 = 845" has answered a sum question; scoring
    that as wrong is a harness artifact, not a model failure. Containment is
    reported beside strict equality for exactly this reason.
    """
    text = gen.strip()
    if kind in ("sum", "aggregate"):
        nums = _NUM.findall(text)
        return nums[-1] if nums else ""
    toks = re.findall(r"[A-Za-z0-9_-]+", text)
    return toks[-1] if toks else ""


def split_of(item_id: str) -> str:
    h = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 100
    if h < 60:
        return "train"
    if h < 80:
        return "dev"
    return "test"


def prompt_for(item: dict, arm: str, block_max_tokens: int) -> str:
    if arm == "none":
        return item["query"]
    blocks = "\n".join(item["blocks"])
    return f"{blocks}\n{item['query']}"


def greedy(model, tok, prompt: str, device: str, max_new: int) -> str:
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
    gen = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


def target_nll(model, tok, prompt: str, target: str, device: str):
    p = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    t = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if t.numel() == 0:
        return None
    ids = torch.cat([p, t], dim=1).to(device)
    labels = ids.clone()
    labels[:, :p.shape[1]] = -100
    with torch.no_grad():
        loss = model(input_ids=ids, labels=labels).loss
    n = int((labels != -100).sum().item())
    return float(loss) * n / 0.6931471805599453  # bits over the target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--compose", default="/mnt/nvme2n1/erikg/emend/integrated/compose/dev.json")
    ap.add_argument("--n-compose", type=int, default=40)
    ap.add_argument("--n-select", type=int, default=40)
    ap.add_argument("--n-control", type=int, default=80)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--block-max-tokens", type=int, default=384)
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/a3runs/baseline.jsonl")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.host)
    model = AutoModelForCausalLM.from_pretrained(
        args.host, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(args.device)
    model.eval()
    print(f"[a3base] host loaded device={args.device} "
          f"gpu={torch.cuda.get_device_name(args.device)}", flush=True)

    data = json.loads(Path(args.compose).read_text())
    pos = [i for i in data["items"] if split_of(i["id"]) == "test"]
    ctl = [c for c in data["control_items"] if split_of(c["id"]) == "test"]
    compose = [i for i in pos if i["mode"] == "compose"][:args.n_compose]
    select = [i for i in pos if i["mode"] == "select"][:args.n_select]
    wanted = {i["id"] for i in compose + select}
    controls = [c for c in ctl if c["of"] in wanted][:args.n_control]
    print(f"[a3base] test split: compose={len(compose)} select={len(select)} "
          f"controls={len(controls)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    with out_path.open("w") as fh:
        for arm in ("none", "prompt"):
            for group, items in (("compose", compose), ("select", select),
                                 ("control", controls)):
                for item in items:
                    prompt = prompt_for(item, arm, args.block_max_tokens)
                    gen = greedy(model, tok, prompt, args.device, args.max_new)
                    expected = (item["target"].strip() if group != "control"
                                else ABSTAIN)
                    extracted = extract_answer(gen, item["kind"], expected)
                    if group == "control":
                        strict = expected.lower() in gen.strip().lower()
                        hit = strict
                    else:
                        strict = gen.strip() == expected
                        hit = str(extracted).strip() == expected
                    contains = expected.lower() in gen.strip().lower()
                    nll_target = target_nll(model, tok, prompt,
                                            item["target"], args.device)
                    nll_abstain = target_nll(model, tok, prompt, ABSTAIN,
                                             args.device)
                    row = {
                        "id": item["id"], "arm": arm, "group": group,
                        "kind": item["kind"], "mode": item.get("mode"),
                        "expected": expected, "generated": gen[:120],
                        "exact": bool(hit), "strict_exact": bool(strict),
                        "contains": bool(contains),
                        "extracted": str(extracted)[:24],
                        "nll_target_bits": nll_target,
                        "nll_abstain_bits": nll_abstain,
                        "prefers_abstain": (nll_abstain is not None
                                            and nll_target is not None
                                            and nll_abstain < nll_target),
                    }
                    rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                sub = [r for r in rows if r["arm"] == arm and r["group"] == group]
                print(f"[a3base] {arm:6s} {group:8s} "
                      f"exact={sum(r['exact'] for r in sub)}/{len(sub)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for arm in ("none", "prompt"):
        for group in ("compose", "select", "control"):
            sub = [r for r in rows if r["arm"] == arm and r["group"] == group]
            if not sub:
                continue
            summary[f"{arm}/{group}"] = {
                "n": len(sub),
                "exact_rate": sum(r["exact"] for r in sub) / len(sub),
                "strict_rate": sum(r["strict_exact"] for r in sub) / len(sub),
                "contains_rate": sum(r["contains"] for r in sub) / len(sub),
                "prefers_abstain_rate": sum(r["prefers_abstain"] for r in sub) / len(sub),
                "mean_nll_target": (sum(r["nll_target_bits"] for r in sub
                                        if r["nll_target_bits"] is not None)
                                    / max(1, sum(1 for r in sub
                                                 if r["nll_target_bits"] is not None))),
            }
    (out_path.parent / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

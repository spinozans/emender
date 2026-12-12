"""A3-1 training + evaluation driver.

Objective, per the A2 amendment: answers on positives, **ABSTAIN** on controls
whose evidence was ablated or mixed. The frozen in-context arm never abstains
(0/24 measured), which is the behaviour this is meant to fix.

Cost shape: memory is encoded once per item under `no_grad`; training runs one
grad-enabled prompt forward per item and backprops into the adapter only (host
parameters frozen). That keeps the loop cheap enough to sweep configurations.

`--smoke` builds a tiny random Qwen3 on CPU and runs the whole loop, so a
mechanical failure surfaces without burning GPU time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch

from .a3_run import (A3Config, InjectedHost, encode_memory, load_host)

ABSTAIN = "ABSTAIN"
SPAN_INSTRUCTION = (
    "Task: the reference passages contain a <MATCH_END> marker after a matched "
    "span. If the passages agree on the short continuation (at most 8 bytes) "
    "after the marker, output that continuation. If there is no marker or the "
    "passages disagree, output ABSTAIN. Output only the continuation or ABSTAIN."
)


def build_prompt(item: dict, arm: str, cfg: A3Config) -> str:
    instruction = getattr(cfg, "task_instruction", "") or ""
    if arm in ("a3", "none"):
        if instruction:
            return instruction + "\n\nCONTEXT:\n" + item["query"]
        return item["query"]
    blocks = "\n".join(item["blocks"])
    if instruction:
        return (instruction + "\n\nREFERENCE PASSAGES:\n" + blocks
                + "\n\nCONTEXT:\n" + item["query"])
    return blocks + "\n" + item["query"]
_NUM = re.compile(r"\d+")
_WORD = re.compile(r"[A-Za-z0-9_-]+")


def split_of(item_id: str) -> str:
    h = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 60 else ("dev" if h < 80 else "test")


def answer_of(gen: str, kind: str) -> str:
    """Extract the answer, not the exact shape.

    The answer is the FIRST token of the continuation: the model emits
    "72\nbatch ..." and everything after is drift. Taking the text after the
    last '=' undercounted the comparator by 11x on hard composition, so this
    is deliberately first-match.
    """
    text = gen.strip()
    if kind == "span":
        return text
    if kind in ("sum", "aggregate", "sum3", "nested"):
        m = _NUM.search(text)
        return m.group(0) if m else ""
    toks = _WORD.findall(text)
    return toks[0] if toks else ""


def encode_prompt(tok, prompt: str, cfg: A3Config | None):
    if cfg is not None and getattr(cfg, "chat_template", False):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(text, return_tensors="pt", add_special_tokens=False)
    return tok(prompt, return_tensors="pt", add_special_tokens=False)


def encode_pair(tok, prompt: str, target: str, device: str,
                content_only: bool = False, cfg: A3Config | None = None):
    p = encode_prompt(tok, prompt, cfg)["input_ids"]
    t = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = torch.cat([p, t], dim=1).to(device)
    labels = ids.clone()
    labels[:, :p.shape[1]] = -100
    if content_only:
        # Train on answer content, not on the whitespace/format tokens that
        # dominate a short " 845" target. Drift tokens were diluting the only
        # signal that mattered.
        plen = p.shape[1]
        for j in range(t.shape[1]):
            if not tok.decode([int(t[0, j].item())]).strip():
                labels[0, plen + j] = -100
    return ids, labels


def build_items(data: dict) -> tuple[list[dict], list[dict], list[dict]]:
    train, dev, test = [], [], []
    for item in data["items"]:
        rec = {"id": item["id"], "kind": item["kind"], "mode": item["mode"],
               "blocks": item["blocks"], "query": item["query"],
               "target": f" {item['target'].strip()}", "is_control": False,
               "group": item["mode"]}
        # Generated real-corpus items carry a DOCUMENT split; remapping by
        # item hash would put the same document (and its block neighbours) in
        # both train and test. Compose/select fixtures have no split and keep
        # the hash split.
        dest = item.get("split") or split_of(item["id"])
        {"train": train, "dev": dev, "test": test}[dest].append(rec)
    for ctl in data["control_items"]:
        rec = {"id": ctl["id"], "kind": ctl["kind"], "mode": ctl.get("mode"),
               "blocks": ctl["blocks"], "query": ctl["query"],
               "target": f" {ABSTAIN}", "is_control": True, "group": "control"}
        cdest = ctl.get("split") or split_of(ctl["id"])
        {"train": train, "dev": dev, "test": test}[cdest].append(rec)
    return train, dev, test


def evaluate_nll(host, tok, items: list[dict], cfg: A3Config, *, arm: str) -> list[dict]:
    """Teacher-forced bits on the target. Separates "no information" from
    "cannot emit": a channel can lower NLL while still generating badly."""
    out_rows = []
    for item in items:
        prompt = build_prompt(item, arm, cfg)
        if arm == "a3":
            host.set_memory(encode_memory(host.model, tok, item["blocks"], cfg))
        else:
            host.set_memory(None)
        ids, labels = encode_pair(tok, prompt, item["target"], cfg.device,
                                  content_only=False, cfg=cfg)
        with torch.no_grad():
            loss = host(input_ids=ids, labels=labels).loss
        host.set_memory(None)
        n = int((labels != -100).sum().item())
        out_rows.append({"id": item["id"], "arm": arm, "group": item["group"],
                         "kind": item["kind"], "is_control": item["is_control"],
                         "bits": float(loss) * n / 0.6931471805599453,
                         "tokens": n})
    return out_rows


def first_token_bits(host, tok, items: list[dict], cfg: A3Config, *,
                     arm: str) -> list[dict]:
    """Bits on the FIRST answer token only.

    Whole-target NLL averages the answer against the model's drift text, which
    is why the channel can measure better while generating worse. This isolates
    the composition question: does memory make the first answer token likelier?
    """
    rows = []
    for item in items:
        prompt = build_prompt(item, arm, cfg)
        if arm == "a3":
            host.set_memory(encode_memory(host.model, tok, item["blocks"], cfg))
        else:
            host.set_memory(None)
        p_ids = encode_prompt(tok, prompt, cfg)["input_ids"].to(cfg.device)
        t_ids = tok(item["target"], return_tensors="pt",
                    add_special_tokens=False)["input_ids"]
        if t_ids.numel() == 0:
            host.set_memory(None)
            continue
        # Score the first CONTENT token, not the leading space of " 845":
        # tokenising with a leading space makes token 0 whitespace, and
        # "predict a space" is trivially certain (0.009 bits measured). The
        # content index is the first token whose decoding is not whitespace.
        content = 0
        for j in range(t_ids.shape[1]):
            if tok.decode([int(t_ids[0, j].item())]).strip():
                content = j
                break
        prefix = t_ids[0, :content + 1]
        first = int(prefix[-1].item())
        ids = torch.cat([p_ids, prefix.unsqueeze(0).to(cfg.device)], dim=1)
        with torch.no_grad():
            logits = host(input_ids=ids).logits
        lp = torch.log_softmax(
            logits[0, p_ids.shape[1] + content - 1].float(), dim=-1)
        host.set_memory(None)
        rows.append({"id": item["id"], "arm": arm, "group": item["group"],
                     "kind": item["kind"], "is_control": item["is_control"],
                     "first_token_bits": float(-lp[first]) / 0.6931471805599453})
    return rows


def evaluate(host, tok, items: list[dict], cfg: A3Config, *, arm: str,
             max_new: int = 12) -> list[dict]:
    rows = []
    for item in items:
        prompt = build_prompt(item, arm, cfg)
        if arm == "a3":
            host.set_memory(encode_memory(host.model, tok, item["blocks"], cfg))
        else:
            host.set_memory(None)
        enc = encode_prompt(tok, prompt, cfg).to(cfg.device)
        host.model.config.use_cache = True
        if arm == "a3" and getattr(host, "_prefill_len", None) is not None:
            host.set_prefill_only(int(enc["input_ids"].shape[1]))
        with torch.no_grad():
            out = host.model.generate(
                **enc, max_new_tokens=max_new, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0, enc["input_ids"].shape[1]:],
                         skip_special_tokens=True)
        host.set_memory(None)
        host.set_prefill_only(None)
        abstained = ABSTAIN.lower() in gen.lower()
        if item["is_control"]:
            ok = abstained
        else:
            ok = (not abstained) and (answer_of(gen, item["kind"])
                                      == item["target"].strip())
        prefix_ok = bool(ok)
        if not item["is_control"] and item["kind"] == "span":
            prefix_ok = gen.strip().startswith(item["target"].strip())
        rows.append({"id": item["id"], "arm": arm, "group": item["group"],
                     "kind": item["kind"], "is_control": item["is_control"],
                     "expected": item["target"].strip(),
                     "generated": gen[:120], "abstained": abstained,
                     "correct": bool(ok), "correct_prefix": prefix_ok})
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    arms = sorted({r["arm"] for r in rows})
    for arm in arms:
        sub = {k: v for k, v in _summarise_arm([r for r in rows
                                                if r["arm"] == arm]).items()}
        for group, val in sub.items():
            out[f"{arm}/{group}"] = val
    return out


def _summarise_arm(rows: list[dict]) -> dict:
    out = {}
    for group in ("compose", "select", "consensus", "optional", "absent",
                  "control"):
        sub = [r for r in rows if r["group"] == group]
        if not sub:
            continue
        out[group] = {
            "n": len(sub),
            "correct_rate": sum(r["correct"] for r in sub) / len(sub),
            "prefix_correct_rate": sum(
                r.get("correct_prefix", r["correct"]) for r in sub) / len(sub),
            "abstain_rate": sum(r["abstained"] for r in sub) / len(sub),
            "hallucinated_rate": (sum(1 for r in sub
                                      if not r["abstained"] and not r["correct"])
                                  / len(sub)),
        }
    hard = [r for r in rows if r["group"] == "compose"
            and r["kind"] in ("sum3", "nested", "aggregate")]
    if hard:
        out["hard_compose"] = {
            "n": len(hard),
            "correct_rate": sum(r["correct"] for r in hard) / len(hard),
            "abstain_rate": sum(r["abstained"] for r in hard) / len(hard),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data", default="/mnt/nvme2n1/erikg/emend/integrated/compose/dev.json")
    ap.add_argument("--target-layers", default="20,24,28")
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/a3runs/a3.jsonl")
    ap.add_argument("--save-adapter", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--eval-split", choices=("dev", "test"), default="test")
    ap.add_argument("--shuffle-seed", type=int, default=-1)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--load-ckpt", default="")
    ap.add_argument("--eval-arms", default="a3,prompt")
    ap.add_argument("--compose-eval", default="")
    ap.add_argument("--task-instruction", action="store_true")
    ap.add_argument("--chat-template", action="store_true")
    ap.add_argument("--eval-mode", choices=("gen", "nll", "both"), default="gen")
    ap.add_argument("--content-only", action="store_true")
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--gate-width", type=int, default=1)
    ap.add_argument("--block-max-tokens", type=int, default=1024)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-targets", choices=("attn", "all"), default="attn")
    ap.add_argument("--train-arm", choices=("a3", "prompt", "both"),
                    default="a3")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--balance",
                    choices=("none", "class", "posonly"), default="class")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(args.data).read_text())
    train, dev, test = build_items(data)
    print(f"[a3] items train={len(train)} dev={len(dev)} test={len(test)}",
          flush=True)
    if args.max_train:
        train = train[:args.max_train]

    layers = tuple(int(x) for x in args.target_layers.split(","))
    if args.smoke:
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(args.host)
        # Size the tiny vocabulary from the actual data: a guessed vocab size
        # produced out-of-range ids the first time this ran.
        probe_ids = []
        for it in (train + test):
            for text in it["blocks"] + [it["query"], it["target"]]:
                probe_ids.extend(tok(text, add_special_tokens=False)["input_ids"])
        vocab = max(probe_ids) + 1
        print(f"[a3] smoke vocab={vocab} from data", flush=True)
        cfg_t = Qwen3Config(vocab_size=vocab, hidden_size=64,
                            intermediate_size=128, num_hidden_layers=6,
                            num_attention_heads=4, num_key_value_heads=2,
                            max_position_embeddings=256)
        model = Qwen3ForCausalLM(cfg_t).eval()
        cfg = A3Config(host_path="tiny", device="cpu", dtype="float32",
                       target_layers=(1, 3, 5), num_heads=4,
                       block_max_tokens=64, gate_width=args.gate_width)
        train, test = train[:6], test[:4]
    else:
        cfg = A3Config(host_path=args.host, device=args.device,
                       dtype="bfloat16", target_layers=layers,
                       num_heads=args.num_heads, gate_width=args.gate_width,
                       block_max_tokens=args.block_max_tokens)
        model, tok = load_host(cfg)

    if args.task_instruction:
        cfg.task_instruction = SPAN_INSTRUCTION
        print("[a3] explicit span instruction enabled", flush=True)
    if args.chat_template:
        cfg.chat_template = True
        print("[a3] chat template with thinking disabled", flush=True)
    host = InjectedHost(model, cfg)
    if args.prefill_only:
        print("[a3] prefill-only injection enabled", flush=True)
    lora_params = []
    if args.lora:
        from .lora import ALL_TARGETS, TARGETS as ATTN_TARGETS, wrap
        targets = ALL_TARGETS if args.lora_targets == "all" else ATTN_TARGETS
        mods = wrap(model, r=args.lora_r, alpha=args.lora_alpha,
                    dropout=0.0, targets=targets)
        lora_params = [q for m in mods for q in m.parameters() if q.requires_grad]
        print(f"[a3] lora modules={len(mods)} "
              f"params={sum(q.numel() for q in lora_params):,} "
              f"targets={args.lora_targets}", flush=True)
        if args.grad_checkpoint:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
    params = host.trainable_parameters() + lora_params
    if args.load_ckpt:
        ckpt = torch.load(args.load_ckpt, map_location="cpu",
                          weights_only=False)
        host.adapters.load_state_dict(ckpt["adapters"])
        saved_lora = ckpt.get("lora", [])
        if saved_lora and not lora_params:
            raise SystemExit("--load-ckpt contains LoRA but --lora not given")
        if lora_params:
            if len(saved_lora) != len(lora_params):
                raise SystemExit("LoRA checkpoint shape/config mismatch")
            with torch.no_grad():
                for param, saved in zip(lora_params, saved_lora):
                    param.copy_(saved.to(device=param.device,
                                         dtype=param.dtype))
        print(f"[a3] loaded checkpoint {args.load_ckpt}", flush=True)
    n_ad = sum(p.numel() for p in params)
    print(f"[a3] adapter params trainable={n_ad:,} layers={cfg.target_layers}",
          flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr)

    # The first run collapsed to "abstain on everything" because controls were
    # 68% of the training mix: silence was the loss-minimising strategy. Class
    # weights equalise the two objectives instead of out-voting the harder one.
    n_pos = sum(1 for it in train if not it["is_control"])
    n_ctl = len(train) - n_pos
    if args.balance == "posonly":
        train = [it for it in train if not it["is_control"]]
        n_pos, n_ctl = len(train), 0
        print(f"[a3] posonly: {n_pos} positive training items", flush=True)
    if args.balance == "class" and n_pos and n_ctl:
        w_pos = len(train) / (2.0 * n_pos)
        w_ctl = len(train) / (2.0 * n_ctl)
        print(f"[a3] class weights: positive={w_pos:.3f} control={w_ctl:.3f} "
              f"(n_pos={n_pos} n_ctl={n_ctl})", flush=True)
    else:
        w_pos = w_ctl = 1.0

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        epoch_items = list(train)
        if args.shuffle_seed >= 0:
            random.Random(args.shuffle_seed).shuffle(epoch_items)
        for item_idx, item in enumerate(epoch_items):
            # "both" alternates delivery by epoch and item parity, so every
            # item sees the prompt and the hook across two epochs while both
            # paths share the same target. This teaches hook equivalence
            # without making the hook the only way the task is presented.
            use_prompt = args.train_arm == "prompt" or (
                args.train_arm == "both" and (epoch + item_idx) % 2 == 0)
            if use_prompt:
                prompt = build_prompt(item, "prompt", cfg)
                host.set_memory(None)
            else:
                prompt = build_prompt(item, "a3", cfg)
                host.set_memory(encode_memory(host.model, tok, item["blocks"], cfg))
            ids, labels = encode_pair(tok, prompt, item["target"],
                                      cfg.device, args.content_only, cfg=cfg)
            raw = host(input_ids=ids, labels=labels).loss
            w = w_ctl if item["is_control"] else w_pos
            loss = raw * w
            loss.backward()
            if args.clip > 0:
                gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
                if step % 200 == 0 and step:
                    print(f"[a3] grad_norm={float(gn):.3f}", flush=True)
            opt.step()
            opt.zero_grad()
            host.set_memory(None)
            step += 1
            if step % 50 == 0:
                print(f"[a3] epoch {epoch} step {step} loss {raw.item():.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    print(f"[a3] trained {step} steps in {time.time() - t0:.0f}s", flush=True)

    if args.save_ckpt:
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"adapters": {k: v.detach().cpu()
                                 for k, v in host.adapters.state_dict().items()},
                    "lora": [p.detach().cpu() for p in lora_params],
                    "args": vars(args)}, args.save_ckpt)
        print(f"[a3] checkpoint saved {args.save_ckpt}", flush=True)

    if args.save_adapter:
        Path(args.save_adapter).parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v for k, v in host.adapters.state_dict().items()},
                   args.save_adapter)
        print(f"[a3] adapter saved {args.save_adapter}", flush=True)

    eval_pool = dev if args.eval_split == "dev" else test
    eval_items = eval_pool
    if args.max_test:
        hard = [i for i in eval_pool
                if i["kind"] in ("sum3", "nested", "aggregate")]
        rest = [i for i in eval_pool if i not in hard]
        if hard:
            eval_items = (hard + rest)[:args.max_test]
        else:
            # Positive/control items are stored in separate blocks; taking a
            # prefix would silently evaluate only one class.
            pos = [i for i in eval_pool if not i["is_control"]]
            ctl = [i for i in eval_pool if i["is_control"]]
            random.Random(0).shuffle(pos)
            random.Random(1).shuffle(ctl)
            n_pos = min(len(pos), args.max_test * len(pos) // max(1, len(eval_pool)))
            n_ctl = min(len(ctl), args.max_test - n_pos)
            eval_items = pos[:n_pos] + ctl[:n_ctl]
    rows = []
    nll_rows = []
    ft_rows = []
    for arm in [a.strip() for a in args.eval_arms.split(",") if a.strip()]:
        if args.eval_mode in ("nll", "both"):
            nll_rows.extend(evaluate_nll(host, tok, eval_items, cfg, arm=arm))
            ft_rows.extend(first_token_bits(host, tok, eval_items, cfg, arm=arm))
        if args.eval_mode in ("gen", "both"):
            rows.extend(evaluate(host, tok, eval_items, cfg, arm=arm,
                                 max_new=8 if args.smoke else 12))
    if nll_rows:
        agg = {}
        for r in nll_rows:
            key = f"{r['arm']}/{r['group']}"
            agg.setdefault(key, []).append(r["bits"])
        summary_nll = {k: {"n": len(v), "mean_bits": sum(v) / len(v)}
                       for k, v in agg.items()}
        (out_path.parent / f"a3_nll_{out_path.stem}.json").write_text(
            json.dumps(summary_nll, indent=2))
        print("NLL:", json.dumps(summary_nll, indent=2), flush=True)
        agg2 = {}
        for r in ft_rows:
            agg2.setdefault(f"{r['arm']}/{r['group']}", []).append(
                r["first_token_bits"])
        summary_ft = {k: {"n": len(v), "mean_bits": sum(v) / len(v)}
                      for k, v in agg2.items()}
        (out_path.parent / f"a3_firsttok_{out_path.stem}.json").write_text(
            json.dumps(summary_ft, indent=2))
        print("FIRST_TOKEN:", json.dumps(summary_ft, indent=2), flush=True)
    with out_path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = summarise(rows)
    (out_path.parent / f"a3_summary_{out_path.stem}.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

    # Guardrail: the skill the host already had must survive training. The
    # frozen baseline on the same 150 hard compose items is 0.820 (F_frozen).
    if args.compose_eval:
        cdef = json.loads(Path(args.compose_eval).read_text())
        ctest = build_items(cdef)[2]
        hard = [i for i in ctest
                if i["kind"] in ("sum3", "nested", "aggregate")]
        eval_c = hard[:150]
        crows = []
        saved_instruction = getattr(cfg, "task_instruction", "")
        saved_chat = getattr(cfg, "chat_template", False)
        cfg.task_instruction = ""
        cfg.chat_template = False
        for arm in ("a3", "prompt"):
            crows.extend(evaluate(host, tok, eval_c, cfg, arm=arm,
                                  max_new=12))
        csummary = summarise(crows)
        for r in crows:
            r["compose_guardrail"] = True
        with (out_path.parent / f"compose_{out_path.stem}.jsonl").open("w") as fh:
            for r in crows:
                fh.write(json.dumps(r) + "\n")
        (out_path.parent / f"compose_summary_{out_path.stem}.json").write_text(
            json.dumps(csummary, indent=2))
        print("COMPOSE_GUARDRAIL", json.dumps(csummary, indent=2), flush=True)
        if saved_chat:
            # Chat-trained arms get a second guardrail in the interface they
            # were trained with; its reference is the frozen chat baseline,
            # not the raw-prompt 0.820.
            cfg.chat_template = True
            chat_rows = []
            for arm in ("a3", "prompt"):
                chat_rows.extend(evaluate(host, tok, eval_c, cfg, arm=arm,
                                          max_new=12))
            chat_summary = summarise(chat_rows)
            with (out_path.parent /
                  f"compose_chat_{out_path.stem}.jsonl").open("w") as fh:
                for r in chat_rows:
                    fh.write(json.dumps(r) + "\n")
            (out_path.parent /
             f"compose_chat_summary_{out_path.stem}.json").write_text(
                json.dumps(chat_summary, indent=2))
            print("COMPOSE_CHAT_GUARDRAIL",
                  json.dumps(chat_summary, indent=2), flush=True)
        cfg.task_instruction = saved_instruction
        cfg.chat_template = saved_chat


if __name__ == "__main__":
    main()

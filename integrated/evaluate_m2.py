"""M2 — teacher-forced multi-point SHOW (refresh vs causal volume control).

For each target segment boundary the query is the true prefix's final 64 bytes
(teacher forcing: the model conditions on the true earlier segments), and one
match-local block is retrieved. Four prompt shapes per condition:

  no-store: context + target
  single:   context + [block at first boundary] + target
  volume:   context + [N blocks from the FIRST-boundary query] + target
  refresh:  context + block_1 + seg_1 + block_2 + seg_2 + ...

Causality is the point. An earlier draft gave `volume` the blocks retrieved at
all future boundaries and moved them to the front — that leaks future prefix
information and is invalid. The volume arm here uses only the first-boundary
query (information available at the start) and the same number of blocks as
refresh actually kept; only placement differs. Refresh blocks are selected
from prefixes available at their insertion point.

This measures multi-point consultation, not autonomous draft refresh (a later
generation-loop validation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .blocks import SourceMap, extract_blocks
from .gate import decide_agreement
from .xsa_client import Match, OneShotPositions

SEP = "\n\n---\n\n"
BLOCKS_PER_SEGMENT = 1  # equal block count per refresh point and for volume


def text(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")


def load_cuts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def split_target(target: bytes, nominal: int) -> list[bytes]:
    """Split at newline-ish boundaries so each segment is valid UTF-8."""
    out = []
    start = 0
    while start < len(target):
        end = min(len(target), start + nominal)
        if end < len(target):
            w0 = max(start + 1, end - 64)
            w1 = min(len(target), end + 64)
            nl = target.rfind(b"\n", w0, w1)
            if nl >= 0:
                end = nl + 1
            else:
                while end > start + 1:
                    try:
                        target[start:end].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        end -= 1
        piece = target[start:end]
        piece.decode("utf-8")
        out.append(piece)
        start = end
    return out


def assemble(context: str, seg_texts: list[str], blocks: list[str], mode: str,
             volume_blocks: list[str] | None = None):
    """Return (prompt, target character spans)."""
    target_text = "".join(seg_texts)
    if mode == "no-store":
        prompt = context
        return prompt + target_text, [(len(prompt),
                                       len(prompt) + len(target_text))]
    if mode == "single":
        first = blocks[0] if blocks else ""
        prefix = context + (SEP + first if first else "")
        return prefix + target_text, [(len(prefix),
                                       len(prefix) + len(target_text))]
    if mode == "volume":
        use = volume_blocks or []
        prefix = context + "".join(SEP + b for b in use if b)
        return prefix + target_text, [(len(prefix),
                                       len(prefix) + len(target_text))]
    if mode == "refresh":
        prompt = context
        spans = []
        for seg, block in zip(seg_texts, blocks):
            if block:
                prompt += SEP + block
            prompt += seg
            spans.append((len(prompt) - len(seg), len(prompt)))
        return prompt, spans
    raise ValueError(mode)


def run(c: dict, split: str, base_url: str, model: str, limit: int | None,
        out_dir: Path, refresh_bytes: int) -> dict:
    from .score import score_prompt_spans

    fixture = Path(c["fixture_root"])
    index_source = SourceMap(c["source"])
    fresh_source = SourceMap(c["fresh_source"])
    positions = OneShotPositions(c["xsa"], c["container"], k=c["k_positions"])
    runs = []
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{split}-m2.partial.jsonl"
    raw = raw_path.open("w")

    def blocks_for(boundary: int, query_source: SourceMap, label: str, mode: str,
                   max_blocks: int):
        query = query_source.slice(boundary - c["query_suffix_bytes"], boundary)
        m = positions.query(query)
        use_gate = mode in ("external", "gated")
        if use_gate:
            if label == "in_index":
                radius = (c["horizon_bytes"] + c["block_before"]
                          + c["block_after"])
                elig_pos = tuple(p for p in m.positions
                                 if abs(p - boundary) > radius)
            else:
                elig_pos = m.positions
            eligible = Match(m.query_len, m.mem_len, m.qoff,
                             m.occurrences, elig_pos)
            ok, why = decide_agreement(eligible, index_source, c)
            if ok:
                blocks = extract_blocks(
                    eligible, index_source,
                    before=c["block_before"], after=c["block_after"],
                    max_blocks=max_blocks)
            else:
                blocks = []
        else:
            blocks = extract_blocks(
                m, index_source,
                before=c["block_before"], after=c["block_after"],
                max_blocks=max_blocks)
            why = {"reason": "open" if blocks else "no_positions"}
        entry = {
            "boundary": boundary, "mem_len": m.mem_len,
            "occurrences": m.occurrences,
            "positions": list(m.positions)[:8],
            "blocks": [{"pos": b.pos, "start": b.start, "end": b.end,
                        "sha256": hashlib.sha256(b.data).hexdigest()}
                       for b in blocks],
            "gate": why,
        }
        return blocks, entry

    for label, source in (("in_index", index_source), ("fresh", fresh_source)):
        path = fixture / f"{split}-{label}.jsonl"
        if not path.exists():
            continue
        cuts = load_cuts(path)
        if limit:
            cuts = cuts[:limit]
        for rec in cuts:
            target = bytes.fromhex(rec["target_hex"])
            try:
                segs = split_target(target, refresh_bytes)
                seg_texts = [s.decode("utf-8") for s in segs]
            except UnicodeDecodeError:
                continue
            context_bytes = source.slice(rec["cut"] - c["context_bytes"], rec["cut"])
            context = text(context_bytes)
            modes = ("self", "external") if label == "in_index" else ("gated", "always")
            seg_blocks = {m: [] for m in modes}
            seg_manifest = {m: [] for m in modes}
            boundaries = []
            acc = 0
            for seg in segs:
                boundaries.append(rec["cut"] + acc)
                acc += len(seg)
            for boundary in boundaries:
                for mode in modes:
                    bl, entry = blocks_for(boundary, source, label, mode,
                                           BLOCKS_PER_SEGMENT)
                    seg_blocks[mode].append("\n---\n".join(text(b.data) for b in bl))
                    seg_manifest[mode].append(entry)
            # Causal volume control: retrieve from the FIRST boundary only, and
            # match the refresh arm's block count (repeat the first block if the
            # first query exposes fewer positions). Equal block count/bytes, no
            # future prefix information.
            volume_blocks = {}
            volume_manifest = {}
            volume_matched = {}
            for mode in modes:
                wanted = sum(1 for b in seg_blocks[mode] if b)
                if wanted:
                    first_blocks, entry = blocks_for(
                        boundaries[0], source, label, mode, wanted)
                    texts = [text(b.data) for b in first_blocks]
                    if texts:
                        volume_blocks[mode] = (texts * wanted)[:wanted]
                    else:
                        volume_blocks[mode] = []
                    volume_manifest[mode] = entry
                else:
                    volume_blocks[mode] = []
                    volume_manifest[mode] = {"reason": "no_refresh_blocks"}
                volume_matched[mode] = (
                    len(volume_blocks[mode]) == sum(1 for b in seg_blocks[mode] if b)
                    and sum(len(b.encode()) for b in volume_blocks[mode])
                    == sum(len(b.encode()) for b in seg_blocks[mode]))
            if label == "in_index":
                arms = ["no-store", "single", "volume", "refresh",
                        "volume-external", "refresh-external"]
            else:
                arms = ["no-store", "single", "volume", "refresh", "always-refresh"]
            for arm in arms:
                if arm == "no-store":
                    prompt, spans = assemble(context, seg_texts, [], "no-store")
                elif arm == "single":
                    mode = "self" if label == "in_index" else "gated"
                    prompt, spans = assemble(context, seg_texts, seg_blocks[mode], "single")
                elif arm == "volume":
                    mode = "self" if label == "in_index" else "gated"
                    prompt, spans = assemble(context, seg_texts, seg_blocks[mode],
                                             "volume", volume_blocks[mode])
                elif arm == "refresh":
                    mode = "self" if label == "in_index" else "gated"
                    prompt, spans = assemble(context, seg_texts, seg_blocks[mode], "refresh")
                elif arm == "volume-external":
                    prompt, spans = assemble(context, seg_texts,
                                             seg_blocks["external"], "volume",
                                             volume_blocks["external"])
                elif arm == "refresh-external":
                    prompt, spans = assemble(context, seg_texts,
                                             seg_blocks["external"], "refresh")
                elif arm == "always-refresh":
                    prompt, spans = assemble(context, seg_texts, seg_blocks["always"],
                                             "refresh")
                else:
                    raise ValueError(arm)
                t0 = time.time()
                scored = score_prompt_spans(base_url, model, prompt, spans, len(target))
                out = {
                    "id": rec["id"], "corpus": label, "arm": arm,
                    "model": model, "base_url": base_url,
                    "seconds": round(time.time() - t0, 3),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "segments": len(segs),
                    "refresh_manifest": seg_manifest.get(
                        "self" if (arm in ("single", "volume", "refresh")
                                   and label == "in_index")
                        else "external" if arm.endswith("external")
                        else "always" if arm == "always-refresh"
                        else "gated", []),
                    "volume_manifest": volume_manifest.get(
                        "self" if arm == "volume" and label == "in_index"
                        else "external" if arm == "volume-external"
                        else "gated", {}),
                    "block_counts": {
                        m: sum(1 for b in seg_blocks[m] if b) for m in modes},
                    "volume_block_counts": {
                        m: len(volume_blocks[m]) for m in modes},
                    "volume_matched": volume_matched,
                }
                out.update({k: v for k, v in scored.items() if k != "response"})
                out["response"] = scored["response"]
                runs.append(out)
                raw.write(json.dumps(out) + "\n")
                raw.flush()
            print(f"[m2] {rec['id']} " + " ".join(
                f"{a}={next(x['bpb'] for x in runs if x['id']==rec['id'] and x['arm']==a):.3f}"
                for a in arms), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{split}-m2.jsonl"
    with path.open("w") as f:
        for r in runs:
            f.write(json.dumps(r) + "\n")
    summary = {"runs": len(runs), "path": str(path),
               "model": model, "base_url": base_url}
    (out_dir / f"{split}-m2.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[m2] done {summary}", flush=True)
    raw.close()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--base-url", default="http://127.0.0.1:8120")
    ap.add_argument("--model", default="qwen3-14b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--refresh-bytes", type=int, default=256)
    ap.add_argument("--constants", default="integrated/constants.json")
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/runs")
    args = ap.parse_args()
    c = json.loads(Path(args.constants).read_text())
    run(c, args.split, args.base_url, args.model, args.limit,
        Path(args.out), args.refresh_bytes)

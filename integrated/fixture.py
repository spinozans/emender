"""Fixture construction for integrated consult (10 GB slice).

Two corpora, three conditions, kept separate because the compression rule and
the QA rule are NOT the same:

* ``in_index`` — cuts from pf-10gb, which is the indexed corpus. The query's
  own position is a legitimate match: this is the compression setting, and the
  match-local block around that position is the mechanism that produced the
  +0.7083 bpb result. Arms may include it (compression) or exclude it
  (external-redundancy diagnostic); the receipt must name which.
* ``fresh`` — cuts from freshcorpus/corpus/fresh.bin, collected after the
  index cutoff. There is no self position; any match is genuine external
  redundancy. Selection never uses the continuation.

Every record stores query/target bytes, m15 document id, and an xsa retrieval
snapshot. The answer (target) is used only for scoring, never for split, gate,
or template choice. Split by document id hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from .blocks import SourceMap
from .docs import DocMap
from .xsa_client import OneShotPositions, QueryRejected

RS = b"\x1e"


def sha256_file(path: str, chunk: int = 1 << 23) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def aligned_cut(rng: random.Random, source: SourceMap, horizon: int,
                scan: int = 512) -> int | None:
    lo, hi = 4096, len(source) - horizon - 4096
    if hi <= lo:
        return None
    p = rng.randrange(lo, hi)
    window = source.slice(p, min(p + scan, hi))
    i = window.find(b"\n")
    return None if i < 0 else p + i + 1


def fresh_documents(path: str, min_len: int) -> list[tuple[int, int, int]]:
    """(docid, start, end) for 0x1E-framed fresh corpus, excluding the RS byte."""
    data = Path(path).read_bytes()
    out = []
    start = 0
    docid = 0
    for i, b in enumerate(data):
        if b == 0x1E:
            if i - start >= min_len:
                out.append((docid, start, i))
            docid += 1
            start = i + 1
    if len(data) - start >= min_len:
        out.append((docid, start, len(data)))
    return out


def pick_pf_cuts(rng: random.Random, source: SourceMap, docs: DocMap, c: dict,
                 wanted: set[int], n: int, label: str) -> list[dict]:
    out: list[dict] = []
    seen_docs: set[int] = set()
    attempts = 0
    while len(out) < n and attempts < n * 200:
        attempts += 1
        cut = aligned_cut(rng, source, c["horizon_bytes"])
        if cut is None:
            continue
        query = source.slice(cut - c["query_suffix_bytes"], cut)
        if b"\0" in query or query.startswith(b"-"):
            continue
        try:
            d0, dend = docs.probe([cut, cut + c["horizon_bytes"] - 1])
        except RuntimeError:
            continue
        if d0.docid != dend.docid or d0.depth < c["query_suffix_bytes"]:
            continue
        if d0.docid in seen_docs or d0.docid % c["split_mod"] not in wanted:
            continue
        seen_docs.add(d0.docid)
        out.append({"corpus": "in_index", "cut": cut, "docid": d0.docid,
                    "doc_start": d0.start, "doc_depth": d0.depth,
                    "query_hex": query.hex()})
    print(f"[fixture] {label}: picked {len(out)}/{n} (attempts {attempts})",
          flush=True)
    return out


def pick_fresh_cuts(rng: random.Random, source: SourceMap, docs_meta,
                    c: dict, wanted: set[int], n: int) -> list[dict]:
    need = c["query_suffix_bytes"] + c["horizon_bytes"] + 1
    eligible = [d for d in docs_meta if d[0] % c["split_mod"] in wanted]
    rng.shuffle(eligible)
    out = []
    for docid, start, end in eligible:
        if len(out) >= n:
            break
        if end - start < need:
            continue
        cut = rng.randrange(start + c["query_suffix_bytes"],
                            end - c["horizon_bytes"])
        query = source.slice(cut - c["query_suffix_bytes"], cut)
        if b"\0" in query or query.startswith(b"-"):
            continue
        out.append({"corpus": "fresh", "cut": cut, "docid": docid,
                    "doc_start": start, "doc_depth": cut - start,
                    "query_hex": query.hex()})
    print(f"[fixture] fresh: picked {len(out)}/{n}", flush=True)
    return out


def build(split: str, n_per_corpus: int, seed: int, c: dict) -> dict:
    assert split in ("dev", "test")
    rng = random.Random(seed + (0 if split == "dev" else 1))
    wanted = set(c["dev_residues"] if split == "dev" else c["test_residues"])
    out_dir = Path(c["fixture_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pf = SourceMap(c["source"])
    pf_docs = DocMap(c["xsa"], c["container"])
    pf_cuts = pick_pf_cuts(rng, pf, pf_docs, c, wanted, n_per_corpus,
                           f"{split}/in_index")
    fresh_meta = fresh_documents(c["fresh_source"],
                                 c["query_suffix_bytes"] + c["horizon_bytes"] + 1)
    fresh = SourceMap(c["fresh_source"])
    fresh_cuts = pick_fresh_cuts(rng, fresh, fresh_meta, c, wanted, n_per_corpus)
    if len(pf_cuts) < n_per_corpus or len(fresh_cuts) < n_per_corpus:
        raise SystemExit("insufficient eligible cuts")

    # Retrieval snapshot (query-side only). Positions are corpus offsets into
    # pf-10gb; fresh cuts have no self position.
    positions = OneShotPositions(c["xsa"], c["container"], k=c["k_positions"])
    for label, source, cuts in (("in_index", pf, pf_cuts),
                                ("fresh", fresh, fresh_cuts)):
        all_positions = []
        for rec in cuts:
            q = bytes.fromhex(rec["query_hex"])
            m = positions.query(q)
            rec["retrieval"] = {
                "query_len": m.query_len, "mem_len": m.mem_len, "qoff": m.qoff,
                "occurrences": m.occurrences, "positions": list(m.positions),
            }
            all_positions.extend(m.positions)
        doc_of = pf_docs.doc_of(sorted(set(all_positions))) if all_positions else {}
        for i, rec in enumerate(cuts):
            rec["target_hex"] = source.slice(
                rec["cut"], rec["cut"] + c["horizon_bytes"]).hex()
            rec["split"] = split
            rec["id"] = f"{split}-{label}-{i:05d}"
            rec["retrieval"]["docids"] = [
                doc_of.get(p) for p in rec["retrieval"]["positions"]]
        path = out_dir / f"{split}-{label}.jsonl"
        with path.open("w") as f:
            for rec in cuts:
                f.write(json.dumps(rec) + "\n")
        print(f"[fixture] wrote {path} ({len(cuts)})", flush=True)

    meta = {
        "split": split,
        "seed": seed,
        "n_per_corpus": n_per_corpus,
        "in_index_cuts": len(pf_cuts),
        "fresh_cuts": len(fresh_cuts),
        "seconds": round(time.time() - t0, 1),
        "container": c["container"],
        "container_sha256": sha256_file(c["container"]),
        "source": c["source"],
        "source_sha256": sha256_file(c["source"]),
        "fresh_source": c["fresh_source"],
        "fresh_sha256": sha256_file(c["fresh_source"]),
        "one_shot_calls": positions.calls,
        "one_shot_seconds": round(positions.seconds, 1),
        "constants": c,
    }
    (out_dir / f"{split}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[fixture] done {split} in {meta['seconds']}s", flush=True)
    pf.close()
    fresh.close()
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--n-per-corpus", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--constants", default="integrated/constants.json")
    args = ap.parse_args()
    c = json.loads(Path(args.constants).read_text())
    build(args.split, args.n_per_corpus or c["cuts_per_stratum"],
          args.seed if args.seed is not None else c["seed"], c)

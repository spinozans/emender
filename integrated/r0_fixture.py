"""R0/R1 planted-redundancy fixtures with exact provenance.

Builds a small document corpus and XSA index where occurrence counts,
continuation agreement, mismatch, translation guides, and two-hop chains are
known by construction. Negative controls (same query, different continuation)
are part of the fixture, not an afterthought.

`xsa build --input DIR` concatenates files in ascending filename order with no
separator and embeds m15 docstarts. We write corpus.bin as those same bytes
concatenated, so positions are corpus offsets and docstarts gives exact docs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

from .xsa_client import _argv

QUERY_BYTES = 64
ANSWER_BYTES = 64
BRIDGE_BYTES = 64


def _phrase(rng: random.Random, n: int, tag: str) -> bytes:
    out = bytearray()
    while len(out) < n:
        out += f"{tag}{rng.getrandbits(40):010x}".encode()
    return bytes(out[:n])


def _filler(rng: random.Random, n: int, docid: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        out += f"w{docid}_{rng.getrandbits(32):08x} ".encode()
    return bytes(out[:n])


def _build_index(xsa: str, docs_dir: Path, index: Path) -> None:
    r = subprocess.run(
        _argv([xsa, "build", "--input", str(docs_dir), "-o", str(index),
               "--no-resume"]),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"xsa build failed: {r.stderr[-500:]!r}")


def build(out_dir: Path, *, xsa: str, seed: int = 20261211,
          n_filler: int = 24) -> dict:
    rng = random.Random(seed)
    docs: list[dict] = []
    cases: list[dict] = []

    def add_doc(text: bytes, tags: dict) -> int:
        docid = len(docs)
        docs.append({"docid": docid, "text": text, "tags": tags})
        return docid

    def support_doc(query: bytes, answer: bytes, tag: str, extra=None) -> int:
        docid = len(docs)
        prefix = _filler(rng, rng.randrange(64, 192), docid)
        suffix = _filler(rng, rng.randrange(64, 192), docid)
        text = prefix + query + answer + suffix
        tags = {"role": "support", "tag": tag}
        if extra:
            tags.update(extra)
        return add_doc(text, tags)

    def make_case(condition: str, query: bytes, answer: bytes,
                  support_docids: list[int], query_docid: int | None,
                  query_local: int | None, **extra) -> dict:
        starts = {}
        pos = 0
        for d in docs:
            starts[d["docid"]] = pos
            pos += len(d["text"])
        rec = {
            "condition": condition,
            "query_hex": query.hex(),
            "answer_hex": answer.hex(),
            "support_docids": support_docids,
            "query_docid": query_docid,
            "query_pos": (None if query_docid is None
                          else starts[query_docid] + query_local),
            "query_local": query_local,
        }
        rec.update(extra)
        cases.append(rec)
        return rec

    # One query per case family, unique by tag.
    for i in range(6):
        q = _phrase(rng, QUERY_BYTES, f"q{i:02d}")
        ans = _phrase(rng, ANSWER_BYTES, f"a{i:02d}")
        alt = _phrase(rng, ANSWER_BYTES, f"x{i:02d}")
        kind = ["unique", "agree3", "agree4", "disagree3",
                "mismatch", "multihop"][i]

        if kind == "unique":
            d = support_doc(q, ans, "unique")
            make_case("unique", q, ans, [d], d, len(docs[d]["text"]) - len(q) - len(ans),
                      note="self-only support; external must stay silent")
        elif kind.startswith("agree"):
            n = int(kind[-1])
            ids = [support_doc(q, ans, kind, {"family": i}) for _ in range(n)]
            qdoc = ids[0]
            qlocal = docs[qdoc]["text"].index(q)
            make_case(kind, q, ans, ids, qdoc, qlocal,
                      note=f"{n} places, all continuations identical")
        elif kind == "disagree3":
            ids = []
            for j in range(3):
                answer = ans if j == 0 else _phrase(rng, ANSWER_BYTES, f"x{i:02d}{j}")
                ids.append(support_doc(q, answer, "disagree", {"family": i, "variant": j}))
            qdoc = ids[0]
            qlocal = docs[qdoc]["text"].index(q)
            make_case("disagree3", q, ans, ids, qdoc, qlocal,
                      note="same query, incompatible continuations")
        elif kind == "mismatch":
            d = support_doc(q, ans, "mismatch", {"family": i})
            mutated = bytearray(q)
            mutated[31] = ord("Z") if mutated[31] != ord("Z") else ord("Y")
            make_case("mismatch", bytes(mutated), ans, [d], None, None,
                      canonical_query_hex=q.hex(),
                      note="one-byte mismatch; exact full suffix fails")
        elif kind == "multihop":
            pointer = _phrase(rng, QUERY_BYTES, f"p{i:02d}")
            bridge = _phrase(rng, BRIDGE_BYTES, f"b{i:02d}")
            a_ids = [support_doc(q, pointer, "hopA", {"family": i, "hop": 1})
                     for _ in range(2)]
            b_ids = [support_doc(bridge, ans, "hopB", {"family": i, "hop": 2})
                     for _ in range(3)]
            qa = a_ids[0]
            qlocal = docs[qa]["text"].index(q)
            make_case("multihop", q, pointer, a_ids + b_ids, qa, qlocal,
                      note="query finds pointer; guide maps pointer to bridge; "
                           "bridge finds answer",
                      guide={"kind": "pointer_to_query",
                             "pointer_hex": pointer.hex(),
                             "bridge_hex": bridge.hex()},
                      hops=[
                          {"docid": qa, "query_hex": q.hex(),
                           "query_local": qlocal, "target_hex": pointer.hex()},
                          {"docid": b_ids[0],
                           "query_hex": bridge.hex(),
                           "query_local": docs[b_ids[0]]["text"].index(bridge),
                           "target_hex": ans.hex()},
                      ],
                      final_answer_hex=ans.hex())

    # R1 translation-guide probe: two surface forms of equal length mapped by
    # an explicit table. Exact kernels fail without the guide; the guide is
    # metadata, not a hidden test-time assumption.
    for j in range(4):
        canonical = _phrase(rng, QUERY_BYTES, f"r1a{j}")
        guide = bytearray(canonical)
        for k in range(0, QUERY_BYTES, 7):
            guide[k] = ord("G") if guide[k] != ord("G") else ord("H")
        guide = bytes(guide)
        answer = _phrase(rng, ANSWER_BYTES, f"r1ans{j}")
        support = support_doc(canonical, answer, "paraphrase", {"family": 100 + j})
        make_case("translation_guide", guide, answer, [support], None, None,
                  canonical_query_hex=canonical.hex(),
                  guide={"kind": "byte_substitution", "from": "G/H",
                         "note": "surface forms differ by deterministic byte map"},
                  note="exact kernel fails without the translation guide")

    # Filler documents (also the distractor background).
    for _ in range(n_filler):
        docid = len(docs)
        add_doc(_filler(rng, rng.randrange(256, 2048), docid),
                {"role": "filler"})

    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(exist_ok=True)
    corpus = bytearray()
    starts = {}
    manifest = []
    for d in docs:
        starts[d["docid"]] = len(corpus)
        (docs_dir / f"doc{d['docid']:04d}.txt").write_bytes(d["text"])
        corpus += d["text"]
        manifest.append({"docid": d["docid"], "start": starts[d["docid"]],
                         "end": len(corpus), "tags": d["tags"]})
    corpus_path = out_dir / "corpus.bin"
    corpus_path.write_bytes(bytes(corpus))
    index_path = out_dir / "r0.sxi2"
    _build_index(xsa, docs_dir, index_path)

    # Resolve global query positions now that document starts are final.
    for i, rec in enumerate(cases):
        if rec["query_docid"] is not None:
            rec["query_pos"] = starts[rec["query_docid"]] + rec["query_local"]
        rec["id"] = f"r0-{i:03d}-{rec['condition']}"
        rec["support_docids"] = list(rec["support_docids"])
        rec["other_support_docids"] = [
            d for d in rec["support_docids"] if d != rec["query_docid"]]
        rec["self_in_index"] = rec["query_docid"] is not None
        rec["claim_row"] = ("C1/R0" if rec["condition"] in
                            ("unique", "agree3", "agree4", "disagree3", "multihop")
                            else "C3/R1")
    cases_path = out_dir / "cases.jsonl"
    with cases_path.open("w") as f:
        for rec in cases:
            f.write(json.dumps(rec) + "\n")
    (out_dir / "docs_manifest.json").write_text(json.dumps(manifest, indent=2))
    meta = {
        "seed": seed,
        "docs": len(docs),
        "cases": len(cases),
        "corpus": str(corpus_path),
        "corpus_bytes": len(corpus),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "index": str(index_path),
        "docs_dir": str(docs_dir),
        "query_bytes": QUERY_BYTES,
        "answer_bytes": ANSWER_BYTES,
        "notes": "xsa --input DIR concatenates files with no separator; docstarts "
                 "are embedded automatically. docids are ascending filenames.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[r0] docs={len(docs)} cases={len(cases)} corpus={len(corpus)}B -> {out_dir}",
          flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/r0")
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--n-filler", type=int, default=24)
    args = ap.parse_args()
    build(Path(args.out), xsa=args.xsa, seed=args.seed, n_filler=args.n_filler)

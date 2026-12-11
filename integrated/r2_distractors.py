"""Add real Pile bytes as distractor documents to the R2 corpus.

Task documents keep their names and are sorted before `zzz_dist_*`, so their
docids are unchanged. Distractors are contiguous slices of a real corpus file,
each treated as its own document. Long answer tokens (>=8 chars) are checked
for absence; short numeric fields (ports) are not treated as identifying.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from .xsa_client import _argv


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(r2_dir: Path, source_path: Path, out_dir: Path, *, xsa: str,
          n_chunks: int, chunk_bytes: int, seed: int = 20261211) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    corpus_dir = out_dir / "corpus"
    corpus_dir.mkdir(parents=True)
    old_meta = json.loads((r2_dir / "meta.json").read_text())
    old_manifest = json.loads((r2_dir / "docs_manifest.json").read_text())
    tasks = [json.loads(line) for line in
             (r2_dir / "tasks.jsonl").read_text().splitlines()]
    for src in sorted((r2_dir / "corpus").iterdir()):
        shutil.copy2(src, corpus_dir / src.name)
    shutil.copy2(r2_dir / "tasks.jsonl", out_dir / "tasks.jsonl")

    answer_tokens = sorted({
        tok.encode() for task in tasks for tok in task["answer_tokens"]
        if len(tok) >= 8
    })
    rng = random.Random(seed)
    source_size = source_path.stat().st_size
    if chunk_bytes <= 0 or n_chunks < 0:
        raise ValueError("chunk_bytes must be positive and n_chunks >= 0")
    if source_size < chunk_bytes:
        raise ValueError("source shorter than one chunk")
    used = []
    with source_path.open("rb") as f:
        for i in range(n_chunks):
            start = rng.randrange(0, source_size - chunk_bytes)
            f.seek(start)
            data = f.read(chunk_bytes)
            tries = 0
            while any(tok in data for tok in answer_tokens) and tries < 20:
                start = rng.randrange(0, source_size - chunk_bytes)
                f.seek(start)
                data = f.read(chunk_bytes)
                tries += 1
            if any(tok in data for tok in answer_tokens):
                raise RuntimeError("could not sample a leak-free distractor chunk")
            (corpus_dir / f"zzz_dist_{i:06d}.bin").write_bytes(data)
            used.append({"file": f"zzz_dist_{i:06d}.bin", "source_start": start,
                         "bytes": len(data), "sha256": _sha256_bytes(data)})

    files = sorted(corpus_dir.iterdir(), key=lambda p: p.name.encode())
    manifest = []
    corpus = bytearray()
    task_doc_count = len(old_manifest)
    task_names = [r["filename"] for r in old_manifest]
    assert [p.name for p in files[:task_doc_count]] == task_names, (
        "task document order changed")
    for docid, path in enumerate(files):
        raw = path.read_bytes()
        start = len(corpus)
        corpus += raw
        row = {"docid": docid, "filename": path.name,
               "start": start, "end": len(corpus),
               "sha256": _sha256_bytes(raw)}
        if docid < task_doc_count:
            old = old_manifest[docid]
            assert old["start"] == row["start"] and old["end"] == row["end"]
            assert old["filename"] == row["filename"]
            row["task_id"] = old["task_id"]
        else:
            row["task_id"] = None
            row["distractor"] = next(
                u for u in used if u["file"] == path.name)
        manifest.append(row)
    (out_dir / "docs_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "corpus.bin").write_bytes(bytes(corpus))
    index_path = out_dir / "r2.sxi2"
    import subprocess
    r = subprocess.run(
        _argv([xsa, "build", "--input", str(corpus_dir), "-o", str(index_path),
               "--no-resume"]),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"xsa build failed: {r.stderr[-500:]!r}")
    # Oracle docids are unchanged because task files sort before zzz_dist_*.
    meta = dict(old_meta)
    meta.update({
        "distractors": {
            "source": str(source_path), "n_chunks": n_chunks,
            "chunk_bytes": chunk_bytes, "seed": seed,
            "chunks": used,
        },
        "corpus": str(out_dir / "corpus.bin"),
        "corpus_bytes": len(corpus),
        "corpus_sha256": _sha256_bytes(bytes(corpus)),
        "docs_manifest": str(out_dir / "docs_manifest.json"),
        "index": str(index_path),
        "corpus_dir": str(corpus_dir),
        "task_docids_unchanged": True,
    })
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[distractors] docs={len(files)} bytes={len(corpus)} -> {out_dir}",
          flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", default="/mnt/nvme2n1/erikg/emend/integrated/r2")
    ap.add_argument("--source", default="/mnt/nvme2n1/erikg/pf-10gb.txt")
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/r2plus")
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--chunks", type=int, default=128)
    ap.add_argument("--chunk-bytes", type=int, default=1 << 20)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()
    build(Path(args.r2), Path(args.source), Path(args.out), xsa=args.xsa,
          n_chunks=args.chunks, chunk_bytes=args.chunk_bytes, seed=args.seed)

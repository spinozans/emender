"""Merge and validate real-retrieval training shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .retrieval_data import doc_role


def merge(shard_dirs, out_path: str) -> dict:
    items, controls = [], []
    counts = {}
    seen: set[str] = set()
    for d in shard_dirs:
        p = Path(d)
        data = json.loads((p / "retrieval.json").read_text())
        for key, bucket in (("items", items), ("control_items", controls)):
            for item in data[key]:
                if item["id"] in seen:
                    continue
                assert item["answer_in_blocks"] is (key == "items")
                assert item["docid"] not in item["block_docids"] or key != "items"
                seen.add(item["id"])
                bucket.append(item)
        for k, v in data["meta"]["counts"].items():
            counts[k] = counts.get(k, 0) + v
    for bucket in (items, controls):
        for item in bucket:
            assert set(item).issuperset(
                {"id", "kind", "mode", "query", "blocks", "target", "split"})
    # Target documents are the held-out unit and must be disjoint across
    # splits. Memory documents come from a shared, target-disjoint pool and are
    # intentionally allowed to repeat across splits.
    target_docs: dict[str, set[int]] = {"train": set(), "dev": set(),
                                        "test": set()}
    memory_docs: set[int] = set()
    for bucket in (items, controls):
        for item in bucket:
            assert doc_role(item["docid"]) == 0, "target doc is in memory role"
            target_docs[item["split"]].add(item["docid"])
            for d in item["block_docids"]:
                assert doc_role(d) != 0, "target-pool doc used as evidence"
                memory_docs.add(d)
    for a in target_docs:
        for b in target_docs:
            if a < b:
                overlap = target_docs[a] & target_docs[b]
                assert not overlap, f"target split leak {a}/{b}: {len(overlap)}"
    all_targets = set().union(*target_docs.values())
    assert not (all_targets & memory_docs), "target document appeared as memory"
    payload = {"items": items, "control_items": controls,
               "meta": {"shards": [str(x) for x in shard_dirs],
                        "counts": counts}}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    counts.update({"merged_positive": len(items),
                   "merged_control": len(controls),
                   "target_documents": len(all_targets),
                   "memory_documents": len(memory_docs),
                   "output": str(out)})
    (out.parent / "merge_receipt.json").write_text(json.dumps(counts, indent=1))
    print(f"[merge] positive={len(items)} control={len(controls)} -> {out}",
          flush=True)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out",
                    default="/mnt/nvme2n1/erikg/emend/integrated/retrieval/merged.json")
    args = ap.parse_args()
    merge(args.shards, args.out)

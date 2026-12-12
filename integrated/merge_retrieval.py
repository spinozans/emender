"""Merge and validate real-retrieval training shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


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
    # Verify exact document-disjointness across target/evidence on every split.
    docs_by_split: dict[str, set[int]] = {"train": set(), "dev": set(),
                                          "test": set()}
    for bucket in (items, controls):
        for item in bucket:
            docs_by_split[item["split"]].update(item["block_docids"])
            docs_by_split[item["split"]].add(item["docid"])
    for a in docs_by_split:
        for b in docs_by_split:
            if a < b:
                overlap = docs_by_split[a] & docs_by_split[b]
                assert not overlap, f"doc split leak {a}/{b}: {len(overlap)}"
    payload = {"items": items, "control_items": controls,
               "meta": {"shards": [str(x) for x in shard_dirs],
                        "counts": counts}}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    counts.update({"merged_positive": len(items),
                   "merged_control": len(controls), "output": str(out)})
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

"""T4 offline update, streaming-frontier and post-release charge check."""

import argparse, json
from pathlib import Path
from .frozen_packet_verify import audit as common
from .serving_verify import HERE

ROOT = HERE / "receipts/memory-program-t4"


def audit(root=ROOT, packets=None):
    return common(root, packets, stream=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--packets", type=Path)
    args = ap.parse_args()
    print(json.dumps(audit(args.root, args.packets), indent=2, allow_nan=False))

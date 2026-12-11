"""Wait for the SA32 product and a quiet box, measure the ladder, release the gate.

Protocol agreed with sxgc: their typed 1/10/100 GB chain holds on
``TYPED-GO``; I measure the dense-anchor container first, then release it.

Discipline encoded here (each of these has burned this project before):
  * do not measure while any build is running, and require a low load average;
  * record the load average and the binary identity *inside* the receipt, so a
    contended number can never be quoted as if it were clean;
  * compare k6 and SA32 on identical queries, and report p50/p95/p99/max plus
    rows/positions yield, because latency and yield move together;
  * always write a status file; touch the release gate even if measurement
    fails, so a client-side bug cannot stall someone else's build chain. If the
    product never appears, do not touch it — their build owns that case.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from .blocks import SourceMap
from .xsa_client import OneShotPositions
from .xsa_v2 import MemServeV2


def loadavg() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def builds_running() -> int:
    r = subprocess.run(["ps", "-eo", "args", "--no-headers"],
                       stdout=subprocess.PIPE, text=True)
    n = 0
    for line in r.stdout.splitlines():
        if "xsa" in line and "build" in line and "--pfp" in line:
            n += 1
    return n


def wait_for_product(path: Path, *, stable_s: int, timeout_s: int,
                     log) -> bool:
    start = time.time()
    last = None
    stable_since = None
    ticks = 0
    while time.time() - start < timeout_s:
        ticks += 1
        if ticks % 10 == 0:
            log(f"heartbeat: waiting for {path.name} "
                f"(loadavg={loadavg():.2f}, builds={builds_running()}, "
                f"{int(time.time() - start)}s)")
        if path.exists():
            size = path.stat().st_size
            if size != last:
                last = size
                stable_since = time.time()
                log(f"product present, size={size}")
            elif time.time() - stable_since >= stable_s:
                log("product stable")
                return True
        else:
            time.sleep(30)
        time.sleep(30)
    log("timeout waiting for product")
    return False


def wait_quiet(*, max_load: float, timeout_s: int, log) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        la, nb = loadavg(), builds_running()
        if nb == 0 and la <= max_load:
            log(f"quiet: loadavg={la:.2f} builds=0")
            return True
        log(f"waiting: loadavg={la:.2f} builds={nb}")
        time.sleep(30)
    log("timeout waiting for quiet box")
    return False


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, int(q * len(xs)) - 1)] if xs else None


def measure(container: str, source: str, queries: list[bytes],
            depths: list[int], xsa: str) -> dict:
    serve = MemServeV2(xsa, container, jobs=4, k=8, rungs=depths,
                       with_docs=True)
    frame_t, pos_total, rung_total, lf_skipped = [], [], [], 0
    first = None
    for q in queries:
        t = time.monotonic()
        frame = serve.query(q)
        frame_t.append(time.monotonic() - t)
        pos_total.append(len(frame["positions"]))
        rung_total.append(len(frame["rungs"]))
        if first is None:
            first = frame
    serve.close()
    one = OneShotPositions(xsa, container, k=8)
    one_t = []
    for q in queries:
        t = time.monotonic()
        one.query(q)
        one_t.append(time.monotonic() - t)
    rest = frame_t[1:] or frame_t
    one_rest = one_t[1:] or one_t
    return {
        "container": container,
        "container_bytes": Path(container).stat().st_size,
        "queries": len(queries),
        "depths": depths,
        "rungs_frame_ms": {
            "p50": statistics.median(rest) * 1e3,
            "p95": pct(rest, 0.95) * 1e3,
            "p99": pct(rest, 0.99) * 1e3,
            "max": max(rest) * 1e3,
        },
        "one_shot_ms": {
            "p50": statistics.median(one_rest) * 1e3,
            "p95": pct(one_rest, 0.95) * 1e3,
            "p99": pct(one_rest, 0.99) * 1e3,
            "max": max(one_rest) * 1e3,
        },
        "positions_per_frame": statistics.mean(pos_total),
        "rungs_per_frame": statistics.mean(rung_total),
        "docids_present": all(len(r["docids"]) == len(r["positions"])
                              for r in first["rungs"]) if first else None,
        "sample_frame": {
            "best_len": first["best_len"] if first else None,
            "occurrences": first["occurrences"] if first else None,
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sa32",
                    default="/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-sa32.sxi2")
    ap.add_argument("--k6",
                    default="/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2")
    ap.add_argument("--source", default="/mnt/nvme2n1/erikg/pf-10gb.txt")
    ap.add_argument("--xsa", default="/home/erikg/.cargo/bin/xsa-1cfcdd6d757c")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--depths", default="1024,512,256,128,64")
    ap.add_argument("--out-dir", default="/mnt/nvme2n1/erikg/emend/integrated/receipts")
    ap.add_argument("--gate", default="/mnt/nvme2n1/erikg/ladder/TYPED-GO")
    ap.add_argument("--max-load", type=float, default=8.0)
    ap.add_argument("--timeout-hours", type=float, default=6.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "ladder_watch.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    log(f"start sa32={args.sa32} xsa={args.xsa} max_load={args.max_load}")
    sa32 = Path(args.sa32)
    timeout = int(args.timeout_hours * 3600)
    if not wait_for_product(sa32, stable_s=120, timeout_s=timeout, log=log):
        log("no product; NOT touching the gate")
        raise SystemExit(0)

    src = SourceMap(args.source)
    queries = []
    for i in range(args.n):
        off = 3_000_000 + i * 7919
        queries.append(src.slice(off, off + 64))
    src.close()
    depths = [int(x) for x in args.depths.split(",")]

    receipt = {"xsa": args.xsa, "source": args.source, "queries": args.n,
               "depths": depths}
    try:
        version = subprocess.run([args.xsa, "--version"],
                                 stdout=subprocess.PIPE, text=True).stdout
        receipt["xsa_version"] = version.strip().splitlines()[0]
        if not wait_quiet(max_load=args.max_load, timeout_s=timeout, log=log):
            raise RuntimeError("box never became quiet")
        receipt["loadavg_at_measure"] = loadavg()
        receipt["builds_running_at_measure"] = builds_running()
        receipt["k6"] = measure(args.k6, args.source, queries, depths, args.xsa)
        log(json.dumps(receipt["k6"], indent=1))
        receipt["sa32"] = measure(str(sa32), args.source, queries, depths,
                                 args.xsa)
        log(json.dumps(receipt["sa32"], indent=1))
        k, s = receipt["k6"]["rungs_frame_ms"], receipt["sa32"]["rungs_frame_ms"]
        receipt["verdict"] = {
            "p95_ratio_sa32_over_k6": s["p95"] / k["p95"] if k["p95"] else None,
            "p50_ratio_sa32_over_k6": s["p50"] / k["p50"] if k["p50"] else None,
            "tail_collapsed": bool(s["p95"] <= max(4 * s["p50"], k["p95"] / 2)),
        }
        log(f"verdict {json.dumps(receipt['verdict'])}")
        receipt["status"] = "complete"
    except Exception as e:  # noqa: BLE001 - we must still release the gate
        receipt["status"] = "failed"
        receipt["error"] = repr(e)[:500]
        log(f"measurement failed: {receipt['error']}")
    (out / "sa32_ladder.json").write_text(json.dumps(receipt, indent=2))
    Path(args.gate).parent.mkdir(parents=True, exist_ok=True)
    Path(args.gate).touch()
    log(f"receipt written; gate touched at {args.gate}")

"""Detached program-profile broker owner and independent receipt watcher (watch never acquires a card)."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from .w3_launch import fields, procstat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["launch", "watch"])
    parser.add_argument("attempt", type=int)
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--packed", action="store_true", help="P2 packed training path")
    kinds.add_argument("--serving", action="store_true", help="S1 Triton serving path")
    kinds.add_argument("--cohort", action="store_true", help="S2 compute-cohort serving")
    kinds.add_argument("--cache", action="store_true", help="S3 incremental byte host")
    kinds.add_argument("--large", action="store_true", help="S4 retained 150M GDN2 host")
    kinds.add_argument("--graph", action="store_true", help="S5 static retained host step")
    kinds.add_argument("--resident", action="store_true", help="S6 bounded resident host churn")
    kinds.add_argument("--wide", action="store_true", help="S7 function-preserving wide shape test")
    args = parser.parse_args()
    kind = next(
        (
            k
            for flag, k in (
                (args.wide, "s7"),
                (args.resident, "s6"),
                (args.graph, "s5"),
                (args.large, "s4"),
                (args.cache, "s3"),
                (args.cohort, "s2"),
                (args.serving, "s1"),
                (args.packed, "p2"),
            )
            if flag
        ),
        "p1",
    )
    expected = {"s1": 17280, "s2": 13056, "s3": 13056, "s4": 8704, "s5": 8704, "s6": 2968, "s7": 8704}.get(
        kind
    )
    folder = Path(f"output/memory-program-{kind}") / f"attempt{args.attempt}"
    if args.action == "launch":
        folder.mkdir(exist_ok=False)
        with (folder / "console").open("xb") as stream:
            p = subprocess.Popen(
                ["bash", str(Path(__file__).with_name("program_profile_leased.sh")), str(args.attempt), kind],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        info = dict(pid=p.pid, start=procstat(p.pid)[19])
        (folder / "launch.json").write_text(json.dumps(info))
        print(info)
        return
    info = json.loads((folder / "launch.json").read_text())
    pid = info["pid"]
    prev = None
    while not (folder / "released").exists():
        st = procstat(pid)
        if not st or st[19] != info["start"] or st[0] == "Z":
            if (folder / "released").exists():
                break
            raise RuntimeError(
                "owner died without release (or early refusal); inspect console, do not restart"
            )
        if (folder / "progress.json").exists() and (folder / "initial").exists():
            initial = fields(folder / "initial")
            f = Path(".wg/gpu_leases") / initial["gpu"]
            prog = json.loads((folder / "progress.json").read_text())
            if f.exists() and prev != prog:
                now = fields(f)
                if (now["pid"], now["starttime"], st[1]) != (str(pid), info["start"], "1"):
                    raise ValueError("changed live owner")
                obs = dict(
                    owner=pid,
                    starttime=st[19],
                    ppid=int(st[1]),
                    heartbeat=int(now["heartbeat"]),
                    progress=prog,
                )
                with (folder / "survival.jsonl").open("a") as out:
                    out.write(json.dumps(obs) + "\n")
                if (
                    args.packed
                    and prog.get("cell") == "packed-b32"
                    and prog["phase"] == "updated"
                    and prog["targets_scored"] == 4096
                    and int(now["heartbeat"]) > int(initial["heartbeat"])
                ):
                    (folder / "watch-ack").write_text("updated B32 under renewed live lease\n")
                if (
                    expected is not None
                    and prog["phase"] == "complete"
                    and prog["total_emitted"] == expected
                    and int(now["heartbeat"]) > int(initial["heartbeat"])
                ):
                    (folder / "watch-ack").write_text(
                        f"observed all {expected} emitted bytes under renewed live lease\n"
                    )
                print(obs, flush=True)
                prev = prog
        time.sleep(0.25)
    released = fields(folder / "released")
    print(released, flush=True)
    raise SystemExit(int(released["rc"]))


if __name__ == "__main__":
    main()

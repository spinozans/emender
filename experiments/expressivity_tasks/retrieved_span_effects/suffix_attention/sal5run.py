"""SAL-5 stage: hosts -> sealed weights -> gate on cal -> open test once.

One stage name, one lease, no retry. Every phase receipt is written before the
next phase runs, so a failure leaves an exact resume point:

  1. train both hosts on the FIT role            -> <arm>.pt + receipt
  2. fit the gate on CAL against each host       -> gate.json (+ sha)
  3. open TEST (touch the marker, once)          -> test-opened
  4. score every arm on TEST                     -> document-losses.npz
  5. zstd baselines on the same test bytes       -> complete.json + meter
"""

import hashlib
import json
import os

import numpy as np
import torch

from ..window import ROOT, descendant, fields, get, need, put
from .sal5 import sha
from . import sal5
from . import gate as sal_gate


def lease_identity():
    gpu = os.environ.get("GPU_LEASE_HELD")
    owner = get(sal_gate.JOB / "owner.json")
    need(
        gpu in ("0", "1")
        and gpu == os.getenv("CUDA_VISIBLE_DEVICES")
        and torch.cuda.device_count() == 1
        and descendant(os.getpid(), owner["pid"]),
        "real leased device required",
    )
    lock = fields(ROOT / ".wg/gpu_leases" / gpu)
    need(
        (lock["pid"], lock["starttime"], lock["adopted"])
        == (str(owner["pid"]), owner["start"], "1"),
        "foreign lease",
    )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return owner


def main():
    sal5.rebind()
    JOB, DATA = sal_gate.JOB, sal_gate.DATA
    lease_identity()
    a = get(JOB / "admission.json")
    stage = a["stage"]
    units = 0

    def tick(label):
        nonlocal units
        units += 1
        put(
            JOB / f"progress-{stage}.json",
            dict(units=units, pid=os.getpid(), label=label),
        )

    tick("leased device verified")
    dev = torch.device("cuda")
    for role in ("cal", "test"):
        for d in sal5.DEPTHS:
            need(
                sha(DATA / f"consult-{role}-d{d}.rows")
                == get(DATA / f"consult-{role}-d{d}.json")["rows_sha"],
                f"unsealed consult rows for {role} at depth {d}",
            )

    # 1. hosts, one per seed, trained on the fit role only
    hosts = {}
    for seed in sal5.SEEDS5:
        key = f"host.{seed}"
        p = JOB / (key + ".pt")
        if p.exists():
            z = get(JOB / (key + ".json"))
            need(sha(p) == z["weights_sha"], "sealed host weights mismatch")
            net = sal5.Host(seed).to(dev)
            net.load_state_dict(torch.load(p, map_location=dev))
            net.eval()
            hosts[seed] = net
            tick(f"resumed sealed host {seed}")
            continue
        net = sal5.train_host(seed)
        torch.save(net.state_dict(), p)
        put(
            JOB / (key + ".json"),
            dict(
                weights_sha=sha(p),
                seed=seed,
                updates=2048,
                role="fit",
                rows_sha=sha(DATA / "rows.json"),
                ctx=sal5.CTX,
                stride=sal5.STRIDE,
            ),
        )
        hosts[seed] = net.eval()
        tick(f"trained host {seed}")
    hosts_sha = hashlib.sha256(
        json.dumps(
            [get(JOB / f"host.{s}.json") for s in sal5.SEEDS5], sort_keys=True
        ).encode()
    ).hexdigest()
    tick("hosts sealed")

    # 2. per-position model distributions on cal (the gate's fitting data)
    cal_hist, cal_width, cal_eof, cal_used, cal_exact, cal_census = sal5.telescope(
        "cal"
    )
    cal_t = sal5.targets("cal")
    cal_feats = sal5.gate_features(cal_hist, cal_width, cal_eof, cal_used)
    cons_lp, cons_ok = sal5.consult_logprobs(cal_hist, cal_width, cal_eof)
    gates = {}
    for seed in sal5.SEEDS5:
        lp = sal5.host_logprobs(hosts[seed], "cal", dev)
        gates[seed] = sal5.fit_gate(seed, cal_feats, lp, cons_lp, cons_ok, cal_t)
        tick(f"gate fit on cal for seed {seed}")
    put(
        JOB / "gate.json",
        dict(
            gates={
                str(k): {kk: np.asarray(vv).tolist() for kk, vv in g.items()}
                for k, g in gates.items()
            },
            fitted_on="cal",
            cal_rows_sha={
                str(d): sha(DATA / f"consult-cal-d{d}.rows") for d in sal5.DEPTHS
            },
            ladder=list(sal5.DEPTHS),
            features=["confidence", "log1p_ctxlen", "log1p_width"],
            test_opened=False,
        ),
    )
    del cal_hist, cal_width, cal_eof, cal_used, cal_feats, cons_lp
    tick("gate sealed before the test role exists")

    # 3. open the test role, once
    marker = DATA / "test-opened"
    marker.touch(exist_ok=False)
    gate = get(JOB / "gate.json")
    gate["test_opened"] = True
    gate["test_opened_epoch"] = int(marker.stat().st_mtime)
    put(JOB / "gate.json", gate)
    tick("test role opened once, after the gate seal")

    # 4. score every arm on the test role
    hist, width, eof, used, exact, census = sal5.telescope("test")
    t = sal5.targets("test")
    _, t_ok = sal5.consult_logprobs(hist, width, eof, exact)
    st = sal5.strata(hist, width, eof, t_ok)
    losses = {}
    for seed in sal5.SEEDS5:
        lp = sal5.host_logprobs(hosts[seed], "test", dev)
        arms, _ = sal5.arms_for(lp, hist, width, eof, used, t, gates[seed], exact)
        for arm, bits in arms.items():
            losses[f"{seed}.{arm}"] = bits
        tick(f"scored seed {seed} on test")
    np.savez(
        JOB / "document-losses.npz",
        **{k: v.astype(np.float32) for k, v in losses.items()},
        targets=t,
        width=width,
        eof=eof,
        flags=np.stack([st[k] for k in st], -1).astype(np.int8),
        strata_keys=np.array(list(st)),
    )
    tick("four arms scored on identical test targets")

    # 5. zstd baselines on the same bytes
    test_bytes = b"".join(
        bytes(sal5.doc_bytes(r, sal5.POSITIONS + 1)) for r in sal5._load("test")
    )
    zstd_price = sal5.zstd_price(test_bytes)
    tick("zstd baselines on the same test bytes")

    quality = sal5.quality(losses, st, sal5.SEEDS5)
    put(
        JOB / "complete.json",
        dict(
            qualified=a["qualified"],
            units=units,
            stage=stage,
            device=str(dev),
            hardware=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            hosts={str(s): get(JOB / f"host.{s}.json") for s in sal5.SEEDS5},
            hosts_sha=hosts_sha,
            gate=gate,
            quality=quality,
            zstd=zstd_price,
            rows_sha=sha(DATA / "rows.json"),
            consult={
                role: get(DATA / f"consult-{role}-d{d}.json")
                for role in ("cal", "test")
                for d in sal5.DEPTHS
            },
            ladder=dict(depths=list(sal5.DEPTHS), cal=cal_census, test=census),
            scores_sha=sha(JOB / "document-losses.npz"),
        ),
    )
    put(
        JOB / f"meter-{stage}.json",
        dict(complete_sha=sha(JOB / "complete.json"), units=units, stage=stage),
    )
    tick("terminal receipt sealed")
    print("SEALED", sha(JOB / "complete.json"), flush=True)


if __name__ == "__main__":
    main()

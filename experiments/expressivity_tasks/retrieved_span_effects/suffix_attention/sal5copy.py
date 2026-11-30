"""SAL-5 copy channel: how often is the exact copy WRONG, and what does an escape cost?

`sal5.arms_for` defines

    singleton = ok & (width > 0) & (eof == 0) & (hist.max(-1) == width)
    gated_x   = np.where(singleton, 0.0, gated)

so `gated_x` is zero at every singleton position *whether or not the copied byte was
right*. The arm can therefore never report an infinite loss, and the absence of
infinities in the sealed artefact is guaranteed by that `np.where` rather than
measured. This stage measures the thing the arm cannot: the copy's error rate, by
depth, and the real cost of an escaped copy channel

    p(x) = (1 - eps) * 1[x == copy] + eps * p_mix(x)

for a sweep of `eps`, where `p_mix` is the sealed `gated` arm's probability of the
true byte. Reads only the paid row streams and the sealed losses; no container
access, no GPU.
"""

import json

import numpy as np

from ..window import put
from . import gate as sal_gate
from . import sal5

SEEDS = (5751, 5752)
EPS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5)


def copy_mask(role):
    """(hist, width, eof, used, exact, targets) for a role, from paid row streams."""
    hist, width, eof, used, exact, _census = sal5.telescope(role)
    t = np.asarray(sal5.targets(role)).astype(np.int64)
    ok = (width > 0) & exact
    copy = ok & (eof == 0) & (hist.max(-1) == width)
    return hist.argmax(-1), copy, used, t


def per_depth_escape(seed):
    """eps_d fitted on CAL (Laplace-smoothed error rate), applied once to TEST.

    A single global eps cannot serve both a 0.2 %-wrong copy at depth 1024 and a
    34 %-wrong copy at depth 4; this prices each depth with its own measured rate.
    """
    carg, ccopy, cused, ct = copy_mask("cal")
    eps = {}
    for d in sal5.DEPTHS:
        m = ccopy & (cused == d)
        wrong = int((m & (carg != ct)).sum())
        n = int(m.sum())
        # Laplace: one wrong and one right pseudo-count, so a depth that never
        # erases on cal is still charged a small, honest escape rate.
        eps[str(d)] = (wrong + 1.0) / (n + 2.0) if n else 0.5
    targ, tcopy, tused, tt = copy_mask("test")
    losses = np.load(sal_gate.JOB.parent / "device" / "document-losses.npz")
    g = losses[f"{seed}.gated"].astype(np.float64)
    p_mix = np.power(2.0, -g)
    rate = np.full(tt.shape, 0.5)
    for d in sal5.DEPTHS:
        rate = np.where(tcopy & (tused == d), eps[str(d)], rate)
    p = np.where(tcopy, (1.0 - rate) * (targ == tt) + rate * p_mix, p_mix)
    bits = -np.log2(np.maximum(p, 1e-30))
    paired = np.isfinite(g)
    by_depth = {}
    for d in sal5.DEPTHS:
        m = tcopy & (tused == d) & paired
        by_depth[str(d)] = dict(
            eps_cal=eps[str(d)],
            positions=int(m.sum()),
            bits=float(bits[m].mean()) if bool(m.any()) else None,
            gated_bits=float(g[m].mean()) if bool(m.any()) else None,
        )
    return dict(
        eps_by_depth=eps,
        bpb_paired=float(bits[paired].mean()),
        gated_bpb=float(g[paired].mean()),
        by_depth=by_depth,
    )


def main():
    sal5.rebind()
    device = sal_gate.JOB.parent / "device"
    losses = np.load(device / "document-losses.npz")
    hist, width, eof, used, exact, census = sal5.telescope("test")
    t = np.asarray(sal5.targets("test")).astype(np.int64)
    ok = (width > 0) & exact
    argmax = hist.argmax(-1)
    copy = ok & (eof == 0) & (hist.max(-1) == width)
    right = copy & (argmax == t)

    out = dict(
        population="test, in-container",
        positions=int(t.size),
        copy_positions=int(copy.sum()),
        copy_share=float(copy.mean()),
        copy_correct=int(right.sum()),
        copy_wrong=int((copy & ~right).sum()),
        copy_error_rate=float((copy & ~right).sum() / max(int(copy.sum()), 1)),
        ladder_census=census,
        by_depth={},
        note=(
            "`gated_x` zeroes every copy position by construction via np.where, so its "
            "sealed bits/byte cannot show a wrong copy. This measures the copy itself."
        ),
    )

    for d in sal5.DEPTHS:
        m = copy & (used == d)
        if not bool(m.any()):
            out["by_depth"][str(d)] = dict(positions=0)
            continue
        wrong = int((m & ~right).sum())
        out["by_depth"][str(d)] = dict(
            positions=int(m.sum()),
            wrong=wrong,
            error_rate=float(wrong / int(m.sum())),
        )
        print(f"depth {d:>5}  copy {int(m.sum()):>7}  wrong {wrong:>6}  "
              f"error {100.0 * wrong / int(m.sum()):6.3f} %", flush=True)

    # What the escape costs, using the sealed `gated` arm as the fallback.
    for seed in SEEDS:
        g = losses[f"{seed}.gated"].astype(np.float64)
        p_mix = np.power(2.0, -g)  # gated bits -> probability of the true byte
        paired = np.isfinite(g)
        sweep = {}
        for eps in EPS:
            p = np.where(
                copy,
                (1.0 - eps) * (argmax == t) + eps * p_mix,
                p_mix,
            )
            bits = -np.log2(np.maximum(p, 1e-30))
            sweep[str(eps)] = dict(
                bpb_paired=float(bits[paired].mean()),
                bpb_at_copy=float(bits[copy & paired].mean()) if bool((copy & paired).any()) else None,
            )
        out[f"escaped_sweep.{seed}"] = sweep
        print(seed, json.dumps({k: round(v["bpb_paired"], 4) for k, v in sweep.items()}),
              flush=True)

    out["per_depth_escape"] = {str(s_): per_depth_escape(s_) for s_ in SEEDS}
    for s_, r in out["per_depth_escape"].items():
        print("per-depth eps", s_, "bpb %.4f vs gated %.4f" % (r["bpb_paired"], r["gated_bpb"]),
              json.dumps({k: round(v["eps_cal"], 5) for k, v in r["by_depth"].items()}), flush=True)

    out["gated_bpb"] = {
        str(s): float(np.nanmean(losses[f"{s}.gated"])) for s in SEEDS
    }
    put(device / "copy-census.json", out)
    print("copy_error_rate", round(out["copy_error_rate"], 6), flush=True)
    print("wrote", device / "copy-census.json", flush=True)


if __name__ == "__main__":
    main()

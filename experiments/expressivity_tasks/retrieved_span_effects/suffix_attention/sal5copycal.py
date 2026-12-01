"""SAL-5 copy calibration: the ACTUAL copy error rate, per position, and what it is worth.

The per-depth escape in `sal5copy.py` charges every copy at the same price, which is
what made copying lose (§6a). That was an approximation, not the mechanism: at decode
time the features below are all available, so the copy's error probability can be
estimated per position.

This stage fits `P(copy is wrong | depth, width, winner, runner-up, eof)` on **cal**
only, then on **test** reports:

  * a reliability table (predicted vs observed error rate by decile) -- the check that
    makes the estimate trustworthy rather than merely fitted;
  * the realised error rate at operating points (copy only when eps_i < tau), which is
    the "actual error rate" of a deployed copy channel;
  * the sealed-comparison number: bits/byte with the calibrated escape, against `gated`.

Reads paid row streams and the sealed losses only. No container access, no GPU.
"""

import json

import numpy as np

from ..window import put
from . import gate as sal_gate
from . import sal5

SEEDS = (5751, 5752)
TAUS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.5)
EPS_FLOOR = 1e-5  # a copy is never free: this is the floor a fitted model may claim


def features(role):
    """Decode-time features for every position, plus the copy decision and label."""
    hist, width, eof, used, exact, _census = sal5.telescope(role)
    t = np.asarray(sal5.targets(role)).astype(np.int64)
    ok = (width > 0) & exact
    win = hist.argmax(-1).astype(np.int64)
    win_count = np.take_along_axis(hist, win[..., None], -1).squeeze(-1).astype(np.float64)
    # runner-up count, without materialising a sorted copy of the whole histogram
    second = np.zeros_like(win_count)
    step = 16
    for i in range(0, hist.shape[0], step):
        block = np.partition(hist[i : i + step], -2, axis=-1)[..., -2]
        second[i : i + step] = block.astype(np.float64)
    copy = ok & (eof == 0) & (hist.max(-1) == width)
    x = np.stack(
        [
            np.log1p(used.astype(np.float64)),
            np.log1p(width.astype(np.float64)),
            np.log1p(win_count),
            np.log1p(second),
            (eof > 0).astype(np.float64),
        ],
        -1,
    ).reshape(-1, 5)
    label = (win != t).astype(np.float64).reshape(-1)  # 1 = the copy is WRONG
    return x, copy.reshape(-1), label, t.reshape(-1)


def fit(x, y, iters=60, l2=1e-3):
    """IRLS-free logistic fit: plain gradient steps, enough for 5 features."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    w = np.zeros(z.shape[1])
    b = 0.0
    n = len(z)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        g = z.T @ (p - y) / n + l2 * w
        gb = float((p - y).mean())
        w -= 0.5 * g
        b -= 0.5 * gb
    return dict(w=w, b=b, mu=mu, sd=sd)


def predict(model, x, floor=EPS_FLOOR):
    z = (x - model["mu"]) / model["sd"]
    p = 1.0 / (1.0 + np.exp(-(z @ model["w"] + model["b"])))
    return np.clip(p, floor, 1.0 - 1e-6)


def main():
    sal5.rebind()
    device = sal_gate.JOB.parent / "device"
    xc, cc, yc, _tc = features("cal")
    keep = cc  # fit on copy positions only: the question is about copies
    model = fit(xc[keep], yc[keep])
    del xc, cc, yc

    xt, ct, yt, _tt = features("test")
    eps = predict(model, xt)
    out = dict(
        features=["log1p(depth)", "log1p(width)", "log1p(winner_count)",
                  "log1p(runner_up_count)", "eof>0"],
        model={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in model.items()},
        eps_floor=EPS_FLOOR,
        copy_positions=int(ct.sum()),
        actual_error_rate=float(yt[ct].mean()),
        mean_predicted_error=float(eps[ct].mean()),
    )
    print("copy positions", int(ct.sum()), "actual error", round(float(yt[ct].mean()), 6),
          "mean predicted", round(float(eps[ct].mean()), 6), flush=True)

    # 1. reliability: does the estimate track reality?
    pred = eps[ct]
    wrong = yt[ct]
    order = np.argsort(pred)
    rel = []
    for chunk in np.array_split(order, 10):
        rel.append(dict(
            n=int(len(chunk)),
            predicted=float(pred[chunk].mean()),
            observed=float(wrong[chunk].mean()),
        ))
    out["reliability_deciles"] = rel
    for r in rel:
        print("reliability n=%6d predicted %.5f observed %.5f" % (r["n"], r["predicted"], r["observed"]), flush=True)

    # 2. operating points: copy only where the estimate is confident
    losses = np.load(device / "document-losses.npz")
    ops = {}
    for seed in SEEDS:
        g = losses[f"{seed}.gated"].astype(np.float64).reshape(-1)
        p_mix = np.power(2.0, -g)
        paired = np.isfinite(g)
        row = {}
        for tau in TAUS:
            take = ct & (eps <= tau)
            p = np.where(take, (1.0 - eps) * (1.0 - yt) + eps * p_mix, p_mix)
            bits = -np.log2(np.maximum(p, 1e-30))
            row[str(tau)] = dict(
                copies=int(take.sum()),
                realised_error=float(yt[take].mean()) if bool(take.any()) else None,
                bpb_paired=float(bits[paired].mean()),
                bpb_vs_gated=float(bits[paired].mean() - g[paired].mean()),
            )
        ops[str(seed)] = row
        print(seed, json.dumps({k: [v["copies"], None if v["realised_error"] is None else round(v["realised_error"], 5), round(v["bpb_paired"], 4)] for k, v in row.items()}), flush=True)
    out["operating_points"] = ops
    out["gated_bpb"] = {str(s): float(np.nanmean(losses[f"{s}.gated"])) for s in SEEDS}
    put(device / "copy-calibration.json", out)
    print("wrote", device / "copy-calibration.json", flush=True)


if __name__ == "__main__":
    main()

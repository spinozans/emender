"""SAL-5 depth ladder: support and argmax accuracy by spine depth, from the rows.

The central mechanism finding of SAL-5 is that a single deep consult answers an
*empty* index at most positions, and only a ladder with backoff reaches usable
support. Those numbers were measured on the consult row streams and are
recomputed here into a receipt so they can be cited.

Reads only `data/consult-{role}-d{d}.rows` (already-paid artefacts) plus the
role targets. No container access, no consultation, no GPU.

Boundary-inexact rows (flag bit 4) **abstain** here, per Amendment 2: they are
counted in `positions` and in `boundary_inexact`, and excluded from both
`support` and `argmax_acc`. This is why `sal3.pass_arrays` (which fails closed on
them) is not used.
"""

import json
import struct

import numpy as np

from ..window import put
from . import gate as sal_gate
from . import sal5

DEPTHS = (1024, 32, 16, 8, 4)
ROLES = ("cal", "test")


def scan(path, target):
    """Per-position (width, argmax, count, boundary_exact) from a v3 row stream."""
    buf = open(path, "rb").read()
    sal5.need(buf[:8] == b"XSACONS1", f"{path.name}: bad row magic")
    sal5.need(struct.unpack_from("<I", buf, 8)[0] == 3, f"{path.name}: row version")
    n = target.size
    width = np.zeros(n, np.int64)
    count = np.zeros(n, np.int64)
    argmax = np.full(n, -1, np.int64)
    exact = np.zeros(n, bool)
    p, got = 16, 0
    while p < len(buf) and got < n:
        nsym = struct.unpack_from("<I", buf, p)[0] & 0xFFFFFFFF
        flags = struct.unpack_from("<H", buf, p + 6)[0]
        w = struct.unpack_from("<Q", buf, p + 24)[0]
        q = p + 40
        best, best_i = -1, -1
        for _ in range(nsym):
            c = struct.unpack_from("<Q", buf, q + 1)[0]
            if c > best:
                best, best_i = c, buf[q]
            q += 9
        width[got] = w
        count[got] = best if best > 0 else 0
        argmax[got] = best_i
        exact[got] = not (flags & 16)
        got += 1
        p = q + 24
    sal5.need(got == n, f"{path.name}: {got} rows, expected {n}")
    sal5.need(p == len(buf), f"{path.name}: torn row file")
    return width, argmax, count, exact


def main():
    sal5.rebind()
    out = dict(
        depths=list(DEPTHS),
        roles={},
        note=(
            "For each depth d, `support` counts positions whose spine-of-d answer has "
            "width > 0; `argmax_acc` is the fraction of those positions where the "
            "highest-count continuation is the true target byte. Positions closer than "
            "d bytes to a document start have an empty depth-d class by the law's "
            "truncation convention (they are in `positions`, never in `support`), and "
            "boundary-inexact rows abstain (Amendment 2). A single deep consult is "
            "therefore empty at most positions; only a ladder with backoff reaches "
            "usable support."
        ),
    )
    for role in ROLES:
        t = np.asarray(sal5.targets(role)).reshape(-1)
        per = {}
        for d in DEPTHS:
            path = sal_gate.DATA / f"consult-{role}-d{d}.rows"
            sal5.need(path.exists(), f"missing {path.name}")
            width, argmax, count, exact = scan(path, t)
            sup = (width > 0) & exact
            acc = float((argmax[sup] == t[sup]).mean()) if bool(sup.any()) else None
            per[str(d)] = dict(
                positions=int(t.size),
                boundary_inexact=int((~exact).sum()),
                support=int(sup.sum()),
                support_frac=float(sup.mean()),
                argmax_acc=acc,
                mean_width=float(width[sup].mean()) if bool(sup.any()) else None,
            )
            print(role, d, json.dumps(per[str(d)]), flush=True)
        out["roles"][role] = per
    put(sal_gate.DATA / "ladder.json", out)
    print("wrote", sal_gate.DATA / "ladder.json", flush=True)


if __name__ == "__main__":
    main()

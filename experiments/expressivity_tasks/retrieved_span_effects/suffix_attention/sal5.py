"""SAL-5: replicate X43/C14 consultation at 100 GB (PROTOCOL-SAL5.md).

The mechanism under test is C14's, unchanged in kind: a consultation at EVERY
target position (the index's full next-byte distribution for that exact left
context, position-self-excluded), a gate fit on calibration only that mixes
host and consultation, and the exact singleton walk (deterministic support is
copied, empty support abstains).

Roles are fresh, in-container, document-disjoint from every SAL-3/SAL-4 role.

CLI
  reserve   draw fit/cal/test roles (no byte of any role is read)
  windows   declare the per-role window sets (one window per document)
  consult   serve the per-position consultation rows (cal, test)
  fit       train the hosts on the fit role (GPU)
  gate      fit the gate on cal, seal it (CPU)
  score     open test once, score every arm, bootstrap CI (GPU)
  smoke     CPU synthetic self-check of the arms and the gate
"""

import bisect
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..window import ROOT, get, need, put
from . import sal3

HERE = Path(__file__).resolve().parent
R5 = ROOT / "output/retrieved-span-effects/sal-5"
DATA5 = R5 / "data"
DEV5 = R5 / "device"
for d in (R5, DATA5, DEV5):
    d.mkdir(mode=0o700, parents=True, exist_ok=True)

N5 = {"fit": 512, "cal": 128, "test": 128}
SALT = "sal5-in-container-v1:"
SPINE = 1024  # the deepest consultation spine (C14's context budget)
# C14 consulted a DEPTH LADDER with backoff: when the deep context has no
# occurrence, a shorter one does. One deep pass alone is empty at 93 % of
# positions (measured on cal: support width > 0 at 6.88 %).
DEPTHS = (SPINE, 32, 16, 8, 4)
POSITIONS = 4096  # target positions per document
SEEDS5 = (5751, 5752)
CTX = 2048  # host causal context window (>= SPINE)
STRIDE = 1024
CAP5 = 3000


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def cpu():
    for k in ("CUDA_VISIBLE_DEVICES",):
        os.environ[k] = ""
    for k in ("GPU_LEASE_HELD", "PYTHONOPTIMIZE", "TRITON_INTERPRET"):
        os.environ.pop(k, None)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)


def qualified():
    """The campaign's public pre-access gate: seal registered, no access yet."""
    ref = (R5 / "qualified-ref").read_text().strip()
    q = get(HERE / "receipts/sal5-qualification.json")
    need(
        q["cpu_tests"] > 0
        and q["natural_memberships"] == q["natural_documents"] == 0
        and subprocess.check_output(
            ["git", "rev-parse", ref + "^"], cwd=ROOT, text=True
        ).strip()
        == q["registered"],
        "no clean public pre-access qualification",
    )
    return ref


# ---------------------------------------------------------------- roles


def reserve():
    """fit/cal/test, in-container, excluding every SAL-3/SAL-4 role."""
    cpu()
    ref = qualified()
    if DATA5.exists():
        extra = sorted(
            x.name
            for x in DATA5.iterdir()
            if x.name not in ("container-registry.jsonl", "container-registry.json")
        )
        need(not extra, f"data directory not empty from an earlier run: {extra}")
    reg = DATA5 / "container-registry.jsonl"
    if not reg.is_file():
        reg.write_text((sal3.DATA3 / "container-registry.jsonl").read_text())
        (DATA5 / "container-registry.json").write_text(
            (sal3.DATA3 / "container-registry.json").read_text()
        )
    r3 = get(sal3.DATA3 / "container-registry.json")
    need(sha(reg) == r3["registry_file_sha256"], "registry copy mismatch")

    used = set()
    for camp, path in (
        ("sal3", sal3.DATA3 / "rows.json"),
        ("sal4", ROOT / "output/retrieved-span-effects/sal-4/data/rows.json"),
    ):
        rows = get(path)
        for role, docs in rows["roles"].items():
            if camp == "sal4" and role not in ("fit", "probe"):
                continue
            for row in docs:
                used.add(row["sha256"])
    need(len(used) == 640 + 640, f"prior role count {len(used)}")

    from ...x49_live_trace_memory import panels

    by_hash = {}
    for ln in reg.read_text().splitlines():
        d = json.loads(ln)
        by_hash.setdefault(d["sha256"], d)
    eligible = []
    for hh, d in by_hash.items():
        if (
            d["length"] > POSITIONS + 1
            and hh not in used
            and {0: "calibration", 1: "final_test"}.get(int(hh, 16) % 100, "train")
            == "train"
        ):
            eligible.append((panels.digest((SALT + hh).encode("ascii")), d))
    eligible.sort(key=lambda x: x[0])
    total = sum(N5.values())
    need(len(eligible) >= total, "in-container supply exhausted")
    rows = [dict(r, start=0, split="train") for _, r in eligible[:total]]
    for row in rows:
        need(row["offset"] + row["length"] <= 100_000_000_000, "outside the container")
        # the last target position needs POSITIONS+1 bytes from the document
        need(
            row["length"] >= POSITIONS + 1,
            f"document too short for {POSITIONS} positions",
        )
    put(
        DATA5 / "rows.json",
        dict(
            qualified=ref,
            source=get(sal3.DATA3 / "rows.json")["source"],
            sal3=sha(sal3.DATA3 / "rows.json"),
            sal4=sha(ROOT / "output/retrieved-span-effects/sal-4/data/rows.json"),
            excluded=sorted(used)[:1] and len(used),
            sub=panels.fingerprint(sorted(used)),
            salt=SALT,
            roles_amendment="in-container-exclude-source",
            roles=dict(
                fit=rows[: N5["fit"]],
                cal=rows[N5["fit"] : N5["fit"] + N5["cal"]],
                test=rows[N5["fit"] + N5["cal"] :],
            ),
        ),
    )
    put(
        DATA5 / "reservation.json",
        dict(rows_sha=sha(DATA5 / "rows.json"), qualified=ref, sizes=N5),
    )
    print(
        f"SAL-5 roles reserved: fit {N5['fit']} cal {N5['cal']} test {N5['test']}; "
        f"supply remaining {len(eligible) - total}",
        flush=True,
    )


def _load(role):
    r = get(DATA5 / "rows.json")
    need(len(r["roles"][role]) == N5[role], "role rows")
    return r["roles"][role]


def doc_bytes(row, n):
    """The document's first n bytes from the pinned corpus text."""
    with open(sal3.CORPUS, "rb", buffering=0) as f:
        buf = os.pread(f.fileno(), n, row["offset"])
    need(len(buf) == n, "short read from the corpus")
    return buf


def windows(role, path=None, d=SPINE):
    """One declared window per document: positions 1..POSITIONS, spine d."""
    _, starts = sal3.doc_starts()
    path = Path(path or DEV5 / f"windows-{role}-d{d}.jsonl")
    lines = []
    for row in _load(role):
        i = bisect.bisect_left(starts, row["offset"])
        need(
            i < len(starts)
            and int(starts[i]) == row["offset"]
            and row["offset"] + row["length"] <= 100_000_000_000,
            f"role document {row['offset']} not a container document",
        )
        lines.append(
            json.dumps(
                dict(
                    doc=int(i),
                    base=row["offset"],
                    start=1,
                    len=POSITIONS,
                    left=d,
                )
            )
        )
    path.write_text("\n".join(lines) + "\n")
    for row, ln in zip(_load(role), lines):
        need(get(sal3.DATA3 / "rows.json")["source"], "source receipt")
        d = doc_bytes(row, POSITIONS + 1)
        need(len(d) == POSITIONS + 1, "document bytes")
    return path


def consult_pass(role, d, tag, windows, out, jobs=96, exclude=True):
    """One consult pass at spine depth d (--left is a FLAG, not a field)."""
    out = str(out)
    windows = str(windows)
    need(not Path(out).exists(), "consult output already exists")
    args = [
        str(sal3.XSA),
        "consult",
        "--container",
        str(sal3.CONTAINER),
        "--corpus",
        str(sal3.CORPUS),
        "--windows",
        windows,
        "--output",
        out,
        "--left",
        str(d),
        "--rss-gb",
        "8",
        "-j",
        str(jobs),
    ]
    if exclude:
        args.append("--exclude-source")
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    need(p.returncode == 0, f"consult {tag} d={d} failed: {p.stdout[-800:]}")
    jtext = Path(out + ".journal").read_text()
    open_line = [ln for ln in jtext.splitlines() if ln.startswith("CONSULT_OPEN")]
    need(len(open_line) == 1, "missing CONSULT_OPEN")
    need(
        ("exclude_source=1" in open_line[0]) == exclude,
        "position-self exclusion state mismatch in the journal",
    )
    need(
        f"left_default={d}" in open_line[0],
        f"spine depth not honoured in the journal: {open_line[0][:200]}",
    )
    done = [ln for ln in jtext.splitlines() if "CONSULT_DONE" in ln]
    need(len(done) == 1, "missing CONSULT_DONE")
    return dict(kv.split("=", 1) for kv in done[0].split()[1:] if "=" in kv)


def consult(role, d=SPINE, jobs=96):
    """The per-position consultation pass (every byte, position-self-excluded)."""
    w = DEV5 / f"windows-{role}-d{d}.jsonl"
    if not w.exists():
        windows(role, w, d=d)
    out = DATA5 / f"consult-{role}-d{d}.rows"
    if out.exists():
        r = get(DATA5 / f"consult-{role}-d{d}.json")
        need(r["rows_sha"] == sha(out), "sealed consult rows mismatch")
        return out
    facts = consult_pass(role, d, f"sal5-{role}-d{d}", w, out, jobs=jobs)
    put(
        DATA5 / f"consult-{role}-d{d}.json",
        dict(
            rows_sha=sha(out),
            windows_sha=sha(w),
            facts=facts,
            spine=d,
            positions=POSITIONS,
            exclude_source=True,
            binary_sha256=sal3.XSA_SHA_FULL,
        ),
    )
    print(f"consult {role}: {facts.get('rows')} rows", flush=True)
    return out


# ------------------------------------------------------------ host model


class Host(nn.Module):
    """Causal byte transformer: 128 wide, 4 pre-norm blocks, learned positions."""

    def __init__(self, seed, dim=128, layers=4, heads=4):
        super().__init__()
        torch.manual_seed(seed)
        self.dim = dim
        self.pos = nn.Parameter(0.02 * torch.randn(CTX, dim))
        self.embed = nn.Embedding(256, dim)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    dict(
                        n1=nn.LayerNorm(dim),
                        att=nn.MultiheadAttention(dim, heads, batch_first=True),
                        n2=nn.LayerNorm(dim),
                        mlp=nn.Sequential(
                            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
                        ),
                    )
                )
                for _ in range(layers)
            ]
        )
        self.nf = nn.LayerNorm(dim)
        self.lm = nn.Linear(dim, 256)

    def logprobs(self, x):
        """(B, T) byte ids -> (B, T, 256) log-softmax of the NEXT byte."""
        T = x.shape[1]
        h = self.embed(x) + self.pos[:T]
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        for b in self.blocks:
            z = b["n1"](h)
            a, _ = b["att"](z, z, z, attn_mask=mask, need_weights=False)
            h = h + a
            h = h + b["mlp"](b["n2"](h))
        return F.log_softmax(self.lm(self.nf(h)), dim=-1)


def _dense_windows(role):
    """(input ids, target ids, position) triples with full causal context."""
    out = []
    for di, row in enumerate(_load(role)):
        b = np.frombuffer(doc_bytes(row, POSITIONS + 1), np.uint8).astype(np.int64)
        for a in range(0, POSITIONS, STRIDE):
            lo = max(0, a - (CTX - STRIDE))
            hi = a + STRIDE
            x = b[lo:hi]
            if len(x) < 2:
                continue
            out.append((x[:-1], x[1:], di, a + 1, len(x) - 1))
    return out


def train_host(seed, steps=2048, batch=8, lr=3e-4):
    """Train on the fit role only; identical order for every seed."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    net = Host(seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    wins = _dense_windows("fit")
    need(len(wins) > batch, "not enough fit windows")
    order = np.random.default_rng(seed).permutation(len(wins))
    tic, k = 0, 0
    for _ in range(steps):
        pick = [wins[order[(tic + i) % len(order)]] for i in range(batch)]
        tic += batch
        L = min(len(p[0]) for p in pick)
        x = torch.as_tensor(np.stack([p[0][-L:] for p in pick]), device=dev)
        y = torch.as_tensor(np.stack([p[1][-L:] for p in pick]), device=dev)
        lp = net.logprobs(x)
        loss = F.nll_loss(lp.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        k += 1
        if k % 512 == 0:
            print(f"seed {seed} step {k} loss {float(loss):.4f}", flush=True)
    return net


def _eval_windows(role):
    """(inputs, targets, doc, first recorded position, count) per chunk.

    For chunk a the model reads up to CTX bytes ending at a+STRIDE and its
    LAST `count` outputs are the positions a+1 .. a+count, each with the full
    causal context the geometry declares.
    """
    out = []
    for di, row in enumerate(_load(role)):
        b = np.frombuffer(doc_bytes(row, POSITIONS + 1), np.uint8).astype(np.int64)
        for a in range(0, POSITIONS, STRIDE):
            lo = max(0, a - (CTX - STRIDE))
            hi = min(POSITIONS + 1, a + STRIDE + 1)
            inp = b[lo : hi - 1]
            tgt = b[lo + 1 : hi]
            n = hi - 1 - a
            need(len(inp) == len(tgt) and n > 0, "eval window geometry")
            out.append((inp, tgt, di, a + 1, n))
    return out


def host_logprobs(net, role, dev, chunk=4):
    """Per-position model log-probs, aligned to (doc, position 1..POSITIONS)."""
    net.eval()
    n = N5[role]
    out = np.full((n, POSITIONS, 256), np.nan, np.float32)
    done = np.zeros((n, POSITIONS), bool)
    batch = []

    def flush(batch):
        L = max(len(z[0]) for z in batch)
        xb = np.zeros((len(batch), L), np.int64)
        for j, z in enumerate(batch):
            xb[j, L - len(z[0]) :] = z[0]
        x = torch.as_tensor(xb, device=dev)
        lp = net.logprobs(x).cpu().numpy()
        for j, z in enumerate(batch):
            _, _, di, first, m = z
            sl = lp[j, L - m : L]
            out[di, first - 1 : first - 1 + m] = sl
            done[di, first - 1 : first - 1 + m] = True

    with torch.no_grad():
        for z in _eval_windows(role):
            batch.append(z)
            if len(batch) == chunk:
                flush(batch)
                batch = []
        if batch:
            flush(batch)
    need(bool(done.all()), "host log-probs incomplete")
    return out


def telescope(role):
    """C14's backoff: per position, the DEEPEST ladder depth with support.

    A position whose deepest spine has no occurrence falls back to the next
    shorter one, and only abstains when the whole ladder is empty. Returns
    (hist, width, eof, depth_used, exact, per_depth_support).
    """
    n = N5[role]
    hist = np.zeros((n, POSITIONS, 256), np.float32)
    width = np.zeros((n, POSITIONS), np.int64)
    eof = np.zeros((n, POSITIONS), np.int64)
    used = np.zeros((n, POSITIONS), np.int64)
    exact = np.zeros((n, POSITIONS), bool)
    census = {}
    for d in DEPTHS:
        h, w, e, _c, ex = consult_arrays(role, d)
        census[str(d)] = dict(support=int((w > 0).sum()))
        take = (w > 0) & (width == 0) & ex
        hist[take] = h[take]
        width[take] = w[take]
        eof[take] = e[take]
        used[take] = d
        exact[take] = True
    need(
        census[str(DEPTHS[0])]["support"] > 0,
        "the deepest spine answers nothing at all",
    )
    return hist, width, eof, used, exact, census


# ------------------------------------------------------- consultation arm


def consult_arrays(role, d=SPINE):
    """(hist, width, eof, ctxlen, exact) per (doc, position), row order."""
    rows = sal3.read_rows(DATA5 / f"consult-{role}-d{d}.rows")
    n = N5[role]
    need(len(rows) == n * POSITIONS, f"consult rows {len(rows)}")
    hist = np.zeros((n, POSITIONS, 256), np.float32)
    width = np.zeros((n, POSITIONS), np.int64)
    eof = np.zeros((n, POSITIONS), np.int64)
    ctx = np.zeros((n, POSITIONS), np.int64)
    flags = np.zeros((n, POSITIONS), np.int64)
    for i, r in enumerate(rows):
        d, p = divmod(i, POSITIONS)
        hist[d, p] = r["hist"]
        width[d, p] = r["width"]
        eof[d, p] = r["eof"]
        ctx[d, p] = r["ctxlen"]
        flags[d, p] = r["flags"]
    # fail closed: a boundary-UNAWARE (bit 4) answer is never used. Those
    # positions abstain from consultation; the host still answers them.
    exact = (flags & 16) == 0
    return hist, width, eof, ctx, exact


def consult_logprobs(hist, width, eof, exact=None):
    """p_consult over bytes; END mass is (counts + eof) normalised."""
    den = hist.sum(-1) + eof
    out = np.full(hist.shape, np.nan, np.float32)
    ok = (width > 0) & (den > 0)
    if exact is not None:
        ok = ok & exact
    out[ok] = np.log(np.maximum(hist[ok], 1e-12) / den[ok][:, None])
    return out, ok


def targets(role):
    """The target byte at each position (1..POSITIONS) per document."""
    n = N5[role]
    t = np.zeros((n, POSITIONS), np.int64)
    for di, row in enumerate(_load(role)):
        b = np.frombuffer(doc_bytes(row, POSITIONS + 1), np.uint8)
        t[di] = b[1 : POSITIONS + 1]
    return t


# --------------------------------------------------------------- the gate


def gate_features(hist, width, eof, ctx):
    conf = np.zeros(width.shape, np.float32)
    ok = width > 0
    conf[ok] = hist[ok].max(-1) / np.maximum(hist[ok].sum(-1), 1)
    return np.stack(
        [conf, np.log1p(ctx).astype(np.float32), np.log1p(width).astype(np.float32)],
        -1,
    )


def fit_gate(seed, feats, host_lp, cons_lp, ok, t, steps=600, lr=0.05):
    """Logistic gate on CALIBRATION only, minimising the cal mixture NLL.

    Standardised features, Adam on four parameters, and an explicit finite
    guard: a non-finite objective falls back to the grid optimum rather than
    sealing a NaN weight.
    """
    m = np.take_along_axis(host_lp, t[..., None], -1).squeeze(-1)
    c = np.take_along_axis(cons_lp, t[..., None], -1).squeeze(-1)
    sel = ok & np.isfinite(m) & np.isfinite(c)
    need(sel.sum() > 1000, "too few calibration positions with support")
    X = feats[sel]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    mt = torch.as_tensor(m[sel], dtype=torch.float32)
    ct = torch.as_tensor(c[sel], dtype=torch.float32)

    def objective(w, b):
        # clamp: in float32 sigmoid saturates at exactly 1.0, where log1p(-lam)
        # has an infinite derivative and the fit NaNs out
        lam = torch.clamp(torch.sigmoid(Xn @ w + b), 1e-6, 1 - 1e-6)
        mix = torch.logaddexp(mt + torch.log1p(-lam), ct + torch.log(lam))
        return -mix.mean()

    w = torch.zeros(3, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    with torch.no_grad():
        best = (float(objective(w, b)), np.zeros(3), 0.0)
    for _ in range(steps):
        opt.zero_grad()
        loss = objective(w, b)
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
        if float(loss.detach()) < best[0]:
            best = (float(loss), w.detach().numpy().copy(), float(b.detach()))
    need(np.isfinite(best[1]).all() and np.isfinite(best[2]), "gate fit not finite")
    return dict(w=best[1], b=best[2], mu=mu, sd=sd, cal_nll=best[0])


def gate_lam(g, feats):
    x = (feats.reshape(-1, 3) - g["mu"]) / g["sd"]
    lam = 1.0 / (1.0 + np.exp(-(x @ g["w"] + g["b"])))
    return lam.reshape(feats.shape[:-1])


# --------------------------------------------------------------- scoring


def _bits(lp, t):
    v = np.take_along_axis(lp, t[..., None], -1).squeeze(-1)
    return -v / np.log(2.0)


def arms_for(host_lp, hist, width, eof, ctx, t, g=None, exact=None):
    """Every arm's per-position bits; NaN where an arm abstains."""
    cons_lp, ok = consult_logprobs(hist, width, eof, exact)
    out = dict(dense=_bits(host_lp, t))
    out["consult"] = np.where(ok, _bits(cons_lp, t), np.nan)
    if g is not None:
        lam = gate_lam(g, gate_features(hist, width, eof, ctx))
        lam = np.where(ok, lam, 0.0)  # abstain: the host wins outright
        m = np.take_along_axis(host_lp, t[..., None], -1).squeeze(-1)
        c = np.take_along_axis(cons_lp, t[..., None], -1).squeeze(-1)
        mix = np.logaddexp(m + np.log1p(-lam), c + np.log(lam + 1e-12))
        out["gated"] = -mix / np.log(2.0)
        singleton = ok & (width > 0) & (eof == 0) & (hist.max(-1) == width)
        out["gated_x"] = np.where(singleton, 0.0, out["gated"])
    return out, ok


def strata(hist, width, eof, ok):
    counts = hist.sum(-1)
    return dict(
        total=np.ones(width.shape, bool),
        singleton=ok & (width > 0) & (eof == 0) & (hist.max(-1) == width),
        fork=ok & (width > 1),
        empty=width == 0,
        zero_target=ok & (counts > 0) & (hist.max(-1) == 0),
    )


def boot_ci(per_doc, n=1000, seed=11):
    """Paired bootstrap over documents: mean delta and its 95% interval."""
    rng = np.random.default_rng(seed)
    d = per_doc[~np.isnan(per_doc)]
    need(len(d) > 10, "too few documents for a bootstrap")
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return dict(
        mean=float(d.mean()),
        ci=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        n=int(len(d)),
    )


def smoke():
    """CPU self-check: the arms, the gate and the strata on synthetic rows."""
    cpu()
    rng = np.random.default_rng(5)
    n, P = 3, 8
    hist = np.zeros((n, P, 256), np.float32)
    width = np.zeros((n, P), np.int64)
    eof = np.zeros((n, P), np.int64)
    for d in range(n):
        for p in range(P):
            hist[d, p, rng.integers(0, 256)] = rng.integers(1, 40)
            if p % 3:
                hist[d, p, rng.integers(0, 256)] = rng.integers(1, 9)
            width[d, p] = int(hist[d, p].sum())
    ctx = np.full((n, P), 1024, np.int64)
    lp_c, ok = consult_logprobs(hist, width, eof)
    need(ok.all(), "consult log-probs not defined")
    need(
        np.allclose(np.exp(lp_c).sum(-1)[ok], 1.0, atol=1e-5),
        "consult distribution does not normalise",
    )
    host = np.log(np.full((n, P, 256), 1 / 256, np.float32))
    t = rng.integers(0, 256, (n, P))
    g = dict(w=np.zeros(3), b=-2.0, mu=np.zeros(3), sd=np.ones(3))
    a, _ = arms_for(host, hist, width, eof, ctx, t, g)
    need(np.isfinite(a["gated"]).all(), "gated bits not finite")
    st = strata(hist, width, eof, ok)
    need(st["singleton"].sum() >= 1, "no singleton stratum in the fixture")
    need(
        (a["gated_x"][st["singleton"]] == 0.0).all(),
        "the exact walk does not copy the deterministic byte",
    )
    lam0 = gate_lam(
        dict(w=np.zeros(3), b=-2.0, mu=np.zeros(3), sd=np.ones(3)),
        np.zeros((2, 1, 3)),
    )
    need(np.allclose(lam0, 1 / (1 + np.exp(2.0))), "gate at zero weights")
    feats = gate_features(hist, width, eof, ctx)
    need(np.isfinite(feats).all() and feats[..., 0].max() <= 1.0, "gate features")
    ci = boot_ci(np.linspace(-0.1, 0.1, 40))
    need(ci["ci"][0] < ci["mean"] < ci["ci"][1], "bootstrap interval")
    print("SAL-5 smoke PASS")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else None
    if which == "smoke":
        return smoke()
    if which == "reserve":
        return reserve()
    if which == "windows":
        for role in ("cal", "test"):
            print(sha(windows(role)))
        return None
    if which == "consult":
        for role in ("cal", "test"):
            consult(role)
        return None
    if which == "prepare":
        return prepare()
    if which in ("spawn", "prelease", "check", "watch"):
        return _gate_cli(sys.argv[1:])
    raise ValueError(f"unknown action {which}")


# ------------------------------------------------------- campaign plumbing


def rebind():
    from . import gate as sal_gate

    sal_gate.N = N5
    sal_gate.DATA = DATA5
    sal_gate.JOB = DEV5
    sal_gate.BASE = R5
    sal_gate.CAMPAIGN_CAP = CAP5
    sal_gate.ARMS = ARMS5
    sal_gate.READY_KEYS = ("rows",)
    sal_gate.qualified = qualified
    sal_gate.CAMPAIGN_END = int(__import__("time").time()) + 99 * 365 * 86400
    return sal_gate


ARMS5 = ("dense", "consult", "gated", "gated_x")
CONTRASTS5 = (("gated", "dense"), ("gated_x", "dense"), ("consult", "dense"))


def prepare():
    """Seal the reserved roles and the ready marker the gate admission uses."""
    cpu()
    qualified()
    r = get(DATA5 / "rows.json")
    need(
        get(DATA5 / "reservation.json")["rows_sha"] == sha(DATA5 / "rows.json"),
        "unsealed reservation",
    )
    need(len(r["roles"]["fit"]) == N5["fit"], "fit rows")
    put(
        DATA5 / "ready.json",
        dict(rows=sha(DATA5 / "rows.json")),
    )
    print("SAL-5 ready; consult the cal and test roles.", flush=True)


def zstd_price(blob):
    """zstd-3 plain and zstd-3 with the 100 GB raw-archive dictionary."""
    import subprocess as sp

    plain = sp.run(
        ["zstd", "-3", "-c", "-q"], input=blob, capture_output=True, check=True
    ).stdout
    full = True
    try:
        # sal3.dict_bytes() returns a *provider*; the bytes are behind a call.
        db = sal3.dict_bytes()()
        if not isinstance(db, (bytes, bytearray, memoryview)):
            raise TypeError(f"dictionary provider returned {type(db).__name__}")
        db = bytes(db)
    except Exception as exc:  # noqa: BLE001 - the fallback is labelled
        print("dictionary load failed:", exc, flush=True)
        db, full = None, False
    dicted = None
    if full:
        dicted = sp.run(
            ["zstd", "-3", "-D", db, "-c", "-q"],
            input=blob,
            capture_output=True,
            check=True,
        ).stdout
    n = len(blob)
    return dict(
        plain=dict(frame_bytes=len(plain), bpb=8.0 * len(plain) / n),
        shared_raw_archive=(
            dict(frame_bytes=len(dicted), bpb=8.0 * len(dicted) / n) if dicted else None
        ),
        dictionary_attempt_bytes=100_000_000_000,
        dictionary_full_attempt_succeeded=full,
        bytes=n,
    )


def quality(losses, st, seeds):
    """Per-arm bpb, per-seed contrasts, document bootstrap CIs and strata."""
    out = dict(bpb={}, per_seed={}, contrasts={}, strata={}, primary_positive=False)
    for arm in ARMS5:
        per_seed = {}
        for s in seeds:
            v = losses[f"{s}.{arm}"]
            per_seed[str(s)] = float(np.nanmean(v))
        out["per_seed"][arm] = per_seed
        out["bpb"][arm] = float(np.mean(list(per_seed.values())))
    for a, b in CONTRASTS5:
        deltas, seeds_ok = [], []
        for s in seeds:
            # gain = loss(baseline) - loss(arm): positive means `a` beats `b`.
            # Matches SAL-4's published convention (content-local = +0.00768).
            d = losses[f"{s}.{b}"] - losses[f"{s}.{a}"]
            seeds_ok.append(float(np.nanmean(d)))
            deltas.append(d)
        per_doc = np.nanmean(np.stack(deltas), 0)
        out["contrasts"][f"{a}:{b}"] = dict(
            gain=float(np.mean(seeds_ok)),
            seeds=seeds_ok,
            doc=boot_ci(per_doc.reshape(-1)),
        )
    g = out["contrasts"]["gated_x:dense"]
    ci = g["doc"]["ci"]
    agree = len(set(np.sign(g["seeds"]))) == 1
    # Registered rule (PROTOCOL-SAL5.md): the decision is taken on
    # `gated_x - dense` over test, per seed, paired bootstrap over documents.
    # gain = dense - gated_x, so positive means gated_x needs fewer bits.
    out["primary_positive"] = bool(ci[0] > 0 and agree)
    out["decision"] = (
        "REPLICATED"
        if (ci[0] > 0 and agree and g["gain"] >= 0.05)
        else "WEAK"
        if (ci[0] > 0 and agree)
        else "NOT REPLICATED"
    )
    for k, m in st.items():
        out["strata"][k] = dict(
            positions=int(m.sum()),
            bpb={
                arm: float(np.nanmean(losses[f"{seeds[0]}.{arm}"][m])) for arm in ARMS5
            },
        )
    return out


def _gate_cli(argv):
    g = rebind()
    action, args = argv[0], argv[1:]
    os.umask(0o077)
    if action == "spawn":
        g.spawn(args[0], int(args[1]), args[2], args[3:] or None)
    elif action == "prelease":
        cap, deadline = g.prelease(args[0], args[1], args[2])
        print(cap, deadline)
    elif action == "check":
        print(g.admission(args[0], int(args[1])))
    elif action == "watch":
        g.observe()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()

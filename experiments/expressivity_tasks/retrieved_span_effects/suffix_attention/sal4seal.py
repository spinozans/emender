"""SAL-4 seal stage: complete the terminal receipt from sealed artifacts.

The probe was opened and scored exactly once (stage run6); its per-document
losses are sealed in document-losses.npz. This stage performs NO model
forward passes and NO second evaluation: it re-derives the report from the
sealed losses, re-loads the already-bound count tables for the setup
accounting, recomputes the descriptive zstd frames (the registered
full-100 GB raw-dictionary attempt with its labeled fallback), and writes
the terminal complete.json plus this stage's completion marker.
"""

import os

import numpy as np
import torch

from ..window import ROOT, descendant, fields, get, need, put
from . import sal4
from .model import SalLM, SalPack
from .run import BATCH, frames, summarize
from . import run as sal_run
from . import gate as sal_gate
from . import settings as sal_settings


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
    return owner


def main():
    sal4.rebind()
    JOB = sal_gate.JOB
    DATA = sal_gate.DATA
    lease_identity()
    a = get(JOB / "admission.json")
    stage = a["stage"]
    arms = tuple(a.get("arms", sal_gate.ARMS))
    units = 0

    def tick(label):
        nonlocal units
        units += 1
        put(
            JOB / f"progress-{stage}.json",
            dict(units=units, pid=os.getpid(), label=label),
        )

    tick("seal stage start")
    need(
        (JOB / "frozen.json").exists()
        and get(JOB / "freeze-ack.json")["frozen_sha"] == sha(JOB / "frozen.json"),
        "missing witnessed freeze",
    )
    frozen = get(JOB / "frozen.json")
    npz = JOB / "document-losses.npz"
    need(npz.exists(), "missing sealed document losses")
    losses = {}
    with np.load(npz, allow_pickle=False) as f:
        need(
            set(f.files) == set(frozen["fits"]),
            "sealed losses do not match the frozen fits",
        )
        for k in f.files:
            losses[k] = f[k]
    quality = summarize(losses, arms)
    tick("quality re-derived from sealed losses")

    c = get(DATA / "container.json")
    need(c.get("bound") is True, "unbound external archive receipt")
    pack = SalPack(
        None,
        SalLM(sal_run.SEEDS[0]),
        batch=BATCH,
        bank=False,
        rows=int(c["rows"]),
    )
    # the SAL-4 576-layout loader, rebound onto the run module by sal4.rebind
    _, fit_batches, fit_setup = sal_run.bind_all(pack, "fit", True)
    x, probe_batches, probe_setup = sal_run.bind_all(pack, "probe", False)
    need(
        fit_setup["batches"] == 2048
        and fit_setup["real_targets"] == sal_gate.N["fit"] * 4096
        and probe_setup["real_targets"] == sal_gate.N["probe"] * 4096,
        "bound role accounting mismatch",
    )
    tick("bound count tables reloaded under receipts")

    # the registered full-100 GB raw-dictionary attempt, falling back to the
    # first 4 GiB on any failure, labeled in the receipt
    provider = sal_run.DICT_BYTES
    raw = provider() if callable(provider) else provider
    need(isinstance(raw, (bytes, bytearray)) and len(raw) > 0, "no dictionary bytes")
    full_attempt = len(raw) == 100_000_000_000
    zstd_price = frames(x, None, dict_bytes=bytes(raw))
    del raw
    tick("descriptive frames recomputed from the extracted arrays")

    fits = {k: get(JOB / (k + ".json")) for k in frozen["fits"]}
    complete = dict(
        qualified=a["qualified"],
        stage=stage,
        resumed_from=(
            "stage run: fits frozen and witnessed, probe opened, bound and "
            "scored exactly once; the stage died in the zstd baseline on a "
            "dictionary-provider contract bug and the terminal receipt is "
            "sealed here with no second evaluation"
        ),
        units=units,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        fit_setup=fit_setup,
        probe_setup=probe_setup,
        roles_amendment="in-container-exclude-source",
        archive=dict(
            documents=16_119_767,
            rows=int(c["rows"]),
            container_sha256=c["container_sha256"],
            text_bytes=100_000_000_000,
        ),
        slot_bytes_per_subwindow=512,
        frozen_sha=sha(JOB / "frozen.json"),
        rows_sha=sha(DATA / "rows.json"),
        data_sha={k: sha(DATA / (k + ".npy")) for k in sal_gate.N},
        scores_sha=sha(npz),
        fits=fits,
        quality=quality,
    )
    complete["zstd"] = dict(
        frames=zstd_price,
        dictionary_attempt_bytes=100_000_000_000,
        dictionary_full_attempt_succeeded=full_attempt,
        fallback_bytes=0 if full_attempt else 4 << 30,
    )
    put(JOB / "complete.json", complete)
    put(
        JOB / f"meter-{stage}.json",
        dict(complete_sha=sha(JOB / "complete.json"), units=units, stage=stage),
    )
    tick("terminal receipt sealed")
    print("SEALED", sha(JOB / "complete.json"), flush=True)


def sha(p):
    return sal_settings.sha(p)


if __name__ == "__main__":
    main()

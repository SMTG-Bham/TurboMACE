"""What a PLUMED bias costs a classical MD run end to end (#853, #851).

Each structure is a periodic water box (``--molecules`` waters at about 1 g/cm^3) run with ``MD`` at fixed cell
(NVT, Langevin). The per-step time is the difference between a long and a short ``run`` of the same configuration
divided by the extra steps, after a discarded warm-up run, so setup (PLUMED's contexts, graph capture) is left
out. The variants:

* ``none``: no bias, with the driver's default speculation (several steps per host sync on CUDA);
* ``eager``: no bias, one host sync per step (``TM_MD_SYNC=1``): what a host bias forces, without the bias;
* ``device``: :class:`turbomace.constraints.Hookean` on the first O-H distance (a restraint on the device; any
  constraint also takes one sync per step);
* ``native``: the same harmonic O-H restraint using the packed device CV with graph replay;
* ``plumed``: ``MD.run(bias=PlumedBias(...))`` with DISTANCE + RESTRAINT on the same O-H distance, no output;
* ``plumed-cpp``: the same PLUMED input through the optional C++ host interface (opt-in);
* ``print``: ``plumed`` plus a PRINT of the distance and the bias at every step;
* ``metad``: ``plumed`` plus a direct well-tempered METAD on the distance (PACE=10);
* ``history``: the same METAD continued from 10,000 hills, summed directly at every step (opt-in);
* ``energy``: a passthrough input whose restraint acts on the potential energy (``ENERGY``), which scales the model's
  forces by 1.01, so PLUMED has to wait for them (opt-in).

``--ensemble npt`` adds a barostat (stochastic cell rescaling), which also reads the bias's virial. PLUMED runs on one
thread (``PLUMED_NUM_THREADS=1``).

    python -m bench.plumed_md --model MACE-OFF23_small.tmace --device cuda --structures 1 8 32 \\
        --output bench/results/plumed-md.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

VARIANTS = ("none", "eager", "device", "native", "plumed", "print", "metad")
OPT_IN = ("plumed-cpp", "history", "energy")
AT, KAPPA, T, DT = 0.96, 20.0, 300.0, 0.5
HILLS = 10_000


def _input(d, variant):
    text = f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2\nr: RESTRAINT ARG=d AT={AT} KAPPA={KAPPA}\n"
    if variant == "print":
        text += f"PRINT ARG=d,r.bias STRIDE=1 FILE={d}/COLVAR\n"
    if variant in ("metad", "history"):
        text += f"m: METAD ARG=d SIGMA=0.02 HEIGHT=0.005 PACE=10 BIASFACTOR=8 TEMP={T} FILE={d}/HILLS\n"
    if variant == "energy":
        text = "UNITS LENGTH=A ENERGY=eV TIME=fs\ne: ENERGY\nr: RESTRAINT ARG=e AT=0 KAPPA=0 SLOPE=0.01\n"
    d.mkdir(parents=True, exist_ok=True)
    if variant == "history":
        text = "RESTART\n" + text
        # hills this low leave the dynamics alone
        rows = "".join(f"{10 * i} {AT + 0.05 * math.sin(i):.6f} 0.02 1e-6 8\n" for i in range(1, HILLS + 1))
        (d / "HILLS").write_text("#! FIELDS time d sigma_d height biasf\n#! SET multivariate false\n"
                                 "#! SET kerneltype gaussian\n" + rows)
    p = d / "plumed.dat"
    p.write_text(text)
    return p


def _run(tm, structures, variant, steps, root, ensemble="nvt"):
    from turbomace.constraints import Hookean
    from turbomace.md import MD, NPT, NVT, CRescale, Langevin
    from turbomace.pimd import PlumedBias

    barostat = CRescale(pressure=0.0, compressibility=0.46, tau=1000)  # water, per GPa
    kw = dict(ensemble=NVT(Langevin(0.01)) if ensemble == "nvt" else NPT(Langevin(0.01), barostat),
              timestep=DT, log_interval=max(steps, 1), seed=1)
    run = dict(steps=steps, temperature=T)
    if variant == "device":
        kw["constraints"] = Hookean(0, 1, k=KAPPA, rt=AT)
    elif variant == "native":
        from turbomace.cv import Distance
        from turbomace.md import NativeBias, Restraint

        run["bias"] = NativeBias(Restraint(Distance(0, 1), AT, KAPPA))
    elif variant not in ("none", "eager"):
        run["bias"] = PlumedBias(
            [_input(root / f"s{i}", variant) for i in range(len(structures))],
            backend="native" if variant == "plumed-cpp" else "python",
            policy="passthrough" if variant in ("history", "energy") else "managed",
        )
    t0 = time.perf_counter()
    MD(tm, **kw).run(structures, **run)
    return time.perf_counter() - t0


def measure(tm, structures, variant, steps, short, repeats, ensemble="nvt"):
    import torch

    os.environ["TM_MD_SYNC"] = "1" if variant == "eager" else os.environ.get("_BENCH_SYNC", "")
    if not os.environ["TM_MD_SYNC"]:
        del os.environ["TM_MD_SYNC"]
    per_step = []
    with tempfile.TemporaryDirectory() as tmp:  # warm-up (kernel compilation, first allocations), discarded
        _run(tm, structures, variant, short, Path(tmp), ensemble)
    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as tmp:
            t_short = _run(tm, structures, variant, short, Path(tmp) / "a", ensemble)
            t_long = _run(tm, structures, variant, steps, Path(tmp) / "b", ensemble)
        per_step.append((t_long - t_short) / (steps - short))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return statistics.median(per_step), (min(per_step), max(per_step))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="compiled .tmace program or trusted local .model checkpoint")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--device", nargs="+", default=["cpu"], choices=["cpu", "cuda"])
    p.add_argument("--structures", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--molecules", type=int, default=32)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=(*VARIANTS, *OPT_IN))
    p.add_argument("--ensemble", default="nvt", choices=["nvt", "npt"])
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--short", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output")
    a = p.parse_args(argv)
    os.environ["PLUMED_NUM_THREADS"] = "1"
    if "TM_MD_SYNC" in os.environ:
        os.environ["_BENCH_SYNC"] = os.environ["TM_MD_SYNC"]
    import torch

    from bench.pimd import water_box
    from turbomace import load

    meta = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or
            platform.machine(), "threads": torch.get_num_threads(), "model": os.path.basename(a.model),
            "precision": a.precision, "molecules": a.molecules, "steps": [a.short, a.steps], "ensemble": a.ensemble,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    try:
        from turbomace.pimd.plumed import _binding_version

        meta["plumed_binding"] = _binding_version()
    except Exception:  # noqa: BLE001 - only recorded
        pass
    model = a.model
    if Path(model).suffix == ".model":
        from turbomace.export import export_model_file
        model = export_model_file(model)
    rows = []
    for device in a.device:
        tm = load(model, device=device, precision=a.precision)
        for n in a.structures:
            structures = [water_box(a.molecules, seed=s) for s in range(n)]
            base = None
            for variant in a.variants:
                med, (lo, hi) = measure(tm, structures, variant, a.steps, a.short, a.repeats, a.ensemble)
                base = med if variant == "none" else base
                r = {"device": device, "structures": n, "atoms": 3 * a.molecules * n, "variant": variant,
                     "step_ms": 1e3 * med, "step_ms_range": [1e3 * lo, 1e3 * hi],
                     "over_none_us": None if base is None else 1e6 * (med - base)}
                rows.append(r)
                extra = "" if base is None or variant == "none" else f"  (+{r['over_none_us']:7.1f} us over none)"
                print(f"{device:4s} S={n:3d} {variant:7s} {r['step_ms']:8.3f} ms/step "
                      f"(range {r['step_ms_range'][0]:.3f}-{r['step_ms_range'][1]:.3f}){extra}", flush=True)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

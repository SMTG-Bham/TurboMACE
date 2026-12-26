"""Direct against gridded one-dimensional METAD in PLUMED at fixed histories (#851).

Measures, through TurboMACE's own PLUMED context (``turbomace.pimd.plumed._Context``: the calls ``pimd`` makes per
walker and step, in A, eV and fs):

* **deposition**: the cost of a step that deposits a hill (``calc`` + ``update`` at PACE=1) while the history
  grows to ``N`` hills, direct and on each grid;
* **restart**: the cost of starting a context that reads a history of ``N`` hills (``RESTART=YES``), which a grid
  also projects onto its bins;
* **evaluation**: the cost of one bias evaluation without deposition (``performCalcNoUpdate``) at a fixed history,
  and its energy and force differences from the direct sum at the same CV values;
* **boundary**: what a grid does with a CV beyond ``GRID_MAX``.

The history is a reflected random walk of the distance CV in ``[1, 3]`` A (step 0.02 A, one hill per step,
SIGMA 0.05 A, HEIGHT 0.01 eV, BIASFACTOR 8 at 300 K); every variant restarts from the same direct-run HILLS. Grids
span ``[0.5, 3.5]`` A. PLUMED runs on one thread (``PLUMED_NUM_THREADS=1``) unless ``--threads``.

    python -m bench.plumed_metad_grid --hills 100 1000 10000 --bins 120 300 1000 3000 \\
        --output bench/results/plumed-metad-grid.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

LO, HI, GMIN, GMAX = 1.0, 3.0, 0.5, 3.5
SIGMA, HEIGHT, BIASF, T, DT = 0.05, 0.01, 8.0, 300.0, 0.5


def _context(inp, log, restart, backend):
    from turbomace import units
    from turbomace.pimd.plumed import _Context, plumed_kernel

    return _Context(2, np.ones(2), None, units.kB * T, DT, inp, log, restart, plumed_kernel(), backend=backend)


def _input(d, name, grid, pace, restart):
    hills = d / "HILLS"
    g = "" if grid is None else f" GRID_MIN={GMIN} GRID_MAX={GMAX} GRID_BIN={grid[0]}" + (" GRID_NOSPLINE" if not grid[1] else "")
    text = ("UNITS LENGTH=A ENERGY=eV TIME=fs\n" + ("RESTART\n" if restart else "")
            + "d: DISTANCE ATOMS=1,2 NOPBC\n"
            f"m: METAD ARG=d SIGMA={SIGMA} HEIGHT={HEIGHT} PACE={pace} BIASFACTOR={BIASF} TEMP={T} FILE={hills}"
            f" FMT=%24.17g{g}\n")
    p = d / f"{name}.dat"
    p.write_text(text)
    return p


def _pos(x):
    return np.array([[0.0, 0.0, 0.0], [float(x), 0.0, 0.0]])


def walk(n, seed=0):
    rng = np.random.default_rng(seed)
    x, out = 2.0, np.empty(n)
    for i in range(n):
        x += 0.02 * rng.standard_normal()
        x = LO + abs(x - LO) if x < LO else (HI - abs(x - HI) if x > HI else x)
        out[i] = x
    return out


def deposit(d, grid, xs, backend="python"):
    """Grow a history of ``len(xs) - 1`` hills (none at step 0); seconds per depositing step."""
    d.mkdir(parents=True, exist_ok=True)
    ctx = _context(_input(d, "grow", grid, 1, False), d / "grow.log", False, backend)
    t = []
    try:
        for s, x in enumerate(xs):
            t0 = time.perf_counter()
            ctx.calc(s, _pos(x), False)
            ctx.update()
            t.append(time.perf_counter() - t0)
    finally:
        ctx.close()
    _check_hills(d / "HILLS", xs)
    return np.array(t[1:])


def _check_hills(path, xs):
    """Check the clock and centres of each history independently of grid errors."""
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape != (len(xs) - 1, 5) or not np.isfinite(rows).all():
        raise RuntimeError(f"invalid hill count or nonfinite values in {path}")
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(xs)) * DT)
    np.testing.assert_allclose(rows[:, 1], xs[1:], rtol=1e-14, atol=0)
    np.testing.assert_allclose(rows[:, 2], SIGMA, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(rows[:, 4], BIASF)


def restart_and_probe(d, grid, hills_text, probes, repeat, backend="python"):
    """Start from ``hills_text`` and evaluate the bias and the CV force at ``probes``."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "HILLS").write_text(hills_text)
    inp = _input(d, "probe", grid, 10**9, True)
    t0 = time.perf_counter()
    ctx = _context(inp, d / "probe.log", True, backend)
    try:
        ctx.calc(0, _pos(probes[0]), False)  # the first calc reads the hills (and fills the grid)
        t_restart = time.perf_counter() - t0
        e, f, t = np.empty(len(probes)), np.empty(len(probes)), []
        for _ in range(repeat):
            for i, x in enumerate(probes):
                t1 = time.perf_counter()
                e[i] = ctx.calc(1, _pos(x), False)
                t.append(time.perf_counter() - t1)
                f[i] = ctx.forces[1, 0]
        boundary = None
        if grid is not None:
            try:
                outside = ctx.calc(1, _pos(GMAX + 0.1), False)
                boundary = f"no error at d = {GMAX + 0.1}: bias {float(outside)!r}"
            except Exception as exc:  # PLUMED aborts the calculation outside the grid
                why = [line.split("PLUMED:", 1)[-1].strip() for line in (d / "probe.log").read_text().splitlines()
                       if "outside the grid" in line]
                boundary = f"{type(exc).__name__}: " + (why[0] if why else str(exc).strip().splitlines()[-1][:200])
    finally:
        ctx.close()
    if not np.isfinite(e).all() or not np.isfinite(f).all():
        raise RuntimeError("nonfinite energy or force on the fixed METAD path")
    return t_restart, np.array(t), e, f, boundary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hills", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--bins", type=int, nargs="+", default=[120, 300, 1000, 3000])
    p.add_argument("--nospline", type=int, nargs="*", default=[300], help="bin counts also run with GRID_NOSPLINE")
    p.add_argument("--probes", type=int, default=2000)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workdir", default=None)
    p.add_argument("--backend", choices=["python", "native"], default="python")
    p.add_argument("--output", default=None)
    a = p.parse_args(argv)
    if min(*a.hills, *a.bins, *a.nospline, a.probes, a.repeat, a.threads) < 1:
        p.error("hill, bin, probe, repeat and thread counts must be positive")
    os.environ["PLUMED_NUM_THREADS"] = str(a.threads)
    from turbomace.pimd.plumed import plumed_kernel

    if not plumed_kernel():
        p.error("set PLUMED_KERNEL to the path of the PLUMED kernel library")
    if a.workdir:
        return _measure(a, Path(a.workdir).resolve())
    with tempfile.TemporaryDirectory(prefix="metad-grid-") as work:
        return _measure(a, Path(work))


def _measure(a, work):
    from turbomace.pimd.plumed import plumed_kernel

    grids = [(b, True) for b in a.bins] + [(b, False) for b in a.nospline]
    probes = np.random.default_rng(a.seed + 1).uniform(LO, HI, a.probes)
    exe = Path(plumed_kernel()).resolve().parent.parent / "bin" / "plumed"
    version = subprocess.run([str(exe), "info", "--long-version"], capture_output=True, text=True).stdout.strip() \
        if exe.exists() else None
    out = {"plumed": version, "backend": a.backend, "kernel": plumed_kernel(), "threads": a.threads, "cpu": platform.processor() or
           platform.machine(), "node": platform.node(), "probes": a.probes, "repeat": a.repeat, "cases": []}
    for n in a.hills:
        xs = walk(n + 1, a.seed)
        dep = {"direct": deposit(work / f"n{n}" / "grow-direct", None, xs, a.backend)}
        for g in grids:
            dep[f"{g[0]}{'' if g[1] else '-nospline'}"] = deposit(work / f"n{n}" / f"grow-{g[0]}-{int(g[1])}", g, xs, a.backend)
        hills = (work / f"n{n}" / "grow-direct" / "HILLS").read_text()
        ref = restart_and_probe(work / f"n{n}" / "direct", None, hills, probes, a.repeat, a.backend)
        rows = [("direct", None, ref)] + [(f"{g[0]}{'' if g[1] else '-nospline'}", g, restart_and_probe(
            work / f"n{n}" / f"g{g[0]}-{int(g[1])}", g, hills, probes, a.repeat, a.backend)) for g in grids]
        for name, g, (t_restart, t, e, f, boundary) in rows:
            case = {"hills": n, "variant": name, "bins": None if g is None else g[0],
                    "spline": None if g is None else g[1],
                    "deposit_us_median": 1e6 * float(np.median(dep[name])),
                    "deposit_us_last_10pct": 1e6 * float(np.median(dep[name][-max(1, n // 10):])),
                    "restart_ms": 1e3 * t_restart, "eval_us_median": 1e6 * float(np.median(t)),
                    "eval_us_p90": 1e6 * float(np.percentile(t, 90)),
                    "max_abs_dE_eV": float(np.max(np.abs(e - ref[2]))),
                    "max_abs_dF_eV_per_A": float(np.max(np.abs(f - ref[3]))),
                    "bias_range_eV": float(np.ptp(ref[2])), "max_abs_F_eV_per_A": float(np.max(np.abs(ref[3]))),
                    "boundary": boundary}
            out["cases"].append(case)
            print(f"N={n:6d} {name:>14s}  deposit {case['deposit_us_median']:8.1f} us (late "
                  f"{case['deposit_us_last_10pct']:8.1f})  restart {case['restart_ms']:8.2f} ms  eval "
                  f"{case['eval_us_median']:7.1f} us  max|dE| {case['max_abs_dE_eV']:.2e} eV  max|dF| "
                  f"{case['max_abs_dF_eV_per_A']:.2e} eV/A", flush=True)
    for c in out["cases"]:
        if c["boundary"]:
            print(f"boundary (N={c['hills']}, {c['variant']}): {c['boundary']}")
            break
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(out, indent=1, allow_nan=False))
    return out


if __name__ == "__main__":
    main()

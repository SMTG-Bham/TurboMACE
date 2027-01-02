"""Host (CPU) D3/D4 dispersion timings on SrTiO3 supercells, next to the MACE CPU step and CUDA dispersion.

python -m bench.dispersion_cpu --sizes 2 3 4 --model omat.tmace [--repeat 5] [--cuda]

Each case reports the median wall time of ``repeat`` warm calls (energy, forces and virial) of a persistent
context with the default 0.5 A skin (cached neighbour list) and of one call with a rebuild, in ms. Sizes are
SrTiO3 supercells of ``5 n^3`` atoms (2, 4, 8: 40, 320, 2560 atoms). Each row also carries the host context's
diagnostics of the last call (``<case>_info``: the ATM path and triangle count, the C6 table, the charge
solver and its matrix) and the process's peak resident memory so far (``maxrss_mb``).

A/B of the host paths, one process per setting: ``TM_ATM_SIMD=0`` (scalar triangle loop over a
neighbour list; 1 and 2: vector kernels over it), ``TM_ATM_FP32=1`` (its triangles in single precision), ``TM_C6_CACHE_MB=0`` (no per-atom-pair C6 table in these), ``TM_D3_IMAGES=0`` (no sums over periodic images in D3 and D4),
``TM_D3_LIST=1`` (neighbour lists instead of sorted columns of atoms in D2, D3 and D4),
``TM_EEQ_VECTORS=0`` (the pair sums of D4's charge model one pair at a time),
``TM_EEQ_MINRES=0`` (a factorisation for every size) or ``=1`` (MINRES for every size), and
``TM_EEQ_CHOLESKY=0`` (the factorisation is a dense LU).
``TM_PROFILE=1`` adds the stage times of every call.
"""

import argparse
import json
import time

import numpy as np

from bench.memory_breakdown import perovskite
from bench.suite import _peak_rss_bytes

CASES = {
    "d3": dict(model="d3", method="pbe", atm=False),
    "d3_atm": dict(model="d3", method="pbe", atm=True),
    "d4": dict(model="d4", method="pbe", atm=True),
    "d4_noatm": dict(model="d4", method="pbe", atm=False),
}


def _median_ms(fn, repeat):
    """Median wall time in ms, or process CPU time with --cpu-time (robust on a shared node at 1 thread)."""
    clock = time.process_time if CPU_TIME else time.perf_counter
    times = []
    for _ in range(repeat):
        t0 = clock()
        fn()
        times.append(clock() - t0)
    return 1e3 * float(np.median(times))


CPU_TIME = False
INFO_KEYS = ("images", "columns", "atm_simd", "atm_accepted", "c6_cache_bytes", "eeq_minres", "eeq_iterations",
             "eeq_adjoint_iterations", "eeq_restarts", "eeq_backward_error", "eeq_matrix_bytes")


def _maxrss_mb():
    peak = _peak_rss_bytes()
    return float("nan") if peak is None else peak / 2**20  # NaN without the resource module (Windows)


def main():
    from turbomace import Dispersion, load

    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--model", default=None, help=".tmace file for the MACE CPU step (optional)")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--cuda", action="store_true", help="also time the CUDA dispersion context")
    ap.add_argument("--cpu-time", action="store_true",
                    help="report process CPU time instead of wall time (use with OMP_NUM_THREADS=1)")
    args = ap.parse_args()
    global CPU_TIME
    CPU_TIME = args.cpu_time
    rows = []
    for n in args.sizes:
        atoms = perovskite(n)
        x, cell, pbc = atoms.positions, atoms.cell.array, [True] * 3
        row = {"atoms": len(atoms)}
        if args.model:
            mace = load(args.model)
            mace.compute(atoms)
            row["mace_cpu_ms"] = _median_ms(lambda: mace.compute(atoms), args.repeat)
        for name in args.cases:
            config = Dispersion(**CASES[name])
            for device in (["cpu", 0] if args.cuda else ["cpu"]):
                ctx = config.create_context(atoms.numbers, device=device)
                clock = time.process_time if CPU_TIME else time.perf_counter
                t0 = clock()
                ctx.evaluate(x, cell, pbc, True, True, False)
                cold = 1e3 * (clock() - t0)
                warm = _median_ms(lambda: ctx.evaluate(x, cell, pbc, True, True, False), args.repeat)
                tag = name if device == "cpu" else name + "_cuda"
                row[tag + "_ms"] = round(warm, 2)
                row[tag + "_rebuild_ms"] = round(cold, 2)
                info = getattr(ctx, "info", None)
                if info:
                    row[tag + "_info"] = {k: info[k] for k in INFO_KEYS if k in info}
        row["maxrss_mb"] = round(_maxrss_mb(), 1)
        print(json.dumps(row), flush=True)
        rows.append(row)


if __name__ == "__main__":
    main()

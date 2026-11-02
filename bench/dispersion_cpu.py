"""Host (CPU) D3/D4 dispersion timings on SrTiO3 supercells, next to the MACE CPU step and CUDA dispersion.

python -m bench.dispersion_cpu --sizes 2 3 4 --model omat.tmace [--repeat 5] [--cuda]

Each case reports the median wall time of ``repeat`` warm calls (energy, forces and virial) of a persistent
context with the default 0.5 A skin (cached neighbour list) and of one call with a rebuild, in ms.
"""

import argparse
import json
import time

import numpy as np

from bench.memory_breakdown import perovskite

CASES = {
    "d3": dict(model="d3", method="pbe", atm=False),
    "d3_atm": dict(model="d3", method="pbe", atm=True),
    "d4": dict(model="d4", method="pbe", atm=True),
    "d4_noatm": dict(model="d4", method="pbe", atm=False),
}


def _median_ms(fn, repeat):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def main():
    from turbomace import Dispersion, load

    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--model", default=None, help=".tmace file for the MACE CPU step (optional)")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--cuda", action="store_true", help="also time the CUDA dispersion context")
    args = ap.parse_args()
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
                t0 = time.perf_counter()
                ctx.evaluate(x, cell, pbc, True, True, False)
                cold = 1e3 * (time.perf_counter() - t0)
                warm = _median_ms(lambda: ctx.evaluate(x, cell, pbc, True, True, False), args.repeat)
                tag = name if device == "cpu" else name + "_cuda"
                row[tag + "_ms"] = round(warm, 2)
                row[tag + "_rebuild_ms"] = round(cold, 2)
        print(json.dumps(row), flush=True)
        rows.append(row)


if __name__ == "__main__":
    main()

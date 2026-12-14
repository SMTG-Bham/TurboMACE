"""Measure the first interaction under different projection schedules (#776).

Run in a fresh process for each TM_CONV_BASIS* or TM_LIN_COMPOSE_DIV setting.
Pass multiple cases to test changes in the set of elements seen by one engine.
"""

import argparse
import json
import resource
import time

import numpy as np
import torch
from ase.build import bulk

import turbomace as tm
from bench.ase_overhead import srtio3
from turbomace.md import MD, NVE
from turbomace.neighbors import build_graph


def structure(case):
    if case == "binary":
        a = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * 5
    elif case == "oxide":
        a = srtio3(16)
        a.numbers[a.numbers == 38] = 56
    elif case == "alloy":
        a = bulk("Cu", "fcc", a=3.75, cubic=True) * 8
        a.numbers[:] = np.resize([26, 27, 28, 29, 44, 45, 46, 47], len(a))
    else:
        a = bulk("Si", "diamond", a=5.43, cubic=True) * int(case)
    a.rattle(.02, seed=7)
    return a


def run(model, case, args):
    a = structure(case)
    graph, *_ = build_graph([a], model.r_max + .012, model.species_of)
    dg = graph if args.host else model.device_graph(graph, repeated=False)
    frames = a.positions + np.random.default_rng(4).uniform(-.002, .002, (40, len(a), 3))

    def step(i):
        dg.positions = frames[i]
        return model.compute_graph(dg, forces=True, virial=True, node_energy=True)

    torch.cuda.synchronize()
    t = time.perf_counter()
    out = step(0)
    setup = time.perf_counter() - t
    assert all(np.isfinite(v).all() for v in out.values())
    if args.save:
        np.savez(f"{args.save}-{case}.npz", volume=a.get_volume(), **out)
    report = model.engine.memory_report()
    if args.reference:
        return
    for i in range(30):
        step(i)
    times = []
    for i in range(40):
        t = time.perf_counter()
        step(i)
        times.append(1e3 * (time.perf_counter() - t))
    ms = float(np.median(times))
    md_rate = None
    if args.md and case in ("8", "oxide"):
        md = MD(model, ensemble=NVE(), timestep=.5, log_interval=10, seed=44)
        md.run(a, temperature=300, steps=10)
        t = time.perf_counter()
        md.run(a, temperature=300, steps=60)
        md_rate = 60 / (time.perf_counter() - t)
    print(json.dumps(dict(case=case, precision=args.precision, n=len(a), z=len(set(a.numbers)),
                          setup_ms=setup * 1000, ms=ms, samples_ms=times, atoms_s=len(a)*1000/ms,
                          md_steps_s=md_rate, memory=report,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("cases", nargs="+", help="Si repeat, binary, oxide or alloy")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64", "mixed"])
    p.add_argument("--reference", action="store_true", help="Save exact-radial fp64 reference arrays only")
    p.add_argument("--md", action="store_true")
    p.add_argument("--host", action="store_true", help="Pass the complete graph from host memory")
    p.add_argument("--save", help="Output path prefix")
    args = p.parse_args()
    model = tm.load(args.model, device="cuda", precision="fp64" if args.reference else args.precision,
                    radial="exact" if args.reference else "spline")
    for case in args.cases:
        run(model, case, args)


if __name__ == "__main__":
    main()

"""Compare full and repeated CUDA graphs, including preparation and force lifting.

    python -m bench.repeated_788 --model mp0_medium.tmace --precision fp64

Use TM_PROFILE=1 and --profile for device profiles in a separate run.
"""

import argparse
import json
import resource
import time

import numpy as np
import torch
from ase.build import bulk

import turbomace as tm
from turbomace.neighbors import build_graph


def structure(n, mode):
    lattice = {"fine": 5.43359375, "decimal": 5.43}.get(mode, 5.4375)
    atoms = bulk("Si", "diamond", a=lattice, cubic=True) * n
    center = np.argmin(np.linalg.norm(atoms.positions - atoms.cell.array.sum(0) / 2, axis=1))
    if mode == "surface":
        atoms.pbc[2] = False
    if mode == "vacancy":
        del atoms[center]
    if mode == "moved":
        atoms.positions[center] += np.array([8, -4, 2]) / 64
    if mode == "rattle":
        atoms.positions += np.random.default_rng(123).integers(-2, 3, size=atoms.positions.shape) / 64
    if mode == "phonon":
        atoms.positions[center, 0] += .01
    if mode == "offgrid":
        atoms.positions[center, 0] += 1e-6
    return atoms


def run(model, n, case, profile):
    atoms = structure(n, case)
    t0 = time.perf_counter_ns()
    g, _, _ = build_graph([atoms], model.r_max, model.species_of)
    graph_ms = (time.perf_counter_ns() - t0) / 1e6
    graphs, setup, first = {}, {}, {}
    for mode in ("full", "repeated", "automatic"):
        t0 = time.perf_counter_ns()
        dg = model.device_graph(g) if mode == "automatic" else model.device_graph(g, repeated=mode == "repeated")
        graphs[mode] = dg
        first[mode] = model.compute_graph(dg, node_energy=True)
        setup[mode] = (time.perf_counter_ns() - t0) / 1e6

    startup = [setup["automatic"]]
    for _ in range(7):
        t = time.perf_counter_ns()
        automatic = model.compute_graph(graphs["automatic"], node_energy=True)
        startup.append((time.perf_counter_ns() - t) / 1e6)
    plan = graphs["repeated"]._repeated.plan
    errors = {k: float(np.max(np.abs(v - first["repeated"][k]))) for k, v in first["full"].items()}
    tolerance = 1e-10 if model.precision == "fp64" else 2e-5
    for key, value in errors.items():
        scale = len(atoms) if key == "energy" else atoms.get_volume() if key == "dE_dstrain" else 1
        value = max(value, np.max(np.abs(automatic[key] - first["full"][key])))
        if not value <= tolerance * scale:
            raise AssertionError((case, key, value))
    samples = {k: [] for k in graphs}
    torch.cuda.reset_peak_memory_stats()
    for order in (list(graphs), list(reversed(graphs))):
        for mode in order:
            dg = graphs[mode]
            for _ in range(4 if profile else 30):
                model.compute_graph(dg, node_energy=True)
            if profile:
                continue
            elapsed = []
            for _ in range(40):
                t0 = time.perf_counter_ns()
                model.compute_graph(dg, node_energy=True)
                elapsed.append((time.perf_counter_ns() - t0) / 1e6)
            samples[mode].append(float(np.median(elapsed)))
    if profile:
        return
    ms = {k: float(np.mean(v)) for k, v in samples.items()}
    auto = getattr(graphs["automatic"], "_repeated", None)
    print(json.dumps(dict(case=case, atoms=len(atoms), edges=len(g.sender),
                          classes=len(atoms) if plan is None else len(plan.inputs[0]),
                          auto_grouped=auto is not None and auto.plan is not None,
                          graph_ms=graph_ms, upload_and_first_ms=setup, auto_start_ms=startup, ms=ms, errors=errors,
                          atom_steps_s={k: round(1000 * len(atoms) / v) for k, v in ms.items()},
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          peak_torch_bytes=torch.cuda.max_memory_allocated(),
                          device_used_bytes=torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=["fp64", "fp32", "mixed"], default="fp64")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    model = tm.load(args.model, device="cuda", precision=args.precision)
    for n, case in [(16, "perfect"), (16, "fine"), (16, "phonon"), (16, "decimal"),
                    (16, "vacancy"), (16, "moved"), (16, "surface"),
                    (16, "rattle"), (8, "offgrid"), (4, "perfect")]:
        run(model, n, case, args.profile)


if __name__ == "__main__":
    main()

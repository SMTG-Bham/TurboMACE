"""Measure one solver per process on rigid water or the acetamide systems of #514.

Every repeat starts with the same geometry and noise. Wall time includes MD
setup, graph capture, integration and final readout. Write a --frame once
and use --reference in another process to compare all final observables.
"""

import argparse
from contextlib import contextmanager
from itertools import product
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np


def _solution(reps):
    """Reproduce bench/domain/constraints_dd.py at 73329fb2, using local cells for placement."""
    from ase import Atoms
    from ase.build import molecule
    from ase.md import velocitydistribution
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(11)
    length = reps * 29.9 ** (1 / 3)
    solute = molecule("CH3CONH2")
    solute.positions += length / 2 - solute.positions.mean(0)
    n = len(solute)
    r, theta = .9572, np.deg2rad(104.52)
    water = np.array([[0., 0., 0.], [r, 0., 0.], [r * np.cos(theta), r * np.sin(theta), 0.]])
    grid = (np.arange(reps) + .5) * (length / reps)
    offsets = np.array(list(product((-1, 0, 1), repeat=3)))
    placed = {}
    for idx in product(range(reps), repeat=3):
        # A separation of two grid cells leaves at least 2 * (3.10 - .96) A.
        # Include all earlier neighbours, even those later removed near the solute.
        nearby = [placed[tuple(i)] for i in (idx + offsets) % reps if tuple(i) in placed]
        prev = np.concatenate([solute.positions, *nearby])
        best = -1.
        for _ in range(300):
            q = rng.normal(size=4)
            candidate = Rotation.from_quat(np.roll(q, -1)).apply(water) + grid[list(idx)]
            delta = candidate[:, None] - prev
            delta -= length * np.round(delta / length)
            distance = np.linalg.norm(delta, axis=-1).min()
            if distance > best:
                best, placed[idx] = distance, candidate
            if best > 1.6:
                break
    pos = np.array(list(placed.values()))
    keep = np.linalg.norm(pos[:, :, None] - solute.positions, axis=-1).min(axis=(1, 2)) > 2.3
    atoms = solute + Atoms("OH2" * int(keep.sum()), positions=pos[keep].reshape(-1, 3))
    atoms.set_cell([length] * 3)
    atoms.set_pbc(True)
    atoms.wrap()
    initialize = getattr(velocitydistribution, "thermalize_momenta", None)
    if initialize is None:  # older ASE
        initialize = velocitydistribution.MaxwellBoltzmannDistribution
    initialize(atoms, temperature_K=300., rng=np.random.default_rng(1))
    velocitydistribution.Stationary(atoms)
    return atoms, n


def system(case, reps):
    from bench.pimd import water_box
    from turbomace.constraints import hydrogen_bonds
    from turbomace.md import Bussi, Langevin, NVT

    if case == "water":
        atoms, start, pairs = water_box(reps ** 3), 0, []
        params = dict(ensemble=NVT(Langevin(.01)), timestep=2., seed=555, log_interval=5, skin=.4)
    else:
        atoms, start = _solution(reps)
        pairs = list(hydrogen_bonds(atoms[:start]))
        pairs += [(i, j) for i in range(start) for j in range(i + 1, start)
                  if {atoms.numbers[i], atoms.numbers[j]} == {6, 7} and atoms.get_distance(i, j) < 1.6]
        params = dict(ensemble=NVT(Bussi(tau=40.)), timestep=1., seed=3, log_interval=10, skin=.4)
    if case != "solute":
        pairs.extend((k + i, k + j) for k in range(start, len(atoms), 3)
                     for i, j in ((0, 1), (0, 2), (1, 2)))
    return atoms, np.asarray(pairs, dtype=int), params


@contextmanager
def solver(mode):
    """Keep the historical sweep control out of the installed MD interface."""
    from turbomace.constraints import bonds
    from turbomace.md import driver

    select = driver._small_bond_groups

    def checked(*args):
        groups = select(*args)
        if bool(groups) != (mode in ("explicit", "graph")):
            raise RuntimeError(f"the requested {mode} solver is unavailable for this batch")
        return groups

    flags = dict(TM_MD_GRAPH_BONDS=str(int(mode in ("explicit", "graph"))),
                 TM_MD_GRAPH=str(int(mode == "graph")), TM_MD_GRAPH_SINGLE="1")
    limit = 0 if mode == "sweep" else bonds._DIRECT_LIMIT
    with (patch.dict(os.environ, flags), patch.object(bonds, "_DIRECT_LIMIT", limit),
          patch.object(driver, "_small_bond_groups", checked)):
        yield


def _validate(result, stats, steps, mode):
    if result.failed or result.steps != steps:
        raise RuntimeError(f"MD failed after {result.steps} of {steps} steps")
    launches = steps if mode == "graph" else 0
    if (stats.graph_steps != launches or stats.graph_post_steps != launches or stats.graph_undone_steps
            or stats.graph_fallbacks or stats.oom_retries):
        raise RuntimeError(f"unexpected replay or fallback for {mode} mode: {stats}")


def measure(model, args):
    import torch
    from bench.pimd import _sync, engine_device_bytes
    from bench.suite import _peak_rss_bytes
    from turbomace.constraints import FixBondLengths
    from turbomace.md import MD

    atoms, pairs, params = system(args.case, args.reps)
    md = MD(model, noise="hash", constraints=[FixBondLengths(pairs)], **params)
    cuda = args.device == "cuda"

    def run(steps):
        start = atoms.copy()
        _sync(args.device)
        t0 = time.perf_counter()
        result, stats = md.run(start, steps=steps, temperature=300., return_stats=True)
        _sync(args.device)
        elapsed = time.perf_counter() - t0
        _validate(result, stats, steps, args.mode)
        return result.atoms, dict(wall_s=elapsed, graph_setup_s=stats.graph_setup_seconds,
                                  graph_captures=stats.graph_captures, graph_steps=stats.graph_steps,
                                  driver_host_syncs=stats.host_syncs, rebuilds=stats.rebuilds)

    with solver(args.mode):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        run(args.warmup)
        samples = []
        for _ in range(args.repeat):
            final, row = run(args.steps)
            samples.append(row)

    wall = median(r["wall_s"] for r in samples)
    i, j = pairs.T

    # Both periodic inputs have orthorhombic cells.
    def bonds(a):
        delta = a.positions[i] - a.positions[j]
        box = a.cell.lengths()
        return np.linalg.norm(delta - box * np.round(delta / box), axis=1)

    summary = dict(n_atoms=len(atoms), n_bonds=len(pairs), timestep_fs=params["timestep"], samples=samples,
                   median_wall_s=wall, ms_per_step=1000 * wall / args.steps,
                   atom_steps_per_s=len(atoms) * args.steps / wall,
                   peak_torch_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                   engine_device_bytes=engine_device_bytes(model), process_peak_rss_bytes=_peak_rss_bytes(),
                   max_bond_error_A=float(np.max(np.abs(bonds(final) - bonds(atoms)))))
    frame = dict(positions_A=final.positions, velocities=final.get_velocities(), forces_eV_A=final.get_forces(),
                 energy_eV=final.get_potential_energy(), stress_eV_A3=final.get_stress())
    if not all(np.isfinite(field).all() for field in frame.values()):
        raise RuntimeError("non-finite final frame")
    return summary, frame


def main(argv=None):
    import torch
    import turbomace
    from bench.compare_common import environment
    from bench.suite import _file_hash

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    p.add_argument("--case", choices=("water", "solute", "solution"), default="water",
                   help="rigid water, acetamide with flexible water, or acetamide with rigid water")
    p.add_argument("--mode", choices=("sweep", "default", "explicit", "graph"), required=True)
    p.add_argument("--reps", type=int, default=6, help="water sites per edge")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--frame", type=Path, help="save final frame for later comparisons")
    p.add_argument("--reference", type=Path, help="compare with a previously saved final frame")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if min(args.steps, args.warmup, args.repeat, args.reps) < 1 or (args.case != "water" and args.reps < 3):
        p.error("counts must be positive and acetamide needs at least three sites per edge")
    if args.mode in ("graph", "explicit") and args.device != "cuda":
        p.error("graph and explicit modes need CUDA")
    if args.device == "cuda" and (torch.version.hip or not torch.cuda.is_available()):
        p.error("CUDA is unavailable")
    digest = _file_hash(args.model)
    identity = json.dumps([digest, args.precision, args.steps, args.case, args.reps])
    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    row, frame = measure(model, args)
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if str(ref["case"]) != identity or any(ref[k].shape != np.shape(v) for k, v in frame.items()):
                p.error("reference is for a different run")
            row["max_abs_difference"] = {k: float(np.max(np.abs(v - ref[k]))) for k, v in frame.items()}
    if args.frame:
        with args.frame.open("wb") as f:
            np.savez(f, case=identity, **frame)
    row.update(args=vars(args), model_sha256=digest, environment=environment())
    report = json.dumps(row, indent=2, allow_nan=False, default=str)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

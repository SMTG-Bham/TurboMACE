"""constraints_dd.py -- constraints over domains (#514): parity with one GPU, and what the gathered constraint calls cost.

A rigid-water box with an acetamide solute (the smallest peptide-bond model; built here, nothing is downloaded) run with
MACE-OMAT-0 (``TM_OMAT_TMACE``, a ``.tmace``), NVT, under one of the constraint sets

* ``solute``: the solute's X-H bonds (``hydrogen_bonds``) and the C-N bond, flexible water (few constrained atoms);
* ``water``: every water rigid (O-H and H-H) plus the solute's X-H bonds (nearly every atom constrained);
* ``fixed``: ``FixAtoms`` on the solute and one fixed layer of water (a frozen part, no bonds).

Launch (one process per GPU, NCCL): ``python -m torch.distributed.run --nproc_per_node=2 constraints_dd.py ...``; the
reference runs in one process with ``--ref``. ``--backend gloo`` lets two ranks share one GPU (a functional check).
``TM_DD_CONS_SPARSE=1`` takes the sparse constraint exchange (only the constrained atoms' rows). Rank 0 prints
``CONS {json}`` lines and saves ``--out`` (positions, velocities)."""
import argparse
import json
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=10, help="waters per edge (reps^3 molecules, 1 g/cm3)")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--cons", choices=("solute", "water", "fixed"), default="solute")
ap.add_argument("--ref", action="store_true", help="one process, no domains")
ap.add_argument("--backend", default="nccl")
ap.add_argument("--prof", action="store_true", help="time the constraint calls (synchronised: perturbs the step)")
ap.add_argument("--dt", type=float, default=1.0)
ap.add_argument("--tag", default="")
ap.add_argument("--out", default="")
ap.add_argument("--model", default=os.environ.get("TM_OMAT_TMACE"))
a = ap.parse_args()


def build(reps):
    """reps^3 rigid TIP3P-geometry waters on a lattice with random orientations, an acetamide at the centre (first in
    the list, so constraint indices of the solute are its own), waters closer than 2.3 A to the solute removed."""
    from ase import Atoms
    from ase.build import molecule

    rng = np.random.default_rng(11)
    a_oh, ang = 0.9572, np.deg2rad(104.52)
    w0 = np.array([[0, 0, 0], [a_oh, 0, 0], [a_oh * np.cos(ang), a_oh * np.sin(ang), 0]])
    L = reps * (29.9 ** (1 / 3))  # 29.9 A^3 per molecule
    sol = molecule("CH3CONH2")
    sol.positions -= sol.positions.mean(0)
    sol.positions += L / 2
    pos, num = [], []
    grid = (np.arange(reps) + 0.5) * (L / reps)
    placed = [sol.positions]  # atoms so far, to keep every new molecule 1.6 A from them (minimum image)
    for x in grid:
        for y in grid:
            for z in grid:
                prev = np.concatenate(placed)
                best = None
                for _ in range(300):
                    q = rng.normal(size=4)
                    q /= np.linalg.norm(q)
                    w, xx, yy, zz = q
                    rot = np.array([[1 - 2 * (yy * yy + zz * zz), 2 * (xx * yy - zz * w), 2 * (xx * zz + yy * w)],
                                    [2 * (xx * yy + zz * w), 1 - 2 * (xx * xx + zz * zz), 2 * (yy * zz - xx * w)],
                                    [2 * (xx * zz - yy * w), 2 * (yy * zz + xx * w), 1 - 2 * (xx * xx + yy * yy)]])
                    cand = w0 @ rot.T + np.array([x, y, z])
                    dd = cand[:, None, :] - prev[None, :, :]
                    dd -= L * np.round(dd / L)
                    dmin = np.linalg.norm(dd, axis=-1).min()
                    if best is None or dmin > best[0]:
                        best = (dmin, cand)
                    if dmin > 1.6:
                        break
                placed.append(best[1])
                pos.append(best[1])
                num.append([8, 1, 1])
    pos = np.array(pos)
    d = np.linalg.norm(pos[:, :, None, :] - sol.positions[None, None, :, :], axis=-1).min(axis=(1, 2))
    keep = d > 2.3
    water = Atoms(numbers=np.array(num)[keep].reshape(-1), positions=pos[keep].reshape(-1, 3))
    at = sol + water
    at.set_cell([L] * 3)
    at.set_pbc(True)
    at.wrap()
    return at, len(sol)


def constraints(at, nsol, kind):
    from turbomace.constraints import FixAtoms, FixBondLengths
    from turbomace.constraints import hydrogen_bonds

    sol = at[:nsol]
    xh = [(int(p[0]), int(p[1])) for p in hydrogen_bonds(sol)]
    cn = [(i, j) for i in range(nsol) for j in range(i + 1, nsol)
          if {sol.numbers[i], sol.numbers[j]} == {6, 7} and sol.get_distance(i, j) < 1.6]
    nw = (len(at) - nsol) // 3
    water = [(nsol + 3 * k + p, nsol + 3 * k + q) for k in range(nw) for p, q in ((0, 1), (0, 2), (1, 2))]
    if kind == "solute":
        return [FixBondLengths(xh + cn)]
    if kind == "water":
        return [FixBondLengths(xh + cn + water)]
    layer = [i for i in range(nsol, len(at)) if at.positions[i, 2] < 0.12 * at.cell[2, 2]]
    return [FixAtoms(list(range(nsol)) + layer)]


at0, nsol = build(a.reps)
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary  # noqa: E402

MaxwellBoltzmannDistribution(at0, temperature_K=300.0, rng=np.random.default_rng(1))
Stationary(at0)
cons = constraints(at0, nsol, a.cons)
touched = sorted({int(i) for c in cons for i in (c.indices if hasattr(c, "indices") else
                                                  [k for p in c.pairs for k in p])})
from turbomace import load  # noqa: E402
from turbomace.md import MD, NVT, Bussi  # noqa: E402

if a.ref:
    import torch

    dev = "cuda:0"
    rank, size = 0, 1
else:
    from turbomace.domain_decomposition import init_from_slurm

    rank, size, dev = init_from_slurm(a.backend)
    import torch
    import torch.distributed as dist

tm = load(a.model, device=dev, precision="fp32")
timers = {"calls": 0, "s": 0.0}
if a.prof and not a.ref:
    from turbomace.domain_decomposition.constraints import DomainConstraints as DC

    def wrap(name):
        fn = getattr(DC, name)

        def timed(self, *args, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = fn(self, *args, **kw)
            torch.cuda.synchronize()
            timers["s"] += time.perf_counter() - t0
            timers["calls"] += 1
            return r
        setattr(DC, name, timed)

    for name in ("forces", "project", "adjust_positions"):
        wrap(name)


def run(steps):
    kw = dict(ensemble=NVT(Bussi(tau=40.0)), constraints=cons, timestep=a.dt, skin=0.4, seed=3, log_interval=10)
    if a.ref:
        kw["noise"] = "hash"
    else:
        kw["domains"] = "auto"
    timers.update(calls=0, s=0.0)
    t0 = time.perf_counter()
    r = MD(tm, **kw).run(at0.copy(), steps=steps, temperature=300.0)
    torch.cuda.synchronize()
    return r, time.perf_counter() - t0


run(5)  # compile and warm up
r_a, t_a = run(10)
c_a = dict(timers)
r_b, t_b = run(10 + a.steps)
c_b = dict(timers)
ok = not r_b.failed
if rank == 0:
    ms = 1e3 * (t_b - t_a) / a.steps
    rec = dict(tag=a.tag or ("ref" if a.ref else f"{a.backend}x{size}"), cons=a.cons, atoms=len(at0), constrained=len(touched),
               ranks=size, sparse=os.environ.get("TM_DD_CONS_SPARSE", "0"), steps=a.steps, step_ms=round(ms, 3),
               failed=bool(r_b.failed))
    if a.prof and not a.ref:
        n = (c_b["calls"] - c_a["calls"])
        rec.update(cons_calls_per_step=round(n / a.steps, 2),
                   cons_ms_per_step=round(1e3 * (c_b["s"] - c_a["s"]) / a.steps, 4))
    print("CONS " + json.dumps(rec), flush=True)
    if a.out:
        np.savez(a.out, x=r_b.atoms.positions, v=r_b.atoms.get_velocities(), cell=r_b.atoms.cell.array,
                 T=np.asarray(r_b.log["temperature"]))
if not a.ref:
    dist.destroy_process_group()

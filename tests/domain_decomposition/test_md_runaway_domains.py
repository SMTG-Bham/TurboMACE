"""MD with ``domains=`` stops a run whose atoms outrun the integrator while energies and forces stay finite (#387).

The limit is the batched driver's (``turbomace.md.driver._RUNAWAY_STEP``, 10 A of ``|v| dt`` in one step, #382). The
ranks reduce the largest ``|v| dt`` together with the skin check they already reduce every step, so all of them stop at
the same step: ``MD(..., domains=)`` returns ``failed=True`` with a warning, ``run_md`` raises ``FloatingPointError``.
Before, 216 H2O with MACE-MP-0 at 3 fs with hydrogen mass repartitioning ran over one and two domains to 1e13-1e17 K
with ``failed=False``.

CPU: ``run_md`` on a one-rank stand-in domain (as ``test_run_md.py``) with an inverted spring: finite energy, |v|
growing as ``exp(t sqrt(|k|/m))``. CUDA: gloo ranks sharing the GPU, a synthetic MACE water box heated by a Langevin
thermostat aimed at 3e7 K, with one and two domains.
"""

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import turbomace.md.driver as drv
from turbomace import _core
from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.md import run_md
from turbomace.domain_decomposition.system import DistributedAtoms
from turbomace.md import NVE


class _Inverted:
    """One rank, no ghosts, no rebuilds (an infinite skin): atoms pushed away from 1 A by ``k < 0``."""

    def __init__(self, k=-50.0):
        self.grid = Grid(np.eye(3) * 100, 1, 1.0)
        self.skin, self.stats, self.k = math.inf, {}, k
        self.comm = SimpleNamespace(rank=0, allreduce=lambda value, op=None: None)
        self.atoms = DistributedAtoms(
            self.grid, 0, torch.arange(2), torch.tensor([[1.2, 1.0, 1.1], [0.9, 1.3, 1.0]], dtype=torch.float64),
            torch.ones(2, dtype=torch.int64), torch.tensor([1.0, 4.0], dtype=torch.float64),
            velocities=torch.tensor([[0.02, -0.01, 0.03], [0.01, 0.04, -0.02]], dtype=torch.float64))

    def build(self):
        pass

    def reset_timing(self):
        pass

    def update_ghosts(self):
        pass

    def compute(self, forces, stress):
        d = self.atoms.positions - 1.0
        return {"energy": float(0.5 * self.k * (d**2).sum()), "forces": -self.k * d}


def _failing_step(limit=None, monkeypatch=None):
    if limit is not None:
        monkeypatch.setattr(drv, "_RUNAWAY_STEP", limit)
    rows = []
    with pytest.raises(FloatingPointError, match=r"MD step (\d+): the simulation blew up \(an atom moved .* in one "
                                                 r"step, more than .* A, with finite energies") as info:
        run_md(_Inverted(), 200, timestep=1.0, ensemble=NVE(), log_interval=1, callback=lambda *r: rows.append(r))
    step = int(str(info.value).split("MD step ")[1].split(":")[0])
    assert [r[0] for r in rows] == list(range(1, step)) and all(math.isfinite(r[1]) for r in rows)
    return step


def test_run_md_stops_a_fast_run(monkeypatch):
    """run_md raises at the step whose atoms first move more than the batched driver's limit; with the limit off the
    same run goes on with finite energies (the hole of #387)."""
    step = _failing_step()
    assert 3 < step < 50
    later = _failing_step(10 * drv._RUNAWAY_STEP, monkeypatch)  # the domain driver reads the shared constant
    assert later > step
    monkeypatch.setattr(drv, "_RUNAWAY_STEP", math.inf)
    log = run_md(_Inverted(), 60, timestep=1.0, ensemble=NVE(), log_interval=1)
    assert len(log) == 60 and all(math.isfinite(r[1]) for r in log)


def test_skin_rule_without_dt_is_unchanged():
    """Relaxation's skin rule (no velocities) carries no speed and never raises it."""
    from turbomace.domain_decomposition.execution import SkinRule

    dom = _Inverted()
    dom.atoms.velocities = None
    rule = SkinRule(dom, 5.0)
    assert rule.dt is None and rule.due() is False


# ---------------------------------------------------------------- CUDA: gloo ranks sharing the GPU

def _water(n=5, spacing=3.1, seed=0):
    from ase import Atoms
    from ase.build import molecule
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    rng = np.random.default_rng(seed)
    out = Atoms(cell=np.eye(3) * n * spacing, pbc=True)
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                w = molecule("H2O")
                w.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COP")
                w.translate(np.array([ix, iy, iz]) * spacing + spacing / 2 - w.get_center_of_mass())
                out += w
    MaxwellBoltzmannDistribution(out, temperature_K=300.0, rng=np.random.default_rng(1))
    return out


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import warnings

    import torch.distributed as dist

    import turbomace.md.driver as d
    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md
    from turbomace.md import MD, NVT, Langevin

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    kw = dict(ensemble=NVT(Langevin(0.01)), timestep=1.0, log_interval=1, seed=11, skin=0.5, noise="hash")
    res = {}
    ck = os.path.join(out_dir, f"ck{size}")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = MD(tm, domains="auto", **kw).run(_water(), temperature=3e7, steps=200, checkpoint_dir=ck,
                                             checkpoint_interval=5)
    res["md"] = dict(failed=bool(r.failed), steps=int(r.steps), dims=list(r.domain.grid.dims),
                     energy_finite=bool(np.isfinite(r.log["energy"]).all()),
                     warnings=[str(w.message) for w in rec if "blew up" in str(w.message)])
    latest = os.path.join(ck, "latest")
    res["md"]["latest"] = open(latest).read().strip() if os.path.exists(latest) else None
    at = _water()
    grid = Grid(at.cell.array, size, tm.r_max + 0.5)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    da.velocities = torch.as_tensor(at.get_velocities(), dtype=torch.float64, device=dev)[da.ids]
    try:
        run_md(DomainSystem(tm, da, Comm(), skin=0.5), 200, timestep=1.0, ensemble=NVT(Langevin(0.01)),
               temperature=3e7, seed=11)
        res["run_md"] = "returned"
    except FloatingPointError as exc:
        res["run_md"] = str(exc)
    # a healthy run is the same with the limit as without it (the reduction adds a value, nothing else)
    healthy = []
    for limit in (d._RUNAWAY_STEP, math.inf):
        d._RUNAWAY_STEP = limit
        h, st = MD(tm, domains="auto", **kw).run(_water(), temperature=300.0, steps=40, return_stats=True)
        healthy.append((h, st))
    d._RUNAWAY_STEP = 10.0
    (a, sa), (b, sb) = healthy
    res["healthy_same"] = bool(not a.failed and np.array_equal(a.atoms.positions, b.atoms.positions)
                               and np.array_equal(a.atoms.get_velocities(), b.atoms.get_velocities())
                               and all(np.array_equal(a.log[f], b.log[f], equal_nan=True) for f in a.log.dtype.names)
                               and sa.rebuilds == sb.rebuilds)
    with open(os.path.join(out_dir, f"p{size}-rank{rank}.json"), "w") as f:
        json.dump(res, f)
    dist.destroy_process_group()


@pytest.mark.cuda
def test_fast_run_over_domains_fails_on_every_rank(tmp_path):
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and a device")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)).save(path)
    got = {}
    for size in (1, 2):
        mp.start_processes(_worker, args=(size, 29700 + size + (os.getpid() % 90), path, str(tmp_path)),
                           nprocs=size, start_method="spawn")
        got[size] = [json.load(open(tmp_path / f"p{size}-rank{r}.json")) for r in range(size)]
    steps = {g["md"]["steps"] for rows in got.values() for g in rows}
    assert len(steps) == 1, got  # every rank, one or two domains, the same step
    (step,) = steps
    assert 1 < step < 200
    for size, rows in got.items():
        for g in rows:
            md = g["md"]
            assert md["failed"] and md["energy_finite"], g
            assert md["warnings"] and f"blew up at step {step + 1} (an atom moved" in md["warnings"][0]
            # the checkpoints stop at the last multiple of 5 before the failing step (nothing written for it)
            assert md["latest"] == (f"step{(step // 5) * 5:010d}" if step >= 5 else None), md
            assert g["run_md"].startswith("MD step ") and "an atom moved" in g["run_md"], g
            assert g["healthy_same"]
        assert {g["run_md"] for g in rows} == {rows[0]["run_md"]}  # every rank raised the same error
    assert got[2][0]["md"]["dims"] != [1, 1, 1]

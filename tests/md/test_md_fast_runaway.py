"""A structure whose atoms outrun the integrator while its energies and forces stay finite finishes as failed (#382).

In #364, 216 H2O with MACE-MP-0 medium (fp32) at 3 fs with hydrogen mass repartitioning heated from 300 K to about
1e7 K in 60 steps and to 1e13 K in 80, with finite energies throughout, and ran its 50 ps with ``failed=False``. The
stand-in here is an inverted oscillator: every atom of one element is pushed away from its site by a negative spring,
so positions and velocities grow as ``exp(t sqrt(|k|/m))`` while energy and forces stay finite. The driver marks a
structure failed when an atom moves more than ``_RUNAWAY_STEP`` (10 A) in one step. On CUDA a MACE engine's structure
is heated by a Langevin thermostat aimed at 3e7 K instead.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atom, Atoms, units

import turbomace.md.driver as drv
from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import MD, NVE, NVT, Bussi, Langevin

torch.set_default_dtype(torch.float64)

SPACING = 6.0  # A between neighbouring sites: no neighbour pairs within r_max + skin


class Springs:
    """A TurboMACE stand-in: atom ``i`` of every structure is held at ``(SPACING i, 0, 0)`` by a spring of constant
    ``k[Z]`` (eV/A^2), negative for an element whose atoms run away; no neighbour pairs."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = 0.1

    def __init__(self, k):
        self.engine = SimpleNamespace(set_present_elements=lambda els: None)
        self.k = torch.zeros(119)
        for z, v in k.items():
            self.k[z] = v

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        s = system.long()
        counts = torch.bincount(s, minlength=n_systems)
        start = torch.cumsum(counts, 0) - counts
        idx = torch.arange(len(positions)) - start[s]
        d = positions.clone()
        d[:, 0] -= SPACING * idx.to(d.dtype)
        k = self.k[species.long()]
        out = {"energy": positions.new_zeros(n_systems).index_add(0, s, 0.5 * k * (d * d).sum(1)),
               "forces": -k[:, None] * d}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3))
        return out


MODEL = {18: 2.0, 10: -200.0}  # argon held, neon pushed out: |v| grows by about exp(0.31) per fs


def sites(n, symbol):
    pos = np.zeros((n, 3))
    pos[:, 0] = SPACING * np.arange(n)
    return Atoms(symbol * n, positions=pos, cell=[SPACING * n + 20, 20, 20], pbc=False)


ENSEMBLES = {"nve": NVE(), "langevin": NVT(Langevin(0.01)), "bussi": NVT(Bussi(50.0))}


def _run(ensemble, structures, ids, steps=60):
    md = MD(Springs(MODEL), ensemble=ENSEMBLES[ensemble], timestep=1.0, log_interval=1, seed=3, noise="hash")
    return md.run(structures, temperature=300.0, steps=steps, structure_ids=ids, return_stats=True)


def _same_log(a, b):
    return a.dtype == b.dtype and all(np.array_equal(a[f], b[f], equal_nan=True) for f in a.dtype.names)


def _no_failure_warning(record):
    return not [w for w in record if "blew up" in str(w.message)]


def test_without_the_check_the_run_ends_unflagged(monkeypatch):
    """The hole of #382: with the velocity test off, the neon structure ends 'healthy' with finite energies."""
    monkeypatch.setattr(drv, "_RUNAWAY_STEP", float("inf"))
    (r,), _ = _run("nve", [sites(8, "Ne")], [1], steps=40)
    assert not r.failed and np.isfinite(r.log["energy"]).all()
    assert np.linalg.norm(r.atoms.get_velocities(), axis=1).max() * units.fs > 100.0  # A per fs


@pytest.mark.parametrize("ensemble", sorted(ENSEMBLES))
def test_fast_structure_fails_alone(monkeypatch, ensemble):
    """The neon structure fails mid-run with a warning naming the reason, at the same step with one sync per step and
    with speculative chunks (which go back to their start and find the step one by one); the argon structure batched
    with it ends bit for bit where it ends alone, with its whole log."""
    out = {}
    for sync in ("1", "8"):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(an atom moved .* more than 10 A"):
            (ok, bad), st = _run(ensemble, [sites(8, "Ar"), sites(8, "Ne")], [0, 1])
        assert bad.failed and 5 < bad.steps < 60, bad.steps
        assert np.isfinite(bad.log["energy"]).all() and list(bad.log["step"]) == list(range(bad.steps + 1))
        assert not ok.failed and ok.steps == 60
        (alone,), _ = _run(ensemble, [sites(8, "Ar")], [0])
        assert np.array_equal(ok.atoms.positions, alone.atoms.positions)
        assert np.array_equal(ok.atoms.get_velocities(), alone.atoms.get_velocities())
        assert _same_log(ok.log, alone.log)
        out[sync] = (bad.steps, bad.log, st)
    assert out["1"][0] == out["8"][0]
    assert _same_log(out["1"][1], out["8"][1])
    assert out["8"][2].replays >= 1 and out["8"][2].host_syncs < out["1"][2].host_syncs


def test_too_fast_at_the_end_fails():
    """The final velocities are checked too (the last step's second half kick comes after its check): a run of no
    steps from velocities beyond the limit ends failed."""
    at = sites(8, "Ar")
    v = np.zeros((8, 3))
    v[3, 1] = 12.0 / units.fs  # 12 A per fs
    at.set_velocities(v)
    md = MD(Springs(MODEL), ensemble=NVE(), timestep=1.0, fix_com=False)
    with pytest.warns(UserWarning, match=r"structure\(s\) \[0\] blew up"):
        r = md.run(at, steps=0)
    assert r.failed and r.steps == 0


def test_input_too_fast_fails_at_once():
    """Input velocities beyond the limit: failed before the first step, the other structure unchanged."""
    md = MD(LJModel(), ensemble=NVE(), timestep=2.0, log_interval=5, seed=3, noise="hash")
    ok = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    wild = thermal_argon((2, 2, 2), 40.0, 2, 5.26)
    v = wild.get_velocities()
    wild.set_velocities(v * 20.0 / (np.linalg.norm(v, axis=1).max() * 2.0 * units.fs))  # 20 A per step
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(an atom moved 20 A"):
        res = md.run([ok, wild], temperature=40.0, steps=10, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 0 and not res[0].failed and res[0].steps == 10
    (alone,) = md.run([ok], temperature=40.0, steps=10, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)


@pytest.mark.parametrize("sync", ["1", "8"])
def test_legitimate_hot_runs_do_not_trip(monkeypatch, sync):
    """Hot but legitimate: a 10 keV hydrogen recoil through argon at 0.01 fs (0.14 A per step), two argon atoms put
    2.2 A apart (a 7 eV push in the first steps) at 2 fs, and hydrogen at 10,000 K at 1 fs. None fails; the same
    recoil at 1 fs (14 A per step) does."""
    monkeypatch.setenv("TM_MD_SYNC", sync)
    recoil = thermal_argon((3, 3, 3), 40.0, 1, 5.26)
    recoil.append(Atom("H", recoil.cell.diagonal() / 2 + [0.1, 0.2, 0.0]))  # an octahedral site, next to a row
    v = recoil.get_velocities()
    v[-1] = [np.sqrt(2 * 1e4 / recoil.get_masses()[-1]), 0.0, 0.0]  # 10 keV (ASE velocity units: sqrt(eV/amu))
    recoil.set_velocities(v)
    squeezed = thermal_argon((2, 2, 2), 40.0, 2, 5.26)
    squeezed.positions[1] = squeezed.positions[0] + [2.2, 0.0, 0.0]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        r = MD(LJModel(), ensemble=NVE(), timestep=0.01, fix_com=False, log_interval=50).run(
            recoil, steps=300, temperature=40.0)
        assert not r.failed
        assert np.linalg.norm(r.atoms.get_velocities(), axis=1).max() * 0.01 * units.fs > 0.05  # A per step
        r = MD(LJModel(), ensemble=NVE(), timestep=2.0, log_interval=5).run(squeezed, steps=200, temperature=40.0)
        assert not r.failed and r.log["kinetic"].max() > 2.0
        r = MD(Springs({1: 2.0}), ensemble=NVT(Langevin(0.01)), timestep=1.0, log_interval=50, seed=1).run(
            sites(64, "H"), steps=500, temperature=10000.0)
        assert not r.failed and r.log["temperature"][-5:].mean() > 5000
    assert _no_failure_warning(record)
    with pytest.warns(UserWarning, match="an atom moved"):
        r = MD(LJModel(), ensemble=NVE(), timestep=1.0, fix_com=False).run(recoil, steps=5, temperature=40.0)
    assert r.failed and r.steps == 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fast_structure_fails_alone(monkeypatch, precision):
    """A MACE engine on CUDA, speculative chunks and step graphs (the defaults): a copy of the structure heated by a
    thermostat aimed at 3e7 K fails at the step it does with one sync per step; the other structure keeps its
    trajectory bit for bit, and agrees with its run alone to rounding."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision=precision)
    ok = [a for a in sample_structures() if a.pbc.all()][0] * (2, 2, 2)
    md = MD(tm, ensemble=NVT(Langevin(0.01)), timestep=1.0, log_interval=1, seed=3, noise="hash")
    (ref,) = md.run([ok], temperature=300.0, steps=50, structure_ids=[0])
    ok.set_velocities(ref.atoms.get_velocities())
    hot = ok.copy()
    hot.set_velocities(ok.get_velocities())
    out = {}
    for sync in ("1", ""):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(an atom moved"):
            res, st = md.run([ok, hot], temperature=[300.0, 3e7], steps=100, structure_ids=[0, 1], return_stats=True)
        assert res[1].failed and 5 < res[1].steps < 100 and not res[0].failed and res[0].steps == 100
        assert np.isfinite(res[1].log["energy"]).all()
        out[sync] = (res, st)
    (a, sa), (b, sb) = out["1"], out[""]
    assert a[1].steps == b[1].steps and _same_log(a[1].log, b[1].log)
    assert np.array_equal(a[0].atoms.positions, b[0].atoms.positions)
    assert np.array_equal(a[0].atoms.get_velocities(), b[0].atoms.get_velocities())
    assert _same_log(a[0].log, b[0].log)
    (alone,) = md.run([ok], temperature=300.0, steps=100, structure_ids=[0])
    tol = 1e-9 if precision == "fp64" else 1e-4
    assert np.abs(b[0].atoms.positions - alone.atoms.positions).max() < tol

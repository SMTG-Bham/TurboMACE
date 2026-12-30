"""Multiple time stepping (``MD(model, fast_model=..., full_every=K)``) and the fit of the fast model."""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.constraints import FixAtoms

import turbomace
import turbomace.md.driver as driver
from support.devices import requires_cuda
from support.relax_helpers import LJModel, thermal_argon as argon
from turbomace.md import (HMA, LOG_DTYPE, MD, NPT, NVE, NVT, Berendsen, Bussi, CRescale, GJF, Langevin,
                          NoseHooverChain, fit_fast_model, sample_frames)
from turbomace.md.fast_model import _Basis

torch.set_default_dtype(torch.float64)


class SoftLJ(LJModel):
    """A fast model: most of the Lennard-Jones forces, and another energy."""

    def compute_torch(self, *args, **kw):
        return {k: 0.9 * v for k, v in super().compute_torch(*args, **kw).items()}


def _run(structures, every=3, model=None, fast=None, **kw):
    kw = dict(dict(ensemble=NVE(), timestep=2.0, steps=60, log_interval=6), **kw)
    return MD._run_with_options(structures, model or LJModel(), fast_model=fast or SoftLJ(), full_every=every,
                                return_stats=True, **kw)


def _forces(model, atoms):
    out = MD(model, ensemble=NVE()).run(atoms, steps=0)
    return out.atoms.get_forces()


def _impulse(atoms, every, steps, dt):
    """The impulse method with loops of its own."""
    full, fast = LJModel(), SoftLJ()
    x, v, m = atoms.copy(), atoms.get_velocities(), atoms.get_masses()[:, None]
    dt = dt * units.fs

    def forces(model):
        return _forces(model, x)

    slow, inner = forces(full) - forces(fast), forces(fast)
    for _ in range(steps // every):
        v = v + 0.5 * every * dt * slow / m
        for _ in range(every):
            v = v + 0.5 * dt * inner / m
            x.positions += dt * v
            inner = forces(fast)
            v = v + 0.5 * dt * inner / m
        slow = forces(full) - inner
        v = v + 0.5 * every * dt * slow / m
    return x.positions, v


def test_trajectory_is_that_of_the_impulse_method():
    at = argon(temperature=120)
    x, v = _impulse(at, 4, 24, 3.0)
    model, fast = LJModel(), SoftLJ()
    r, stats = _run(at, 4, model, fast, timestep=3.0, steps=24, log_interval=8)
    assert np.abs(r.atoms.positions - x).max() < 1e-12
    assert np.abs(r.atoms.get_velocities() - v).max() < 1e-12
    assert stats.full_evaluations == model.calls == 7 and fast.calls == 25


def test_one_step_between_evaluations_is_the_ordinary_run():
    at = argon(temperature=120)
    kw = dict(ensemble=NVT(Langevin(0.02)), timestep=2.0, log_interval=5, seed=4)
    a = MD(LJModel(), **kw).run(at, steps=40)
    b = MD(LJModel(), fast_model=SoftLJ(), full_every=1, **kw).run(at, steps=40)
    assert np.abs(a.atoms.positions - b.atoms.positions).max() < 1e-12
    for name in LOG_DTYPE.names:
        assert np.allclose(a.log[name], b.log[name], rtol=1e-10, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("constrained", [False, True])
def test_log_and_result_report_the_model(constrained):
    at = argon(temperature=120)
    if constrained:
        at.set_constraint(FixAtoms(indices=[0, 5]))
    r, _ = _run(at)
    now = MD(LJModel(), ensemble=NVE(), log_interval=1).run(r.atoms, steps=0)
    assert r.log["step"].tolist() == list(range(0, 61, 6))
    assert np.isclose(r.energy, now.energy, rtol=1e-12) and np.isclose(r.log["energy"][-1], now.energy, rtol=1e-12)
    assert np.isclose(r.log["pressure"][-1], now.log["pressure"][0], rtol=1e-9)
    assert np.allclose(r.atoms.get_forces(), now.atoms.get_forces(), atol=1e-12)
    assert np.allclose(r.atoms.get_stress(), now.atoms.get_stress(), atol=1e-12)
    assert np.allclose(r.log["fast_error"], 0.1, atol=1e-12)
    if constrained:
        assert np.array_equal(r.atoms.positions[[0, 5]], at.positions[[0, 5]])


def test_energy_is_conserved_to_second_order():
    """A quarter of the energy error at half of every step, and no drift."""
    at = argon(temperature=60)
    scatter = []
    for dt in (4.0, 2.0):
        r, _ = _run(at, 3, timestep=dt, steps=int(4800 / dt), log_interval=3)
        e = r.log["conserved"]
        assert abs(np.polyfit(np.arange(len(e)), e, 1)[0]) * len(e) < 3 * e.std() + 1e-9
        scatter.append(e.std())
    assert 3.0 < scatter[0] / scatter[1] < 5.0


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin(0.02)), NVT(NoseHooverChain(50.0)), NVT(Bussi(100.0)),
                                      NVT(Berendsen(100.0))], ids=lambda e: type(e.components[0]).__name__
                         if e.components else "NVE")
def test_replayed_chunks_keep_the_phase(monkeypatch, ensemble):
    """Rebuilds and undone chunks fall on any step of the cycle; the trajectory is that of one sync per step."""
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    structures = [argon(temperature=120, seed=s) for s in range(3)]
    out = []
    for sync in ("1", "11"):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        out.append(_run(structures, 4, ensemble=ensemble, timestep=4.0, steps=120, skin=0.25, log_interval=8,
                        trajectory_interval=5, seed=2))
    (a, sa), (b, sb) = out
    assert sb.replays > 0 and sa.rebuilds == sb.rebuilds > 4
    for x, y in zip(a, b):
        assert np.array_equal(x.atoms.positions, y.atoms.positions) and x.log.tobytes() == y.log.tobytes()
        assert np.array_equal(x.trajectory, y.trajectory)


def test_dropped_structure_leaves_the_others_unchanged():
    """The batch starts again inside a cycle without the structure that failed there."""
    class Fails(SoftLJ):
        def compute_torch(self, positions, species, system, *args, **kw):
            out = super().compute_torch(positions, species, system, *args, **kw)
            if self.calls > 14:
                out["forces"][species == 36] = float("nan")
            return out

    good, bad = argon(seed=1, temperature=100), argon(seed=3, temperature=100)
    bad.numbers[0] = 36
    r, _ = _run([good, bad], 4, fast=Fails(), steps=40, log_interval=4)
    alone, _ = _run(good, 4, steps=40, log_interval=4)
    assert r[1].failed and not r[0].failed
    assert np.abs(r[0].atoms.positions - alone.atoms.positions).max() < 1e-12


def test_continued_run_is_one_run():
    at = argon(temperature=100)
    kw = dict(ensemble=NVT(Langevin(0.02)), noise="hash", every=4, log_interval=4)
    whole, _ = _run(at, steps=40, **kw)
    first, _ = _run(at, steps=16, **kw)
    second, _ = _run(first.atoms, steps=24, first_step=16, **kw)
    assert np.abs(whole.atoms.positions - second.atoms.positions).max() < 1e-12


def test_unsupported_runs_are_refused():
    fast = SoftLJ()
    with pytest.raises(ValueError, match="needs a fast_model"):
        MD(LJModel(), full_every=2)
    for every in (0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="positive integer"):
            MD(LJModel(), fast_model=fast, full_every=every)
    with pytest.raises(ValueError, match="log_interval"):
        MD(LJModel(), fast_model=fast, full_every=4)
    for ensemble in (NVT(GJF(0.02)), NPT(Langevin(0.02), CRescale(pressure=0.0, compressibility=0.3))):
        with pytest.raises(NotImplementedError, match="fixed cell"):
            MD(LJModel(), fast_model=fast, full_every=2, ensemble=ensemble)
    for option in (dict(domains="auto"), dict(hma=HMA())):
        with pytest.raises(NotImplementedError, match="one device"):
            MD(LJModel(), fast_model=fast, full_every=2, **option)
    md = MD(LJModel(), fast_model=fast, full_every=2)
    with pytest.raises(ValueError, match="steps"):
        md.run(argon(), steps=3)
    with pytest.raises(ValueError, match="first_step"):
        md.run(argon(), steps=2, first_step=3)
    with pytest.raises(NotImplementedError, match="bias"):
        md.run(argon(), steps=2, bias=object())
    model = LJModel()
    with pytest.raises(ValueError, match="load it a second time"):
        MD(model, fast_model=model, full_every=2).run(argon(), steps=2)


def test_members_of_the_full_model_cannot_be_the_fast_model():
    a, b = LJModel(), SoftLJ()
    with pytest.raises(ValueError, match="load it a second time"):
        MD(turbomace.SumModel(a, b), fast_model=b, full_every=2).run(argon(), steps=2)
    # a second copy may be
    r = MD(turbomace.SumModel(a, b), fast_model=SoftLJ(), full_every=2).run(argon(), steps=2)
    assert not r.failed


def test_committee_logs_its_deviation_and_is_called_at_its_steps_only(monkeypatch):
    rng = np.random.default_rng(6)
    basis = _Basis([11, 17], 3, 5.0, "cpu")
    members, fast, at = [_member(basis, rng) for _ in range(2)], _member(basis, rng), _salt(rng, 0.05)
    full, calls = turbomace.Committee(members), []
    evaluate = type(members[0]).compute_torch
    monkeypatch.setattr(type(members[0]), "compute_torch", lambda m, *a, **k: calls.append(m) or evaluate(m, *a, **k))
    kw = dict(ensemble=NVE(), timestep=2.0, log_interval=4)
    r, stats = MD(full, fast_model=fast, full_every=4, skin=0.02, **kw).run(at, steps=24, temperature=300,
                                                                            return_stats=True)
    assert [sum(c is m for c in calls) for m in members] == [7, 7] and stats.full_evaluations == 7
    assert stats.rebuilds > 3 * 7  # each of the three has its own list
    first = MD(full, **kw).run(at, steps=0)
    assert r.log["force_dev"][0] == pytest.approx(first.log["force_dev"][0], rel=1e-12)
    assert (r.log["force_dev"] > 0).all()


def test_fast_error_of_an_atom_without_forces_is_zero():
    lone = Atoms("Ar", cell=[20.0] * 3, pbc=True)
    r = MD(LJModel(), fast_model=SoftLJ(), full_every=2, ensemble=NVE()).run(lone, steps=2, temperature=10)
    assert (r.log["fast_error"] == 0).all()


def test_sampling_needs_a_fixed_cell():
    ensemble = NPT(Bussi(100.0), CRescale(pressure=0.0))
    with pytest.raises(ValueError, match="fixed cell"):
        sample_frames(LJModel(), argon(), ensemble=ensemble)
    assert len(sample_frames(LJModel(), argon(), pairs=4, spacing=10.0, gap=2)) == 8


# ---------------------------------------------------------------- the fit

def _salt(rng, scale=0.1):
    at = bulk("NaCl", "rocksalt", a=5.4, cubic=True) * (2, 2, 2)
    at.positions += rng.normal(0, scale, at.positions.shape)
    return at


def _member(basis, rng):
    """A model that the fit can represent exactly, with a stable repulsion of its own (the fixed one)."""
    return turbomace.load(basis.program(torch.as_tensor(rng.normal(size=basis.unknowns) * 1e-3)), radial="exact")


@pytest.mark.parametrize("atoms", ["salt", "molecule"])
def test_program_evaluates_the_functions_of_the_fit(atoms):
    rng = np.random.default_rng(0)
    if atoms == "salt":
        at = _salt(rng, 0.15)
        at.numbers[::5] = 38
    else:
        at = Atoms("OH2CH3", rng.normal(size=(7, 3)) + 1.2 * np.arange(7)[:, None])
    basis = _Basis(sorted(set(at.numbers.tolist())), 4, 5.0, "cpu")
    x = torch.as_tensor(rng.normal(size=basis.unknowns)) * 1e-2
    fixed, fitted = (turbomace.load(p, radial="exact") for p in (basis.program(), basis.program(x)))
    expected = (basis.rows(at) @ x).numpy().reshape(-1, 3) * at.get_masses()[:, None] ** 0.5
    got = fitted.compute(at, stress=False)["forces"] - fixed.compute(at, stress=False)["forces"]
    assert np.abs(expected).max() > 0.1
    assert np.abs(got - expected).max() < 1e-11


@pytest.mark.parametrize("contacts", [0, 4])
def test_fit_recovers_a_model_of_its_own_form(contacts, tmp_path):
    rng = np.random.default_rng(1)
    basis = _Basis([11, 17], 3, 5.0, "cpu")
    model = _member(basis, rng)
    base = _salt(rng)
    frames = [base.copy() for _ in range(16)]
    for f in frames:
        f.positions += rng.normal(0, 0.1, f.positions.shape)
    fast = fit_fast_model(model, frames, cutoff=5.0, radial=3, ridge=1e-13, contacts=contacts)
    report = fast.program.meta["fast_fit"]
    assert report["pairs"] == 8 and report["unknowns"] == basis.unknowns
    assert report["force_error"] < 1e-4 and report["change_error"] < 1e-4
    test = _salt(rng)
    f = model.compute(test, stress=False)["forces"]
    assert np.abs(fast.compute(test, stress=False)["forces"] - f).max() < 1e-3 * np.abs(f).max()
    path = tmp_path / "fast.tmace"
    fast.program.save(path)
    assert turbomace.load(path).program.meta["fast_fit"] == report


def test_fitted_model_runs_from_its_file(tmp_path):
    """Sample, fit, save and integrate, for a model that the fast form can only approximate."""
    rng = np.random.default_rng(2)
    big = _Basis([11, 17], 6, 6.0, "cpu")
    model = _member(big, rng)
    at = _salt(rng, 0.05)
    frames = sample_frames(model, at, temperature=300, timestep=2.0, pairs=6, spacing=10)
    assert len(frames) == 12
    assert 0 < np.abs(frames[1].positions - frames[0].positions).max() < 0.2
    fast = fit_fast_model(model, frames, cutoff=5.0, radial=4)
    path = tmp_path / "fast.tmace"
    fast.program.save(path)
    md = MD(model, fast_model=path, full_every=3, ensemble=NVE(), timestep=2.0, log_interval=3)
    r, r2 = md.run(at, steps=30), md.run(at, steps=30)
    assert not r.failed and np.array_equal(r.atoms.positions, r2.atoms.positions)
    assert r.log["fast_error"].max() < 0.5


def test_fit_refuses_unusable_frames():
    model = _member(_Basis([11, 17], 3, 5.0, "cpu"), np.random.default_rng(3))
    at = _salt(np.random.default_rng(3))
    with pytest.raises(ValueError, match="four pairs"):
        fit_fast_model(model, [at] * 6)
    with pytest.raises(ValueError, match="do not change"):
        fit_fast_model(model, [at] * 8)
    with pytest.raises(ValueError, match="same atoms"):
        fit_fast_model(model, [at, at[1:]] * 4)
    with pytest.raises(ValueError, match="unknowns"):
        fit_fast_model(model, [Atoms(range(1, 13), np.eye(12)[:, :3] * 9)] * 8, radial=11)
    with pytest.raises(ValueError, match="1 to 11"):
        fit_fast_model(model, [at] * 8, radial=12)
    with pytest.raises(ValueError, match="spacing"):
        sample_frames(model, at, spacing=3, gap=3)


# ---------------------------------------------------------------- CUDA

@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_step_graphs_and_the_cpu_agree(monkeypatch, precision):
    """The captured steps give the eager trajectory, and both the CPU's."""
    rng = np.random.default_rng(4)
    at = _salt(rng, 0.05)
    programs = [_Basis([11, 17], p, c, "cpu") for p, c in ((6, 6.0), (4, 5.0))]
    programs = [b.program(torch.as_tensor(rng.normal(size=b.unknowns) * 1e-3)) for b in programs]
    out = {}
    for name, device, env in (("cpu", "cpu", "1"), ("eager", "cuda", "0"), ("graph", "cuda", "1")):
        monkeypatch.setenv("TM_MD_GRAPH", env)
        full, fast = (turbomace.load(p, device=device, precision=precision) for p in programs)
        out[name] = MD(full, fast_model=fast, full_every=4, ensemble=NVE(), timestep=2.0, log_interval=8).run(
            at, steps=64, temperature=300, return_stats=True)
    assert out["graph"][1].graph_steps > 0 and out["eager"][1].graph_steps == 0
    assert out["graph"][1].full_evaluations >= 17
    tol = 1e-8 if precision == "fp64" else 1e-3
    for other in ("eager", "graph"):
        assert np.abs(out["cpu"][0].atoms.positions - out[other][0].atoms.positions).max() < tol
        assert np.allclose(out["cpu"][0].log["conserved"], out[other][0].log["conserved"], atol=10 * tol)


@requires_cuda
@pytest.mark.cuda
def test_cuda_fit_is_the_cpu_fit():
    rng = np.random.default_rng(5)
    basis = _Basis([11, 17], 5, 6.0, "cpu")
    program = basis.program(torch.as_tensor(rng.normal(size=basis.unknowns) * 1e-3))
    base = _salt(rng)
    frames = [base.copy() for _ in range(8)]
    for f in frames:
        f.positions += rng.normal(0, 0.1, f.positions.shape)
    a, b = (fit_fast_model(turbomace.load(program, device=d), frames, cutoff=5.0, radial=3).compute(base)
            for d in ("cpu", "cuda"))
    assert np.abs(a["forces"] - b["forces"]).max() < 1e-5 * np.abs(a["forces"]).max()

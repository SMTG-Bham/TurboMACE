"""Safety and integration contracts for opt-in quartic MD."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.constraints import FixAtoms

from turbomace.md import MDResult, QuarticNVE
from turbomace.md.quartic import _check_atoms, _initial_velocity, _reference


def _ideal():
    return bulk("Si", "diamond", a=5.43, cubic=True) * 8


@pytest.mark.parametrize("change", ["size", "species", "mass", "cell", "pbc", "constraint", "order", "position"])
def test_reference_guards(change):
    a = _ideal()
    if change == "size":
        a = a[:-1]
    elif change == "species":
        a.numbers[-1] = 32
    elif change == "mass":
        a.set_masses(np.full(len(a), 28.))
    elif change == "cell":
        a.cell[1, 0] += .0001
    elif change == "pbc":
        a.pbc[2] = False
    elif change == "constraint":
        a.set_constraint(FixAtoms(indices=[0]))
    elif change == "order":
        a.positions[[0, 1]] = a.positions[[1, 0]]
    else:
        a.positions[-1, 0] += 1e-5
    with pytest.raises(ValueError):
        _reference(a)


def test_potential_contract_before_gpu_work():
    model = SimpleNamespace(is_cuda=True, precision="fp64", r_max=6., dispersion=None,
                            radial="spline", spline_tol=1.e-7,
                            program=SimpleNamespace(tensors={}, ops=[], meta={"atomic_numbers": [14]}))
    for attr, value in [("precision", "fp64"), ("precision", "mixed"), ("is_cuda", False)]:
        setattr(model, attr, value)
        with pytest.raises(ValueError, match="MPA-0"):
            QuarticNVE(model, _ideal())


def test_public_setup_recovers_a_harmonic_crystal_on_cpu(monkeypatch):
    """Keep the full 8³ force construction and replace device work and fitting."""
    import torch
    from turbomace.md import _quartic as fit, quartic

    ideal = _ideal()
    program = SimpleNamespace(tensors={}, ops=[], meta={"atomic_numbers": [14]})
    model = SimpleNamespace(is_cuda=True, device=-1, precision="fp64", r_max=6., dispersion=None,
                            radial="spline", spline_tol=1.e-7, program=program,
                            species_of=lambda z: np.zeros_like(z, dtype=np.int32),
                            device_graph=lambda graph, **kw: SimpleNamespace(),
                            compute_graph=lambda graph, **kw: {"forces": ideal.positions - graph.positions})
    monkeypatch.setattr(quartic, "_MPA0", quartic._fingerprint(program))
    monkeypatch.setattr(fit, "tensor", torch.from_numpy)

    def zero_correction(received, unit):
        assert received is model and unit * 8 == ideal
        shells = len(fit.Radial(model, unit * 4).counts)
        return {3: torch.zeros(144, 12, dtype=torch.double)}, torch.zeros(shells, fit.DEGREES, dtype=torch.double)

    def capture(force, steps, x, mass, dt):
        assert steps == 8 and dt == 1.
        np.testing.assert_array_equal(x, ideal.positions)
        np.testing.assert_array_equal(mass[:, 0], ideal.get_masses())
        u = torch.from_numpy(np.random.default_rng(91).normal(0, .02, x.shape))
        torch.testing.assert_close(force(u), -u, rtol=1e-10, atol=1e-12)
        return force

    monkeypatch.setattr(fit, "fit_correction", zero_correction)
    monkeypatch.setattr(fit, "capture_interval", capture)
    split = QuarticNVE(model, ideal)
    assert split._ideal == ideal and callable(split._advance)


def test_velocity_and_initial_coverage_guards():
    a = _ideal()
    with pytest.raises(ValueError, match="velocities"):
        _initial_velocity(a)
    v = np.zeros_like(a.positions)
    for speed in (0., np.nan, np.inf, 20.):
        v[:2, 1] = [speed, -speed]
        a.set_velocities(v)
        with pytest.raises(ValueError):
            _initial_velocity(a)
    a.set_velocities(np.ones_like(v) * .01)
    with pytest.raises(ValueError, match="centre-of-mass"):
        _initial_velocity(a)
    for shift in (.999, 1., np.nan):
        a.positions[0, 0] = shift
        if shift < 1:
            _check_atoms(a, _ideal())
        else:
            with pytest.raises(ValueError, match="fixed list"):
                _check_atoms(a, _ideal())


def test_runtime_stops_on_nonfinite_output_excursion_or_drift():
    d = QuarticNVE.__new__(QuarticNVE)
    a = _ideal()
    d._mass = a.get_masses()[:, None]
    d._advance = lambda q, v: (q, v)
    for case, message in [("force", "forces"), ("energy", "excursion"), ("spike", "excursion"),
                          ("stress", "stress"), ("drift", "drift")]:
        step = iter(range(376))

        def full(x, *, virial):
            i = next(step)
            e = dict(force=0., energy=np.nan, spike=float(i == 10), stress=0., drift=i*.0005)
            return dict(energy=np.array(e[case]), forces=np.full_like(x, np.nan if case == "force" else 0.),
                        dE_dstrain=np.full((1, 3, 3), np.nan if case == "stress" else 0.))

        d._full = full
        with pytest.raises(FloatingPointError, match=message):
            d._integrate(a.copy(), np.zeros_like(a.positions), 375, None)


@pytest.mark.cuda
@pytest.mark.skipif(not os.getenv("TM_TEST_QUARTIC_MODEL"), reason="requires MPA-0 medium export")
def test_real_split_restart_observer_and_reversal(cuda_device):
    from turbomace import load

    model = load(os.environ["TM_TEST_QUARTIC_MODEL"], device="cuda", precision="fp64")
    a = _ideal()
    driver = QuarticNVE(model, a)
    assert driver.outer_fs == 8 and driver.inner_fs == 1
    v = np.random.default_rng(78).normal(0, .013, a.positions.shape)
    v -= v.mean(0)
    a.set_velocities(v)
    original = a.copy()
    for steps in (-1, 0, 1.5, True, 2**64):
        with pytest.raises(ValueError, match="steps"):
            driver.run(a, steps=steps)

    def interrupt(i, x, v):
        with pytest.raises(RuntimeError, match="concurrently"):
            driver.run(a, steps=1)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        driver.run(a, steps=1, observe=interrupt)
    snapshots = []

    def observe(i, x, v):
        snapshots.append(i)
        x.fill(np.nan)
        v.fill(np.nan)

    r = driver.run(a, steps=12, observe=observe)
    assert isinstance(r, MDResult) and not r.failed
    np.testing.assert_array_equal(a.positions, original.positions)
    np.testing.assert_array_equal(a.get_velocities(), original.get_velocities())
    np.testing.assert_array_equal(r.log["step"], snapshots)
    assert len(snapshots) == 13 and r.energy == r.atoms.get_potential_energy()
    ref = model.compute(r.atoms, skin=0.)
    np.testing.assert_allclose(r.atoms.get_forces(), ref["forces"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(r.atoms.get_stress(voigt=False), ref["stress"], atol=1e-10, rtol=0)
    part = driver.run(a, steps=5)
    rest = driver.run(part.atoms, steps=7)
    np.testing.assert_allclose(rest.atoms.positions, r.atoms.positions, atol=1e-10, rtol=0)
    np.testing.assert_allclose(rest.atoms.get_velocities(), r.atoms.get_velocities(), atol=1e-10, rtol=0)
    r.atoms.set_velocities(-r.atoms.get_velocities())
    back = driver.run(r.atoms, steps=12)
    np.testing.assert_allclose(back.atoms.positions, a.positions, atol=1e-10, rtol=0)
    np.testing.assert_allclose(back.atoms.get_velocities(), -a.get_velocities(), atol=1e-10, rtol=0)


def test_program_identity_includes_coefficients_and_operations():
    from turbomace.md.quartic import _fingerprint

    weights = np.arange(12, dtype=np.float64).reshape(3, 4)
    meta = {"atomic_numbers": [14, 32]}
    linear = SimpleNamespace(op="linear", name="lift")
    program = SimpleNamespace(tensors={"w": weights, "b": weights[0]}, ops=[linear], meta=meta)
    expected = _fingerprint(program)
    program.tensors = {"b": weights[0], "w": np.asfortranarray(weights)}
    assert _fingerprint(program) == expected
    program.tensors["w"][1, 1] += 1
    assert _fingerprint(program) != expected
    program.tensors["w"][1, 1] -= 1
    linear.op = "gate"
    assert _fingerprint(program) != expected
    linear.op = "linear"
    meta["atomic_numbers"].reverse()
    assert _fingerprint(program) != expected


def test_outer_integrator_free_motion_and_virial():
    import threading
    from ase import units

    d = QuarticNVE.__new__(QuarticNVE)
    atoms = _ideal()
    d._mass = atoms.get_masses()[:, None]
    d._ideal = atoms.copy()
    d._lock = threading.Lock()
    d._device = -1  # torch.cuda.device(-1) is a no-op for the analytic reference
    x = atoms.get_positions()
    v = np.zeros_like(x)
    v[:2, 0] = [.002, -.002]
    dt = d.outer_fs * units.fs
    d._advance = lambda q, w: (q + dt * w, w)
    calls, observations = [], []
    stress = np.diag([.1, .2, .3])

    def full(q, *, virial):
        calls.append(virial)
        out = dict(energy=np.array(-1.), forces=np.zeros_like(q))
        if virial:
            out["dE_dstrain"] = (stress * atoms.get_volume())[None]
        return out

    def observe(i, q, w):
        observations.append(i)
        np.testing.assert_allclose(q, x + i * dt * v, atol=1e-12)
        q.fill(np.nan)
        w.fill(np.nan)

    d._full = full
    atoms.set_velocities(v)
    for steps in (-1, 0, 1.5, True, 2**64):
        with pytest.raises(ValueError, match="steps"):
            d.run(atoms, steps=steps)
    with pytest.raises(TypeError, match="callable"):
        d.run(atoms, steps=1, observe=1)

    def interrupt(i, q, w):
        with pytest.raises(RuntimeError, match="concurrently"):
            d.run(atoms, steps=1)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        d.run(atoms, steps=1, observe=interrupt)
    result = d.run(atoms, steps=5, observe=observe)
    np.testing.assert_array_equal(atoms.positions, x)
    assert observations == list(range(6))
    assert calls == [False] * 6 + [True]
    np.testing.assert_allclose(result.atoms.positions, x + 5 * dt * v, atol=1e-12)
    np.testing.assert_allclose(result.atoms.get_stress(voigt=False), stress)
    np.testing.assert_allclose(result.log["conserved"], -1. + .5 * (d._mass * v**2).sum())


def test_analytic_fit_on_cpu(monkeypatch):
    """Fit a known bond force, then test on a held-out displacement."""
    import torch
    from turbomace.md import _quartic as core

    monkeypatch.setattr(core, "tensor", torch.as_tensor)
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms = unit * 4

    class CrystalModel:
        r_max = 6.

        @staticmethod
        def species_of(z):
            return np.zeros_like(z, dtype=np.int32)

        @staticmethod
        def device_graph(host, *, repeated):
            assert not repeated
            return SimpleNamespace(positions=None)

        @staticmethod
        def compute_graph(graph, *, forces, virial):
            u = graph.positions - atoms.positions
            # Harmonic response couples neighbouring cells along the last
            # repeat axis. Include a nonlinear term on one bond per atom.
            cells = u.reshape(4, 4, 4, 24)
            linear = np.roll(cells, 1, 2) + np.roll(cells, -1, 2) - 3 * cells
            return {"forces": linear.reshape(u.shape) + nonlinear(u)}

    model = CrystalModel()
    local = core.Tetrahedra(model, atoms)
    neighbour = local.nbr[:, 0].numpy()

    def nonlinear(u):
        result = np.zeros_like(u)
        result[:, 0] = (u[neighbour, 0] - u[:, 0])**3
        return result

    # Retain the first independent monomial of each degree so the test
    # exercises the same normal equations without a large dense solve.
    derivatives = core.derivatives
    monkeypatch.setattr(core, "derivatives", lambda d: [(a[:1], b[:1]) for a, b in derivatives(d)])
    full = core.force_evaluator(model, atoms)
    samples = list(core.training(full, atoms))
    assert len(samples) == 192 and full.peak < 1.
    monkeypatch.setattr(core, "training", lambda full, atoms: samples[:6])
    params = core.fit_correction(model, unit)
    add = core.correction(local, core.Radial(model, atoms), params)
    u = np.random.default_rng(7).normal(0, .025, atoms.positions.shape)
    np.testing.assert_allclose(add(torch.as_tensor(u)), nonlinear(u), atol=1e-8)
    assert core.check_fit(add, (atoms.positions + u, None), atoms.positions) < 1e-8

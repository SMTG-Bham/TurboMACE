"""Conservation and independence checks for the liquid force-split benchmark."""

import json

from ase import Atoms
import numpy as np
import pytest

from bench.liquid_mts import PairPotential, Trajectory, _component_spectrum, diagnostic, main


@pytest.fixture
def dimer():
    """A stretching dimer that crosses a periodic boundary, with a known cubic repulsion."""
    atoms = Atoms("OH", cell=(8., 8., 8.), pbc=True)
    x = np.zeros((64, 2, 3))
    r = np.linspace(.3, 3., len(x))
    x[:, 0, 0] = 7.9
    x[:, 1, 0] = r - .1
    f = np.zeros_like(x)
    f[:, 1, 0] = (3. - r)**3
    f[:, 0, 0] = -f[:, 1, 0]
    return Trajectory(atoms, .5, x, f)


def test_radial_fit_conserves_energy_and_momentum(dimer):
    fit = PairPotential(dimer.atoms, 3., intervals=12).fit([dimer], ridge=1.e-12)
    for r in (.75, 1., 1.23, 2.8, 3., 3.1):
        x = np.array([[7.9, 0., 0.], [r * .6 - .1, r * .8, 0.]])
        energy, force = fit(x)
        np.testing.assert_allclose(energy, max(0., 3. - r)**4 / 4, atol=1.e-8)
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-14)
        for d in range(3):
            dx = np.zeros_like(x)
            dx[1, d] = 1.e-5
            fd = (fit(x-dx)[0] - fit(x+dx)[0]) / 2.e-5
            assert force[1, d] == pytest.approx(fd, abs=1.e-8)
    row, residual = diagnostic(fit, dimer)
    assert row["residual_rms"] < 1.e-8 and row["change_rms_ratio"] < 1.e-8
    assert residual["residual"].shape == dimer.positions.shape


def test_no_difference_across_trajectories(dimer):
    # With strong weighting, joining the two different series changes the fit.
    a = Trajectory(dimer.atoms, .5, dimer.positions[:25], dimer.forces[:25])
    b = Trajectory(dimer.atoms, .5, dimer.positions[:25], 2 * dimer.forces[:25])
    outer = PairPotential(dimer.atoms, 3., 12).fit([a, b], change_weight=20.)
    rev = Trajectory(b.atoms, .5, b.positions[::-1], b.forces[::-1])
    check = PairPotential(dimer.atoms, 3., 12).fit([a, rev], change_weight=20.)
    for x in a.positions:
        np.testing.assert_allclose(outer(x)[1], check(x)[1], atol=1.e-9)


@pytest.mark.parametrize("n", [63, 64])
def test_component_power_and_linear_autocorrelation(n):
    x = np.zeros((n, 2, 3))
    x[:, 1, 0] = np.cos(2 * np.pi * np.arange(n) * 7 / n)
    x[:, 0, 2] = np.sin(2 * np.pi * np.arange(n) * 11 / n)
    power, acf = _component_spectrum(x)
    window = np.hanning(n)[:, None, None]
    np.testing.assert_allclose(power.sum(axis=0), ((x * window)**2).sum(axis=0) / (window**2).sum())
    assert power[:, 1, 0].argmax() == 7 and power[:, 0, 2].argmax() == 11
    assert not acf[:, 1, 1].any()
    y = x[:, 0, 2]
    expected = [y[:n-lag] @ y[lag:] / (y @ y) for lag in range(n//2)]
    np.testing.assert_allclose(acf[:, 0, 2], expected, atol=1.e-14)


def test_file_split_and_output_guards(dimer, tmp_path, capsys):
    def save(name, start, dt=.5):
        path = tmp_path / name
        np.savez(path, positions=dimer.positions[start:], forces=dimer.forces[start:], numbers=dimer.atoms.numbers,
                 cell=dimer.atoms.cell.array, dt_fs=dt)
        return str(path)

    train = save("train.npz", 0)
    args = ["--train", train, "--cutoff", "3", "--output", str(tmp_path), "--test"]
    for bad in (train, save("copy.npz", 0), save("residual-0.npz", 1)):
        with pytest.raises(SystemExit):
            main([*args, bad])
    with pytest.raises(ValueError, match="dt_fs"):
        main([*args, save("wrong.npz", 1, 0)])
    main([*args, save("other.npz", 2)])
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 62 and report["change_weight"] == 4.
    with np.load(tmp_path / "residual-0.npz") as data:
        assert data["acf"].shape == (31, 2, 3)
        assert data["power"].shape == (32, 2, 3)


def test_minimum_image_and_topology_guards(dimer):
    with pytest.raises(ValueError, match="half"):
        PairPotential(dimer.atoms, 5.)
    fit = PairPotential(dimer.atoms, 3.).fit([dimer])
    with pytest.raises(ValueError, match="coincident"):
        fit(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="ordered"):
        fit.check(dimer.atoms[::-1])
    tilted = dimer.atoms.copy()
    tilted.cell[0, 1] = .2
    with pytest.raises(ValueError, match="orthorhombic"):
        PairPotential(tilted, 3.)


def test_symmetric_kicks_recover_verlet_and_reverse(dimer):
    from bench.liquid_mts import _integrate

    def full(x):
        return .5 * np.sum(x*x), -x

    def fast(x):
        return .2 * np.sum(x*x), -.4 * x

    state = dimer.atoms.copy()
    state.positions[0, 0] = .5
    state.set_velocities([[0., .1, 0.], [.1, 0., 0.]])
    start = state.copy()
    _, direct = _integrate(state, full, None, .5, 1, 32)
    for m in (1, 4):
        stats, forward = _integrate(state, full, fast, .5, m, 32 // m)
        assert stats["completed"] and stats["outer_steps"] == 32 // m
        if m == 1:
            for key in ("positions", "velocities", "total_ev"):
                np.testing.assert_allclose(forward[key], direct[key], atol=1.e-13, rtol=0)
        assert len(forward["positions"]) == 33 and len(forward["total_ev"]) == 32 // m + 1
        end = state.copy()
        end.positions[:] = forward["positions"][-1]
        end.set_velocities(-forward["velocities"][-1])
        _, backward = _integrate(end, full, fast, .5, m, 32 // m)
        np.testing.assert_allclose(backward["positions"][-1], start.positions, atol=1.e-14)
        np.testing.assert_allclose(backward["velocities"][-1], -start.get_velocities(), atol=1.e-14)
    assert state == start
    stats, _ = _integrate(state, full, fast, 100., 4, 32)
    assert not stats["completed"] and stats["outer_steps"] == 1 and stats["drift_mev_atom_ps"] is None


def test_repartitioned_start_has_no_translation_and_preserves_kinetic_energy():
    from ase.build import molecule
    from bench.liquid_mts import _start

    atoms = molecule("H2O")
    atoms.center(vacuum=3.)
    atoms.pbc = True
    x = np.repeat(atoms.positions[None], 4, axis=0)
    batch = Trajectory(atoms, .5, x, np.zeros_like(x))
    v = np.random.default_rng(1021).normal(size=atoms.positions.shape)
    original = _start(batch, v, None)
    heavy = _start(batch, v, 4.032)
    assert original.get_kinetic_energy() == pytest.approx(heavy.get_kinetic_energy())
    assert heavy.get_masses()[1] == pytest.approx(4.032)
    assert original.get_masses().sum() == pytest.approx(heavy.get_masses().sum())
    np.testing.assert_allclose(heavy.get_momenta().sum(axis=0), 0., atol=1.e-14)
    with pytest.raises(ValueError, match="velocities"):
        _start(batch, v[:1], None)



def test_nve_records_fit_sources_and_expected_trials(dimer, tmp_path, monkeypatch, capsys):
    import hashlib
    from types import SimpleNamespace

    import turbomace

    def compute(atoms, **kwargs):
        r = atoms.positions[1, 0] - atoms.positions[0, 0] + 8.
        f = np.zeros((2, 3))
        f[1, 0] = (3. - r)**3
        f[0] = -f[1]
        return {"energy": (3. - r)**4 / 4., "forces": f}

    monkeypatch.setattr(turbomace, "load", lambda *a, **k: SimpleNamespace(compute=compute))
    model = tmp_path / "test.tmace"
    model.write_bytes(b"test model id")
    train, test = [tmp_path / f"data-{i}.npz" for i in range(2)]
    for i, path in enumerate((train, test)):
        sl = slice(32*i, 32*(i+1))
        np.savez(path, positions=dimer.positions[sl], forces=dimer.forces[sl], dt_fs=.5,
                 numbers=dimer.atoms.numbers, cell=dimer.atoms.cell.array, velocities=np.zeros((2, 3)))
    args = ["--model", str(model), "--train", str(train), "--test", str(test), "--output", str(tmp_path),
            "--cutoff", "3", "--nve-fs", "8", "--inner-fs", ".25", "--full-ratios", "1", "2", "--ratios"]
    with pytest.raises(SystemExit):
        main([*args, "2", "2"])
    with pytest.raises(SystemExit):
        main([*args, "3"])
    with pytest.raises(SystemExit):
        main([*args, "2", "--model", str(tmp_path / "full-0-1.npz")])
    main([*args, "2", "4"])
    report = json.loads(capsys.readouterr().out)
    with np.load(tmp_path / "split-0-4.npz") as data:
        plan = str(data["study_json"])
        assert hashlib.sha256(plan.encode()).hexdigest() == report["study_sha256"]
        assert json.loads(plan)["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
        assert json.loads(plan)["full_ratios"] == [1, 2]
        assert json.loads(plan)["ratios"] == [2, 4]
        assert data["start"] == 0 and data["mode"] == "split" and data["ratio"] == 4
        assert len(data["positions"]) == 33 and len(data["velocities"]) == 9

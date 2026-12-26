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

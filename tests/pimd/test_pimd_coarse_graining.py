"""Centroid and single-replica force matching train different potentials."""

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import pimd
from turbomace.pimd.coarse_graining import (conditional_paths, export_centroid_forces, fit_replica_weights,
                                             harmonic_replica_force, replica_force_series, replica_mean_force)


class Trap(HarmonicTrap):
    def compute(self, frames, forces, stress):
        q = np.stack([a.positions for a in frames]) - self.centre.numpy()
        return {"energy": 0.5 * self.k0 * (q * q).sum((1, 2)), "forces": -self.k0 * q.reshape(-1, 3)}


def test_force_matching_checks_custom_fingerprint(tmp_path):
    class IdentifiedTrap(Trap):
        def checkpoint_fingerprint(self):
            return {"spring": self.k0}

    result = pimd(Atoms("H"), IdentifiedTrap(.7), beads=2, steps=1, trajectory_interval=1,
                  beads_in_trajectory=True)
    path = tmp_path / "labels.xyz"
    assert export_centroid_forces(path, result, IdentifiedTrap(.7)) == 2
    for model in (IdentifiedTrap(.2), Trap(.7)):
        with pytest.raises(ValueError, match="sampled potential"):
            export_centroid_forces(path, result, model)
        with pytest.raises(ValueError, match="sampled potential"):
            replica_force_series(result, model, np.ones(2))


def test_force_matching_rejects_misaligned_frames_before_writing(tmp_path):
    from dataclasses import replace

    model = Trap(.7)
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]])
    result = pimd(atoms, model, beads=2, steps=2, trajectory_interval=1, beads_in_trajectory=True)
    path = tmp_path / "labels.xyz"
    result.atoms.info["centroid_forces"] = 123.
    cells = np.array([np.eye(3) * x for x in (5., 6., 7.)])
    result = replace(result, trajectory_cells=cells)
    assert export_centroid_forces(path, result, model) == 3
    for frame, cell in zip(read(path, index=":"), cells):
        np.testing.assert_array_equal(frame.cell.array, cell)
        assert "centroid_forces" not in frame.info
    assert result.atoms.info["centroid_forces"] == 123.
    original = path.read_bytes()
    broken = result.trajectory.copy()
    broken[-1, 1, 0, 0] = np.nan
    for change, message in [
        (dict(trajectory_steps=np.arange(2)), "steps"),
        (dict(trajectory_steps=np.arange(3)[:, None]), "steps"),
        (dict(trajectory_steps=np.array([0., 1., np.nan])), "steps"),
        (dict(trajectory=result.trajectory[:, :1]), "trajectory.*shape"),
        (dict(trajectory=result.trajectory[:, :, :1]), "trajectory.*shape"),
        (dict(trajectory_cells=np.zeros((2, 3, 3))), "cells"),
        (dict(trajectory=broken), "non-finite.*step 2"),
        (dict(config=dict(result.config, barostat={}), trajectory_cells=None), "cells"),
    ]:
        damaged = replace(result, **change)
        with pytest.raises(ValueError, match=message):
            export_centroid_forces(path, damaged, model, chunk=1)
        with pytest.raises(ValueError, match=message):
            replica_force_series(damaged, model, np.ones(2))
        assert path.read_bytes() == original


def test_replica_force_series_checks_recomputed_forces():
    model = Trap(.7)
    result = pimd(Atoms("H"), model, beads=2, steps=1, trajectory_interval=1, beads_in_trajectory=True)
    for forces, message in [(np.zeros((3, 2)), "shape"), (np.full((2, 3), np.inf), "non-finite")]:
        model.compute = lambda *args, **kw: {"forces": forces}
        with pytest.raises(ValueError, match=message):
            replica_force_series(result, model, np.ones(2))


def test_export_rejects_broadcast_forces_and_preserves_previous_data(tmp_path):
    from types import SimpleNamespace

    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]])
    r = SimpleNamespace(failed=False, atoms=atoms, structure_id=0, trajectory_steps=np.arange(2),
                        trajectory=np.stack([atoms.positions] * 2), trajectory_cells=None,
                        centroid_forces=np.zeros((2, 2, 3)),
                        config=dict(structure_ids=[0], temperature=[300.], beads=1, timestep=1.))
    path = tmp_path / "labels.xyz"
    export_centroid_forces(path, [r], Trap(1.))
    original = path.read_bytes()
    # One valid chunk is already in the temporary file when the second is incomplete.
    chunks = iter([np.zeros((2, 3)), np.ones((1, 3))])
    with pytest.raises(ValueError, match="baseline forces have shape"):
        export_centroid_forces(path, [r], SimpleNamespace(compute=lambda *a, **kw: {"forces": next(chunks)}), chunk=1)
    assert path.read_bytes() == original
    r.centroid_forces = np.zeros((2, 1, 3))
    with pytest.raises(ValueError, match="centroid forces have shape"):
        export_centroid_forces(path, [r], Trap(1.))
    assert path.read_bytes() == original


def test_tepigs_and_trpmd_spectra_use_the_same_sample_window(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from turbomace.pimd.rpmd import C_CM_PER_FS

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    from tepigs_water import hydrogen_spectrum

    steps, dt, wavenumber = 1024, 0.25, 3500.
    time = np.arange(1, steps + 1)
    q = np.zeros((steps, 2, 3))
    q[:, 1, 0] = np.sin(2 * np.pi * C_CM_PER_FS * wavenumber * time * dt)
    classical = SimpleNamespace(trajectory_steps=time, trajectory=q)
    # The PIMD result includes an initial frame and can come from independent trajectories.
    other = SimpleNamespace(trajectory_steps=np.r_[0, time], trajectory=np.concatenate([q[:1] + 1000, 2*q]))
    grid, power, sem = hydrogen_spectrum([classical], [1], steps, dt, 300)
    assert sem is None and abs(grid[power.argmax()] - wavenumber) <= grid[1]
    second_grid, combined, error = hydrogen_spectrum([classical, other], [1], steps, dt, 300)
    np.testing.assert_array_equal(grid, second_grid)
    np.testing.assert_allclose(combined, 2.5 * power)
    np.testing.assert_allclose(error, 1.5 * abs(power))


@pytest.mark.parametrize("keep_beads", [True, False])
def test_harmonic_centroid_export(tmp_path, keep_beads):
    model = Trap(0.7, centre=(0.1, 0.2, -0.1))
    walkers = [Atoms("H", positions=[[0.6, 0, 0]]), Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]], masses=[1, 2])]
    for at in walkers:
        at.info.update(total_charge=1, external_field=[0., 0., .12], REF_energy=-10.)
        at.new_array("local_feature", 0.5 + np.arange(len(at)))
    results = pimd(walkers, model, beads=4, temperature=[400, 500], trajectory_interval=1, steps=4, timestep=0.2,
                   beads_in_trajectory=keep_beads, init="free", structure_ids=[10, 3])
    path = tmp_path / "labels.xyz"
    assert export_centroid_forces(path, results, model, discard=0.4, chunk=2) == 6
    frames = read(path, index=":")
    for r, samples in zip(results, (frames[:3], frames[3:])):
        for i, sample in enumerate(samples):
            q = r.trajectory[i + 2].mean(0) if keep_beads else r.trajectory[i + 2]
            np.testing.assert_allclose(sample.positions, q, atol=6e-9)
            np.testing.assert_allclose(sample.arrays["centroid_forces"], -0.7 * (q - model.centre.numpy()), atol=6e-9)
            np.testing.assert_allclose(sample.arrays["REF_forces"], 0, atol=1e-14)
            np.testing.assert_array_equal(sample.get_masses(), r.atoms.get_masses())
            np.testing.assert_array_equal(sample.arrays["local_feature"], 0.5 + np.arange(len(sample)))
            np.testing.assert_allclose(sample.info["external_field"], [0., 0., .12])
            assert sample.info["total_charge"] == 1
            assert "momenta" not in sample.arrays and "REF_energy" not in sample.info
            assert sample.info["step"] == i + 2 and sample.info["walker"] == r.structure_id
    if keep_beads:
        labels = replica_force_series(results[0], model, np.ones(4))
        np.testing.assert_allclose(labels, results[0].centroid_forces, atol=1e-12)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="no trajectory"):
        export_centroid_forces(path, results, model, discard=1e3)
    assert path.read_bytes() == original


def test_weighted_replica_force_zero_harmonic_variance():
    rng = np.random.default_rng(2)
    P, temperature, mass, k = 8, 260, 1.2, 4.0
    p = 3
    q = rng.normal(size=(32, P, 1, 3))
    q[:, p] = 0.4
    wp2 = (P * temperature * units.kB / units.hbar)**2
    a = np.arccosh(1 + k / (2 * mass * wp2))
    weights = np.cosh((P / 2 - np.arange(P)) * a) / np.cosh(P / 2 * a)
    expected = -0.4 * k * weights.mean()
    actual = replica_mean_force(q, -k*q, [mass], temperature, weights, replica=p)
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    avg = replica_mean_force(q, -k*q, [mass], temperature, np.ones(P), replica=p)
    np.testing.assert_allclose(avg, (-k * q).mean(1))
    with pytest.raises(ValueError, match="starting with 1"):
        replica_mean_force(q, -k*q, [mass], temperature, np.zeros(P))


def test_corrected_classical_md_samples_harmonic_centroid_distribution(tmp_path):
    from turbomace.composition import SumModel
    from turbomace.md import MD, Langevin, NVT

    k, temperature = 1.4, 300.
    model = Trap(k)
    atom = Atoms("H", positions=[[0.4, -0.2, 0.1]])
    sampling = pimd(atom, model, beads=8, temperature=600., init="free", steps=20, trajectory_interval=2)
    path = tmp_path / "train.xyz"
    export_centroid_forces(path, sampling, model)
    frames = read(path, index=":")
    q = np.concatenate([f.positions for f in frames]).ravel()
    labels = np.concatenate([f.arrays["REF_forces"] for f in frames]).ravel()
    correction = Trap(-(q @ labels) / (q @ q))
    corrected = SumModel(model, correction)

    runs = MD(corrected, ensemble=NVT(Langevin(friction=0.08)), fix_com=False, timestep=1.,
              trajectory_interval=5, noise="hash", seed=420).run(
                  [atom.copy() for _ in range(24)], temperature=temperature, steps=500)
    assert all(not r.failed for r in runs)
    # Independent walker estimates. The trap is centred at zero on each Cartesian axis.
    second = np.array([np.mean(r.trajectory[r.trajectory_steps >= 100]**2) for r in runs])
    target = units.kB * temperature / k
    se = second.std(ddof=1) / np.sqrt(len(second))
    assert se < 0.05 * target
    assert abs(second.mean() - target) < 4 * se


def test_force_variance_conditional_on_one_bead():
    # Integrate the linear estimators exactly under the harmonic conditional Gaussian.
    P, T, mass, k = 8, 260, 1.2, 4.
    spring = mass * (P * T * units.kB / units.hbar)**2
    eye = np.eye(P)
    h = k * eye + spring * (2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0))
    cov = P * T * units.kB * np.linalg.inv(h[1:, 1:])
    directions = np.linalg.cholesky(cov).T * np.sqrt(P - 1)
    q = np.zeros((2 * (P - 1), P, 1, 3))
    q[:, 1:, 0, 0] = np.vstack([directions, -directions])
    a = np.arccosh(1 + k / (2 * spring))
    optimal = np.cosh((P / 2 - np.arange(P)) * a) / np.cosh(P / 2 * a)
    variances = [replica_mean_force(q, -k * q, [mass], T, w)[:, 0, 0].var()
                 for w in (eye[0], np.ones(P), optimal)]
    np.testing.assert_allclose(variances, [0.02744555, 0.05420418, 0.], atol=1e-8)
    assert variances[-1] < 1e-27

    # Bead 0 sits at the force's zero, so the conditional mean is zero and the least-squares fit is exact.
    np.testing.assert_allclose(fit_replica_weights(q, -k * q, [mass], T), optimal, atol=1e-9)
    np.testing.assert_allclose(fit_replica_weights(np.roll(q, 2, axis=1), np.roll(-k * q, 2, axis=1), [mass], T,
                                                   replica=2), optimal, atol=1e-9)
    with pytest.raises(ValueError, match="P - 1"):
        fit_replica_weights(q[:1], -k * q[:1], [mass], T)  # 3 components for 7 weights
    np.testing.assert_array_equal(fit_replica_weights(q[:, :1], -k * q[:, :1], [mass], T), [1.0])


@pytest.mark.parametrize("replica", [None, 3])
def test_conditional_chains_match_harmonic_gaussian(replica):
    """12 independent walkers, 1,200 samples each after 200 proposals. Check the
    conditional mean and covariance to five walker errors with a small floor for
    the fixed coordinate. Both are sensitive to the factor P in the action."""
    P, T, k = 5, 480., 6.
    atoms = Atoms("H", positions=[[0.055, -0.035, 0.07]], masses=[1.4])
    target = atoms.positions.copy()
    eye = np.eye(P)
    spring = atoms.get_masses()[0] * (P * T * units.kB / units.hbar)**2
    h = k * eye + spring * (2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0))
    cov = P * T * units.kB * np.linalg.inv(h)
    w = np.ones(P) / P if replica is None else eye[replica]
    gain = (cov @ w) / (w @ cov @ w)
    mean = gain[:, None] * target
    expected = cov - np.outer(gain, w @ cov)
    q, f, acceptance = conditional_paths(atoms, Trap(k), P, T, replica=replica, walkers=12,
                                         steps=1400, refresh=0.85, seed=865)
    np.testing.assert_array_equal(atoms.positions, target)
    fixed = q.mean(2) if replica is None else q[:, :, replica]
    np.testing.assert_allclose(fixed, np.broadcast_to(target, fixed.shape), atol=1e-15, rtol=0)
    np.testing.assert_allclose(f, -k * q, atol=1e-15)
    assert np.all((acceptance > .12) & (acceptance < .99))
    saved = q[:, 200:, :, 0]
    centred = saved - mean
    for values, reference, tolerance in [(saved.mean(1), mean, .013),
                                         (np.einsum("wtpc,wtqc->wpq", centred, centred) / 3600, expected, .0013)]:
        error = np.abs(values.mean(0) - reference)
        assert error.max() < tolerance
        assert np.all(error < 5 * values.std(0, ddof=1) / np.sqrt(len(values)) + 1e-8)


def test_conditional_paths_retain_rejections_and_force_buffers():
    class Alternate:
        def __init__(self):
            self.force = np.empty((12, 3))
            self.count = 0

        def compute(self, frames, forces, stress):
            assert all(a.info["total_charge"] == 1 and a.pbc.all() for a in frames)
            self.count += 1
            self.force.fill(self.count)
            return dict(energy=np.full(len(frames), 1000. if self.count % 2 == 0 else 0.), forces=self.force)

    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], pbc=True, cell=[6]*3, info={"total_charge": 1})
    q, f, accepted = conditional_paths(atoms, Alternate(), 3, 300., replica=1, walkers=2, steps=5)
    np.testing.assert_array_equal(accepted, [.4, .4])
    np.testing.assert_array_equal(f[0, :, 0, 0, 0], [1, 3, 3, 5, 5])
    np.testing.assert_array_equal(q[:, 1::2], q[:, 2::2])
    sparse = conditional_paths(atoms, Alternate(), 3, 300., replica=1, walkers=2, steps=5, interval=2)
    np.testing.assert_array_equal(sparse[0], q[:, 1::2])
    np.testing.assert_array_equal(sparse[1], f[:, 1::2])


def test_conditional_paths_reject_bad_inputs_and_predictions():
    from ase.constraints import FixAtoms

    atoms = Atoms("H")
    for kw in [dict(beads=1), dict(steps=0), dict(replica=False), dict(replica=4), dict(refresh=0),
               dict(interval=3), dict(refresh=1.01), dict(temperature=np.nan)]:
        with pytest.raises(ValueError):
            conditional_paths(atoms, Trap(1), **(dict(beads=4, steps=2, temperature=300) | kw))
    with pytest.raises(ValueError, match="non-finite"):
        conditional_paths(atoms, Trap(float("nan")), 4, 300, steps=2)
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        conditional_paths(atoms, Trap(1), 4, 300, steps=2)


@pytest.mark.parametrize("beads,replica", [(1, 0), (2, 1), (7, 3)])
def test_coupled_mode_weights_cancel_harmonic_noise(beads, replica):
    """Integrate out every other bead by a Schur complement in Cartesian coordinates."""
    rng = np.random.default_rng(524)
    masses, temperature = [1., 13.], 275.
    a = rng.normal(size=(6, 6))
    h = a.T @ a
    q = rng.normal(size=(2, 4, beads, 6))
    q[..., replica, :] = rng.normal(size=6)
    f = -q @ h
    eye = np.eye(beads)
    lap = 2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0)
    spring = (beads * temperature * units.kB / units.hbar)**2 * np.diag(np.repeat(masses, 3))
    ring = (np.kron(eye, h) + np.kron(lap, spring)) / beads
    effective = ring[:6, :6] - ring[:6, 6:] @ np.linalg.solve(ring[6:, 6:], ring[6:, :6])
    expected = -q[..., replica, :] @ effective
    shape = (2, 4, beads, 2, 3)
    result = harmonic_replica_force(q.reshape(shape), f.reshape(shape), masses, temperature, h, replica)
    np.testing.assert_allclose(result, expected.reshape(2, 4, 2, 3), atol=2e-12)


def test_mode_weights_flat_unstable_and_low_temperature_limits():
    q = np.random.default_rng(43).normal(size=(8, 1, 3))
    f = np.sin(q)
    h = np.diag([0., -1., 10.])
    result = harmonic_replica_force(q, f, [2.], 1e-9, h, 4)
    np.testing.assert_allclose(result[:, :2], f.mean(0)[:, :2])
    np.testing.assert_allclose(result[:, 2], f[4, :, 2] / len(q))
    for bad in [np.ones(3), np.eye(4), np.tril(np.ones((3, 3))), np.full((3, 3), np.nan)]:
        with pytest.raises(ValueError, match="hessian"):
            harmonic_replica_force(q, f, [2.], 300, bad)

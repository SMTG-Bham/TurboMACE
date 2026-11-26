"""Centroid and single-replica force matching train different potentials (#534)."""

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import pimd
from turbomace.pimd.coarse_graining import export_centroid_forces, replica_force_series, replica_mean_force


class Trap(HarmonicTrap):
    def compute(self, frames, forces, stress):
        return {"forces": np.concatenate([-self.k0 * (a.positions - self.centre.numpy()) for a in frames])}


@pytest.mark.parametrize("keep_beads", [True, False])
def test_harmonic_centroid_export(tmp_path, keep_beads):
    model = Trap(0.7, centre=(0.1, 0.2, -0.1))
    walkers = [Atoms("H", positions=[[0.6, 0, 0]]), Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]], masses=[1, 2])]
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

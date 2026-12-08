"""Per-bead polar electrostatics, continuous dipoles and restart (#140)."""

import numpy as np
import pytest
import torch
from ase.build import molecule

from support.pimd_helpers import state_from
from support.polar_cases import oracle_skip
from turbomace.pimd import pimd, read_trajectory
from turbomace.pimd.forces import BeadForces, bead_inputs


@pytest.fixture(scope="module")
def polar_model():
    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    from turbomace import load
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    return load(export_model(make_polar_model(num_interactions=1, recursion_steps=1)), device="cpu", precision="fp64")


def test_beads_are_independent_polar_systems(polar_model):
    box, mol = molecule("H2O"), molecule("H2")
    box.set_cell(np.eye(3) * 7)
    box.pbc = True
    box.translate([7.1, 0.5, 2])
    box.info.update(total_charge=1, total_spin=2)
    mol.info.update(external_field=[0.1, -0.2, 0.0])
    items = [box, mol]
    st = state_from(items, 4)
    rng = np.random.default_rng(91)
    st.q += torch.from_numpy(rng.normal(scale=0.025, size=st.q.shape))
    # Compare a full batch with a separate call for each bead system.
    for budget in (None, 3):
        adapter = BeadForces(polar_model, st, max_atoms=budget, **bead_inputs(polar_model, items))
        energy, forces, _ = adapter(st)
        expected = np.zeros((4, 2, 3))
        for s in range(st.P):
            for w, ref in enumerate(items):
                sl = slice(st.offsets[w], st.offsets[w + 1])
                a = ref.copy()
                a.positions = st.q[s, sl].numpy()
                out = polar_model.compute([a], forces=True, stress=False)
                np.testing.assert_allclose(energy[s, w], out["energy"][0], atol=1e-9, rtol=0)
                for value, key in ((forces, "forces"), (adapter.bead_charges, "charges"),
                                   (adapter.bead_dipoles, "dipoles")):
                    np.testing.assert_allclose(value[s, sl], np.asarray(out[key]).reshape(value[s, sl].shape),
                                               atol=2e-9, rtol=0)
                q = np.asarray(out["charges"]).reshape(-1)
                expected[s, w] = np.sum(q[:, None] * a.positions + np.asarray(out["dipoles"]).reshape(-1, 3), axis=0)
        np.testing.assert_allclose(adapter.centroid_dipole(st), expected.mean(0), atol=2e-9, rtol=0)


def test_polar_nve_and_checkpoint_dipoles(polar_model, tmp_path):
    a = molecule("H2O")
    kw = dict(beads=4, temperature=150., timestep=.02, log_interval=1, trajectory_interval=1, init="classical",
              thermostat=None, seed=8)
    full = pimd(a, polar_model, steps=8, **kw)
    assert not full.failed
    assert np.ptp(full.log["conserved"]) < 1e-5
    pimd(a, polar_model, steps=4, checkpoint_dir=tmp_path, **kw)
    resumed = pimd(a, polar_model, steps=8, checkpoint_dir=tmp_path, **kw)
    np.testing.assert_array_equal(resumed.centroid_dipole, full.centroid_dipole)
    np.testing.assert_array_equal(read_trajectory(tmp_path, 0, mmap=True)["centroid_dipole"], full.centroid_dipole)
    a.info["total_spin"] = 2.
    with pytest.raises(ValueError, match="model"):
        pimd(a, polar_model, steps=10, checkpoint_dir=tmp_path, **kw)


def test_infrared_line_from_centroid_dipole():
    from types import SimpleNamespace
    from turbomace.pimd.rpmd import C_CM_PER_FS, RPMDCorrelation

    times = np.arange(200.)
    wn0 = 1000.
    signal = np.sin(2 * np.pi * C_CM_PER_FS * wn0 * times)
    d = np.column_stack([signal, signal * 0, signal * 0])
    corr = RPMDCorrelation(times[:100], None, None, None, None, "trpmd", [], [SimpleNamespace(centroid_dipole=d)])
    wn, ir = corr.infrared_spectrum()
    assert ir[0] == 0
    assert abs(wn[np.argmax(ir)] - wn0) < 60


def test_polar_trpmd_infrared_from_independent_bead_dipoles(polar_model, tmp_path):
    from turbomace.pimd import rpmd
    from turbomace.pimd.rpmd import C_CM_PER_FS, spectrum

    atoms = molecule("H2O")
    options = dict(beads=4, method="trpmd", steps=12, equilibration=3, trajectories=2,
                   timestep=0.05, sample_interval=2, beads_in_trajectory=True, seed=19)
    corr = rpmd(atoms, polar_model, run_dir=tmp_path, **options)
    dipoles = []
    for run in corr.runs:
        frames = run.trajectory
        systems = []
        for positions in frames.reshape(-1, len(atoms), 3):
            bead = atoms.copy()
            bead.positions = positions
            systems.append(bead)
        individual = polar_model.compute(systems, forces=False, stress=False)["dipole"]
        dipoles.append(np.asarray(individual).reshape(len(frames), options["beads"], 3).mean(axis=1))
        np.testing.assert_allclose(run.centroid_dipole, dipoles[-1], atol=2e-9, rtol=0)
    centered = np.stack(dipoles) - np.mean(dipoles, axis=(0, 1))
    centroids = np.stack([r.trajectory.mean(axis=1) for r in corr.runs])
    centroids -= centroids.mean(axis=(0, 1), keepdims=True)
    np.testing.assert_allclose(corr.position[0], np.mean(centroids**2), rtol=1e-12)
    n = centered.shape[1]
    acf = [np.mean(centered[:, :n-lag] * centered[:, lag:]) for lag in range(len(corr.times))]
    wn, expected = spectrum(corr.times, acf)
    actual_wn, actual = corr.infrared_spectrum()
    np.testing.assert_array_equal(actual_wn, wn)
    np.testing.assert_allclose(actual, expected * (2 * np.pi * C_CM_PER_FS * wn)**2, atol=1e-12)
    restarted = rpmd(atoms, polar_model, run_dir=tmp_path, **options)
    np.testing.assert_array_equal(restarted.infrared_spectrum()[1], actual)


def test_dropping_one_walker_preserves_surviving_dipoles():
    from ase import Atoms
    from support.pimd_helpers import NaNLater

    class PolarTrap(NaNLater):
        is_polar = True

        def compute_torch(self, positions, *args, **kwargs):
            out = super().compute_torch(positions, *args, **kwargs)
            out["charges"] = torch.ones_like(positions[:, 0])
            out["dipoles"] = positions.new_full(positions.shape, 0.75)
            return out

    h = Atoms("H", positions=[[0.1, 0.2, 0.3]])
    he = Atoms("He", positions=[[0.3, 0.2, 0.1]])
    good, bad = pimd([h, he], PolarTrap(after=1), 2, steps=3, timestep=0.1, trajectory_interval=1)
    assert bad.failed and not good.failed
    np.testing.assert_allclose(good.centroid_dipole, good.trajectory[:, 0] + 0.75, atol=1e-14, rtol=0)


def test_contracted_polar_correction_dipole_and_energy_gradient(polar_model):
    """The polar part on P'=1 contributes its centroid dipole and the transpose-contracted force (#137)."""
    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd.forces import ContractedForces

    a = molecule("H2O")
    a.set_cell(np.eye(3) * 7.)
    a.center()
    a.pbc = True
    a.info.update(total_charge=1., total_spin=2.)
    state = state_from([a], 4)
    state.q += torch.from_numpy(np.random.default_rng(35).normal(scale=.04, size=state.q.shape))
    base = HarmonicTrap(0.7)
    rpc = ContractedForces(base, polar_model, state, 1, full_inputs=bead_inputs(polar_model, [a]))
    at = a.copy()
    at.positions = state.centroid().numpy()
    one = polar_model.compute(at, forces=True, stress=False)
    _, f, _ = rpc(state)
    f0 = f[0, 1, 0].item()
    np.testing.assert_allclose(rpc.centroid_dipole(state)[0], np.asarray(one["dipole"]).reshape(3), atol=2e-9)
    h = 1e-5
    state.q[0, 1, 0] += h
    plus = rpc(state)[0].sum().item()
    state.q[0, 1, 0] -= 2 * h
    minus = rpc(state)[0].sum().item()
    assert -(plus - minus) / (2 * h) == pytest.approx(f0, abs=2e-7)


def test_suzuki_chin_polar_action_and_even_bead_dipole(polar_model, tmp_path):
    from turbomace import units

    water = molecule("H2O")
    water.set_cell(np.eye(3) * 7)
    water.pbc = True
    water.info.update(total_charge=1., total_spin=2., external_field=[.01, 0., 0.])
    beads = 4
    q = water.positions + np.random.default_rng(174).normal(scale=.03, size=(beads, len(water), 3))
    paths = []
    for xyz in q:
        atoms = water.copy()
        atoms.positions = xyz
        paths.append(atoms)
    c = (units.hbar / (3 * beads * units.kB * 300.)) ** 2

    def action_and_dipoles():
        values = polar_model.compute(paths, forces=True, stress=False)
        potentials = values["energy"]
        forces = values["forces"].reshape(q.shape)
        action = (2 * potentials[::2].sum() + 4 * potentials[1::2].sum()) / 3
        action += c * (forces[1::2] ** 2 / water.get_masses()[None, :, None]).sum()
        positions = np.stack([atoms.positions for atoms in paths])
        dipoles = values["dipoles"].reshape(q.shape) + values["charges"].reshape(beads, -1, 1) * positions
        return action, dipoles.sum(1)

    # Moving all beads along the same coordinate differentiates the summed effective potential.
    _, dipoles = action_and_dipoles()
    h = 8e-5
    actions = []
    for sign in (1, -1):
        for atoms, xyz in zip(paths, q):
            atoms.positions = xyz.copy()
            atoms.positions[1, 0] += sign * h
        actions.append(action_and_dipoles()[0])
    opts = dict(beads=beads, initial_beads=[q], temperature=300., timestep=.02, path_integral="suzuki-chin",
                fd_epsilon=2e-5, trajectory_interval=1, log_interval=1, max_atoms=len(water))
    whole = pimd(water, polar_model, steps=3, **opts)
    assert not whole.failed
    np.testing.assert_allclose(whole.centroid_dipole[0], dipoles[::2].mean(0), rtol=0., atol=2e-9)
    assert whole.centroid_forces[0, 1, 0] == pytest.approx((actions[1] - actions[0]) / (2 * h * beads), abs=3e-7)
    pimd(water, polar_model, steps=1, checkpoint_dir=tmp_path, **opts)
    resumed = pimd(water, polar_model, steps=3, checkpoint_dir=tmp_path, **opts)
    np.testing.assert_array_equal(resumed.centroid_dipole, whole.centroid_dipole)

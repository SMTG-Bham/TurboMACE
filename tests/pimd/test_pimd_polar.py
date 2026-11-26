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

"""MACEField passes system fields to every bead and reports total dipoles directly."""

import numpy as np
import pytest
import torch
from ase.build import molecule

from support.pimd_helpers import HarmonicTrap, state_from
from turbomace.pimd import pimd, read_trajectory
from turbomace.pimd.forces import BeadForces, Contraction, bead_input_identity, bead_inputs
from turbomace.pimd.parallel import _BeadShards


class FieldModel(HarmonicTrap):
    """A free atom has energy -|E|²/2 and dipole E. No per-site response is returned."""

    is_field = True

    def __init__(self):
        super().__init__(0.)

    def compute_torch(self, *args, **kw):
        out = super().compute_torch(*args, **kw)
        f = torch.as_tensor(kw["external_fields"])
        assert kw["pbc"].shape == f.shape and kw["cells"].shape == (len(f), 3, 3)
        counts = torch.bincount(args[2].long(), minlength=len(f))
        out["energy"] = -.5 * counts * f.square().sum(1)
        out["dipole"] = counts[:, None] * f
        return out


@pytest.mark.parametrize("shards,limit", [(1, None), (1, 3), (2, 4)])
def test_match_fields_with_their_walkers(shards, limit):
    a, b = molecule("H2O"), molecule("H2")
    a.set_cell(8. * np.eye(3))
    a.pbc = True
    a.info["external_field"] = [.125, .25, -.5]
    b.info["external_field"] = [0., -.25, .125]
    items = [a, b]
    state = state_from(items, 5)
    model = FieldModel()
    if shards == 1:
        adapter = BeadForces(model, state, max_atoms=limit, **bead_inputs(model, items))
    else:
        adapter = _BeadShards([FieldModel() for _ in range(shards)], state, items, skin=1., max_atoms=limit,
                              fixed_cell=True)
    energy, _, _ = adapter(state, rebuild=True)
    fields = np.array([x.info["external_field"] for x in items])
    dipoles = fields * np.array([[3], [2]])
    np.testing.assert_array_equal(energy, np.tile(-.5 * (fields * dipoles).sum(axis=1), (5, 1)))
    np.testing.assert_array_equal(adapter.centroid_dipole(state), dipoles)
    np.testing.assert_array_equal(adapter.centroid_dipole(state, slice(0, None, 2)), dipoles)
    assert not hasattr(adapter, "bead_charges")


def test_field_dipoles_and_input_identity_on_restart(tmp_path):
    a = molecule("H2")
    model = FieldModel()
    f = np.array([0., .25, -.125])
    a.info["external_field"] = f.copy()
    identity = bead_input_identity(model, a)
    rule = Contraction(model, beads=1)
    signature = rule.describe(model, model, [a])
    options = dict(beads=4, temperature=300., timestep=.1, log_interval=1, trajectory_interval=1, seed=31,
                   checkpoint_dir=tmp_path)
    pimd(a, model, steps=2, **options)
    result = pimd(a, model, steps=4, **options)
    expected = np.tile(2 * f, (5, 1))
    np.testing.assert_array_equal(result.centroid_dipole, expected)
    np.testing.assert_array_equal(read_trajectory(tmp_path, 0)["centroid_dipole"], expected)
    a.info["external_field"] *= -1  # same energy and forces, different Hamiltonian input
    assert bead_input_identity(model, a) != identity
    assert rule.describe(model, model, [a]) != signature
    with pytest.raises(ValueError, match="model|walker_inputs"):
        pimd(a, model, steps=6, **options)


def test_twisted_paths_require_invariant_external_inputs():
    from turbomace.pimd import pimd_splitting

    a = molecule("H2")
    m = FieldModel()
    opts = dict(beads=3, points=3, temperature=300., steps=4, rotation=np.diag([1., 1., -1.]))
    a.info["external_field"] = [0., 0., 1.e-8]
    with pytest.raises(ValueError, match="rotation.*external field"):
        pimd_splitting(a, m, **opts)
    assert m.calls == 0
    a.info["external_field"] = [1.e-8, 0., 0.]
    pimd_splitting(a, m, **opts)
    assert m.calls > 0
    with pytest.raises(ValueError, match="zero external field"):
        pimd_splitting(a, m, **opts, project_rotation=True)


def test_lattice_shifts_preserve_polar_field_potential():
    from turbomace.pimd.twisted import _Symmetry

    a = molecule("H2")
    a.pbc = True
    a.set_cell(6 * np.eye(3))
    sym = _Symmetry(a, a.get_masses(), [1, 0], None, np.zeros(3), [[1, 0, 0], [-1, 0, 0]])
    m = FieldModel()
    a.info["external_field"] = [1., 0., 0.]
    # MACEField takes the same vector at every site. MACE-POLAR also couples to q_i r_i.
    sym.check_inputs(bead_inputs(m, [a]), m)
    m.is_polar = True
    with pytest.raises(ValueError, match="images.*external field"):
        sym.check_inputs(bead_inputs(m, [a]), m)
    a.info["external_field"] = [0., 1., 0.]
    sym.check_inputs(bead_inputs(m, [a]), m)


@pytest.mark.parametrize("mode", ["suzuki-chin", "contraction", "both-levels"])
def test_field_in_the_path_action(mode):
    a = molecule("H2")
    f = np.array([.25, 0., -.5])
    a.info["external_field"] = f
    base = HarmonicTrap(0.) if mode == "contraction" else FieldModel()
    opts = ({"path_integral": mode} if mode == "suzuki-chin"
            else {"contraction": Contraction(FieldModel(), beads=1)})
    run = pimd(a, base, beads=4, steps=2, temperature=300., timestep=.1,
               log_interval=1, trajectory_interval=1, seed=24, **opts)
    np.testing.assert_array_equal(run.centroid_dipole, np.tile(2 * f, (3, 1)))


def test_exchange_rejects_different_fields():
    from turbomace.pimd import ReplicaExchange

    a = molecule("H2")
    b = a.copy()
    a.info["external_field"] = [0., .25, -.5]
    b.info["external_field"] = [0., -.25, .5]
    opts = dict(beads=4, steps=2, temperature=[240, 300], exchange=ReplicaExchange(interval=1))
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd([a, b], FieldModel(), **opts)
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd([a, b], HarmonicTrap(0.), contraction=Contraction(FieldModel(), 1), **opts)


def test_twisted_restart_rejects_new_invariant_field(tmp_path):
    from turbomace.pimd import pimd_splitting

    a = molecule("H2")
    m = FieldModel()
    opts = dict(beads=3, points=3, temperature=300., steps=4, rotation=np.diag([1., 1., -1.]), run_dir=tmp_path)
    a.info["external_field"] = [1.e-8, 0., 0.]
    pimd_splitting(a, m, **opts)
    a.info["external_field"] = [2.e-8, 0., 0.]
    with pytest.raises(ValueError, match="inputs"):
        pimd_splitting(a, m, **opts)

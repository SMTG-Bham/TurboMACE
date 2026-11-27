"""Scaled isotope estimates must reevaluate the contracted Hamiltonian used to sample their paths."""

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PIGLET, isotope_fep, kinetic_isotope_effect
from turbomace.pimd.forces import Contraction
from turbomace.pimd.isotopes import bead_energies
from turbomace.pimd.normal_modes import contraction


def test_saved_bead_energies_validate_chunks_and_periodicity():
    atoms = Atoms("H", positions=[[1., 0., 0.]], cell=[4, 4, 4])
    trap = HarmonicTrap(1.)
    paths = np.tile(atoms.positions, (3, 2, 1, 1))
    for chunk in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="chunk must be a positive integer"):
            bead_energies(trap, atoms, paths, chunk=chunk)
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match="some directions only"):
        bead_energies(trap, atoms, paths)
    assert trap.calls == 0
    atoms.pbc = False
    np.testing.assert_array_equal(bead_energies(trap, atoms, paths, chunk=np.int64(2)), np.full((3, 2), .5))
    assert trap.calls == 2


def exact_perturbation(run, ratio, p2):
    q = run.trajectory[run.trajectory_steps >= 2]
    qc = q.mean(1, keepdims=True)
    qs = qc + ratio * (q - qc)

    def energy(path):
        # V_base = |q|²/2 and V_full - V_base = 2 |q|² on the lower-frequency modes.
        reduced = np.einsum("bp,fpia->fbia", contraction(path.shape[1], p2), path)
        return .5 * (path**2).sum((2, 3)).mean(1) + 2 * (reduced**2).sum((2, 3)).mean(1)

    return energy(qs) - energy(q)


@pytest.mark.parametrize("p2", [1, 3, 4])
def test_scaled_isotope_and_kie_on_the_sampled_hamiltonian(tmp_path, p2):
    at = Atoms("H", positions=[[.3, -.1, .2]], masses=[1.])
    base, full = HarmonicTrap(1.), HarmonicTrap(5.)
    kwargs = dict(beads=4, replicas=2, init="free", steps=6, trajectory_interval=2, timestep=.1, discard=.2,
                  checkpoint_interval=2, contraction=Contraction(full, p2), seed=20)
    fep = isotope_fep(at, base, [2.], run_dir=tmp_path / "iso", per_atom=True, **kwargs)
    for r, dv, atom_dv in zip(fep.results, fep.delta_v, fep.delta_v_atoms):
        expected = exact_perturbation(r, 1 / np.sqrt(2), p2)
        np.testing.assert_allclose(dv, expected, atol=1e-13)
        np.testing.assert_allclose(atom_dv[:, 0], expected, atol=1e-13)
    again = isotope_fep(at, base, [2.], run_dir=tmp_path / "iso", **kwargs)
    assert again.delta_f == fep.delta_f
    opts = dict(kwargs, run_dir=tmp_path / "kie", x_reactant=0., x_barrier=.4, atom=0, axis=0)
    kie = kinetic_isotope_effect(at, base, [2.], **opts)
    kt = 300 * units.kB
    for records, estimate in ((kie.results[:2], kie.delta_f_reactant), (kie.results[2:], kie.delta_f_barrier)):
        vals = np.concatenate([exact_perturbation(r, 1 / np.sqrt(2), p2) for r in records])
        np.testing.assert_allclose(estimate, -kt * np.log(np.exp(-vals / kt).mean()), atol=1e-13)
    restored = kinetic_isotope_effect(at, base, [2.], **opts)
    assert restored.ratio == kie.ratio and restored.delta_f_barrier == kie.delta_f_barrier


def test_reject_unavailable_isotope_ensembles_and_empty_saved_sampling(tmp_path):
    at, trap = Atoms("H", positions=[[.2, 0, 0]]), HarmonicTrap(1)
    opts = dict(beads=2, atom=0, axis=0, x_reactant=0., x_barrier=.4, steps=5, trajectory_interval=4, discard=0,
                timestep=.1, run_dir=tmp_path / "run")
    bath = PIGLET(np.ones((2, 1, 1)), np.full((2, 1, 1), 600.), 300)
    for kw, match in ((dict(thermostat=bath), "canonically sampled"), (dict(path_integral="suzuki-chin"), "Suzuki-Chin"),
                      (dict(discard=.45), "no saved bead frames")):
        with pytest.raises(ValueError, match=match):
            kinetic_isotope_effect(at, trap, [2.], **dict(opts, **kw))
    with pytest.raises(ValueError, match="no saved bead frames"):
        isotope_fep(at, trap, [2.], beads=2, steps=5, timestep=.1, trajectory_interval=4, discard=.45)
    assert trap.calls == 0 and not (tmp_path / "run").exists()

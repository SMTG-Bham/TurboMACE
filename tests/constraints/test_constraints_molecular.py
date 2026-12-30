"""Molecular scaling primitives of BatchConstraints: rigid-body cell moves of the bonded clusters.

* ``scale_molecules`` with a deformation matrix keeps every bond length (also across the cell boundary) and moves
  the centre of mass by the deformation; atoms in no cluster scale as they are;
* the molecular virial (engine virial + ``sum f (x) (x - R)``, no constraint virial) is the finite-difference
  derivative of the energy under the molecular strain;
* the virials use the periodic images that the constraints hold, however large the bonds are for the cell;
* the centres and their degrees of freedom are counted per system.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace.constraints import BatchConstraints, FixBondLengths, FixInternals, Hookean, bind_all

CELL = np.array([[8.0, 0.0, 0.0], [1.0, 8.0, 0.0], [0.5, 0.7, 8.0]])


def _system():
    """Two dimers (atoms 0-1, 2-3), a bonded trio (4-5-6) and a free atom (7) in a skewed cell, unequal masses."""
    pos = np.array([[1.0, 1.0, 1.0], [2.1, 1.5, 1.0],  # dimer
                    [4.0, 4.5, 2.0], [4.5, 5.4, 2.5],  # dimer
                    [2.0, 5.0, 5.0], [3.2, 5.2, 5.1], [3.6, 6.3, 5.0],  # trio
                    [6.0, 2.0, 6.0]])
    at = Atoms("CNOHCOS" + "N", positions=pos, cell=CELL, pbc=True)
    pairs = [(0, 1), (2, 3), (4, 5), (5, 6)]
    at.set_positions(at.positions)
    # exact bond lengths from the geometry above
    return at, pairs


def _build(at, pairs, extra=()):
    cons = [FixBondLengths(pairs), *extra]
    bound = bind_all([cons], [at], "md", variable_cell=True)
    mass = torch.as_tensor(at.get_masses())
    bc = BatchConstraints.build(bound, np.array([0]), 1, torch.device("cpu"),
                                torch.ones(len(at), dtype=torch.float64), mass)
    batch = SimpleNamespace(system=torch.zeros(len(at), dtype=torch.int64),
                            cell=torch.as_tensor(at.cell.array)[None])
    return bc, batch, mass


def test_scale_molecules_keeps_bonds_across_the_boundary_and_moves_the_centres():
    whole, pairs = _system()
    at = whole.copy()
    at.positions[1] += at.cell.array[0]  # the dimer's second atom wrapped by a lattice vector
    bc, batch, mass = _build(at, pairs)
    pos, ref, cell = torch.as_tensor(at.positions), torch.as_tensor(whole.positions), batch.cell[0]
    wrap = torch.zeros((8, 3), dtype=torch.float64)
    wrap[1, 0] = 1.0
    rng = np.random.default_rng(0)
    m = torch.as_tensor(np.eye(3) + 0.15 * rng.normal(size=(3, 3)))[None]
    out = bc.scale_molecules(batch, pos, mass, m)
    out = out - wrap @ cell @ m[0]  # every atom stays in its periodic image, which the constraints rely on
    for i, j in pairs:
        assert abs(float((out[i] - out[j]).norm() - (ref[i] - ref[j]).norm())) < 1e-12
    for cluster in ([0, 1], [2, 3], [4, 5, 6]):
        w = mass[cluster]
        com_old = (w[:, None] * ref[cluster]).sum(0) / w.sum()
        com_new = (w[:, None] * out[cluster]).sum(0) / w.sum()
        assert torch.allclose(com_new, com_old @ m[0], atol=1e-12)
    assert torch.allclose(out[7], ref[7] @ m[0], atol=1e-12)  # an atom in no cluster scales on its own
    # the scalar (volume move) form is the isotropic special case
    s = torch.tensor([1.07], dtype=torch.float64)
    assert torch.allclose(bc.scale_molecules(batch, pos, mass, s),
                          bc.scale_molecules(batch, pos, mass, s[:, None, None] * torch.eye(3, dtype=torch.float64)),
                          atol=1e-13)


@pytest.mark.parametrize("make", [lambda: [FixBondLengths([(0, 1), (1, 2)])],
                                  lambda: [FixInternals(bonds=[(None, (0, 1))], angles_deg=[(None, (0, 1, 2))])],
                                  lambda: [FixInternals(bondcombos=[(None, [(0, 1, 1.0), (1, 2, -1.0)])])]],
                         ids=["bonds", "internals", "combination"])
def test_virial_uses_the_bonds_that_the_constraints_hold(make):
    """The virials of a trimer with 2.0 Angstrom bonds do not depend on the cell around it. In a hexagonal cell with
    a = 4 Angstrom, rounding the fractional coordinates took one bond as 3.29 Angstrom."""
    angle = np.radians([55.0, 170.0])
    steps = 2.0 * np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    positions = np.concatenate([steps[:1], np.zeros((1, 3)), steps[1:]])
    small = np.array([[4.0, 0.0, 0.0], [-2.0, 12 ** 0.5, 0.0], [0.0, 0.0, 12.0]])
    rng = np.random.default_rng(2)
    push, drift = torch.as_tensor(rng.normal(size=(3, 3))), torch.as_tensor(0.01 * rng.normal(size=(3, 3)))
    results = []
    for cell, shift in ((10 * small, 0), (small, 0), (small, 1)):  # the last one with an atom in another image
        at = Atoms("OCS", positions=positions, cell=cell, pbc=True)
        at.positions[2] += shift * (cell[0] - cell[2])
        bound = bind_all([make()], [at], "md", variable_cell=True)
        mass = torch.as_tensor(at.get_masses())
        bc = BatchConstraints.build(bound, np.array([0]), 1, torch.device("cpu"), 1 / mass, mass)
        batch = SimpleNamespace(system=torch.zeros(3, dtype=torch.int64), cell=torch.as_tensor(at.cell.array)[None])
        x = torch.as_tensor(at.positions)
        virial = torch.zeros((1, 3, 3), dtype=torch.float64)
        bc.forces(batch, x, push.clone(), torch.zeros(1, dtype=torch.float64), virial=virial)
        results.append(torch.cat([virial, bc.shake_virial(batch, x, x + drift, 1.0, 1.0),
                                  bc.molecular_virial(batch, x, mass, push)]))
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], rtol=0, atol=1e-9 * float(results[0].abs().max()))


def test_centres_and_their_degrees_of_freedom():
    at, pairs = _system()
    bc, batch, mass = _build(at, pairs)
    assert float(bc.scaled_centres(batch)[0]) == 4.0  # three clusters and the free atom
    dof = bc.configuration_dof()
    assert float(bc.molecular_dof(batch, dof)[0]) == 12.0  # three per centre, nothing removed
    assert float(bc.molecular_dof(batch, dof - 3.0)[0]) == 9.0  # the run's removed translations come off
    vel = torch.as_tensor(np.random.default_rng(1).normal(size=(8, 3)))
    cv = bc.centre_velocity(batch, vel, mass)
    for cluster in ([0, 1], [2, 3], [4, 5, 6]):
        w = mass[cluster]
        expected = (w[:, None] * vel[cluster]).sum(0) / w.sum()
        assert torch.allclose(cv[cluster], expected.expand(len(cluster), 3), atol=1e-13)
    assert torch.equal(cv[7], vel[7])


def test_molecular_virial_is_the_strain_derivative_of_the_energy_under_rigid_molecule_scaling():
    """dE/d eps_ab of the energy of springs between molecules, with the atoms of every molecule carried rigidly by
    its centre of mass, equals the engine-style virial ``-sum f_a x_b`` of the springs plus the molecular
    correction ``sum f_a (x - R)_b``, with no bond-constraint virial."""
    at, pairs = _system()
    springs = [Hookean(0, 2, k=0.7, rt=1.5), Hookean(1, 4, k=0.4, rt=2.0), Hookean(3, 6, k=0.5, rt=1.0),
               Hookean(5, 7, k=0.3, rt=2.5), Hookean(0, 7, k=0.2, rt=3.0)]
    bc, batch, mass = _build(at, pairs, springs)
    assert bc.has_restraint_virial and bc.has_bonds
    pos, cell = torch.as_tensor(at.positions), torch.as_tensor(at.cell.array)
    w = torch.zeros(1, 3, 3, dtype=torch.float64)
    forces, energy = torch.zeros(8, 3, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
    bc.forces(batch, pos, forces, energy, virial=w, molecular=True)

    def energy_at(eps):
        s = (torch.eye(3, dtype=torch.float64) + torch.as_tensor(eps)).T  # row vectors: x <- x s^T
        moved = bc.scale_molecules(batch, pos, mass, s[None])
        return float(bc.restraint_energy(batch, moved, (cell @ s)[None])[0])

    h = 1e-6
    for a in range(3):
        for b in range(3):
            d = np.zeros((3, 3))
            d[a, b] = h
            fd = (energy_at(d) - energy_at(-d)) / (2 * h)
            assert abs(fd - float(w[0, a, b])) < 1e-8, (a, b, fd, float(w[0, a, b]))
    assert float(w.abs().max()) > 1e-3

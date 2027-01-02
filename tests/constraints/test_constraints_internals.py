"""FixInternals (item 15): bond lengths, angles, dihedrals and bond combinations held fixed in relax and MD.

* The internal coordinates and their analytic gradients: finite differences, and the values against ASE's
  ``get_angle`` / ``get_dihedral`` (black box).
* Relaxation against ASE's ``LBFGS`` with ASE's ``FixInternals`` (black box): the same constrained minimum.
* NVE with the constraints: every coordinate at its target at every step, the velocities tangent, the energy
  conserved, the temperature over the remaining degrees of freedom; periodic molecules across the boundary.
* Batching: structures with and without the constraint batch like single runs; ASE constraints convert.
"""

import math

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from support.relax_helpers import LJCalculator, LJModel, cluster13
from turbomace.constraints import Constraint, FixInternals, constraints_from_ase, internal_coordinate
from turbomace.constraints.internals import _ic_angle, _ic_bond, _ic_dihedral
from turbomace.md import NVE, NVT, Langevin, MD
from turbomace.relax import FixAtoms, NoCell, Relaxation

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- coordinates and gradients

@pytest.mark.parametrize("fn,k", [(_ic_bond, 2), (_ic_angle, 3), (_ic_dihedral, 4)])
def test_gradients_match_finite_differences(fn, k):
    torch.manual_seed(0)
    p = torch.randn(20, k, 3) * 1.5
    _, g = fn(p)
    h = 1e-6
    fd = torch.zeros_like(g)
    for s in range(k):
        for c in range(3):
            dp = torch.zeros_like(p)
            dp[:, s, c] = h
            vp, _ = fn(p + dp)
            vm, _ = fn(p - dp)
            diff = vp - vm
            if fn is _ic_dihedral:
                diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
            fd[:, s, c] = diff / (2 * h)
    assert torch.allclose(g, fd, atol=1e-6), (g - fd).abs().max()
    assert torch.allclose(g.sum(1), torch.zeros(20, 3), atol=1e-10)  # translation invariance


def test_values_match_ase():
    rng = np.random.default_rng(3)
    at = Atoms("Ar6", positions=rng.normal(0, 2.0, (6, 3)))
    for idx in [(0, 1, 2), (3, 1, 5), (2, 4, 0)]:
        assert abs(internal_coordinate(at, "angle", idx) - at.get_angle(*idx)) < 1e-9
    for idx in [(0, 1, 2, 3), (5, 2, 4, 1), (3, 0, 1, 4)]:
        d = internal_coordinate(at, "dihedral", idx) - at.get_dihedral(*idx)
        assert abs((d + 180) % 360 - 180) < 1e-9, (idx, internal_coordinate(at, "dihedral", idx), at.get_dihedral(*idx))
    assert abs(internal_coordinate(at, "bond", (1, 4)) - at.get_distance(1, 4)) < 1e-12


# ---------------------------------------------------------------- the class

EXAMPLE = FixInternals(bonds=[(None, (0, 1))], angles_deg=[(100.0, (1, 0, 2))], dihedrals_deg=[(None, (3, 0, 1, 2))],
                       bondcombos=[(None, ((0, 4, 1.0), (4, 5, -1.0)))], tolerance=1e-9, maxiter=200)


def test_round_trip_and_repr():
    assert Constraint.from_dict(EXAMPLE.to_dict()) == EXAMPLE
    assert eval(repr(EXAMPLE)) == EXAMPLE
    assert FixInternals(bonds=[(1.5, [0, 1])]) == FixInternals(bonds=[(1.5, (0, 1))])


@pytest.mark.parametrize("kw", [dict(), dict(bonds=[(1.0, (0, 0))]), dict(bondcombos=[(1.0, ((0, 1),))])])
def test_invalid_arguments_raise(kw):
    with pytest.raises(ValueError):
        FixInternals(**kw)


def test_indices_checked_against_the_structure():
    with pytest.raises(ValueError, match="out of range"):
        Relaxation(LJModel(), cell=NoCell(), constraints=[FixInternals(angles_deg=[(None, (0, 1, 20))])]).run(cluster13())


def _cluster_constraints(at):
    return FixInternals(bonds=[(None, (0, 1))], angles_deg=[(None, (2, 0, 3))], dihedrals_deg=[(None, (4, 0, 5, 6))],
                        bondcombos=[(None, ((7, 8, 1.0), (8, 9, 1.0)))])


def _values(at, c):
    out = [internal_coordinate(at, "bond", i) for _, i in c.bonds]
    out += [internal_coordinate(at, "angle", i) for _, i in c.angles_deg]
    out += [internal_coordinate(at, "dihedral", i) for _, i in c.dihedrals_deg]
    out += [sum(k * internal_coordinate(at, "bond", (a, b)) for a, b, k in t) for _, t in c.bondcombos]
    return np.array(out)


def _dvals(a, b):
    d = a - b
    d[2] = (d[2] + 180) % 360 - 180  # the dihedral
    return d


# ---------------------------------------------------------------- relax against ASE (black box)

def test_relax_matches_ase_fix_internals():
    from ase.constraints import FixInternals as AseFixInternals
    from ase.optimize import LBFGS as AseLBFGS

    at = cluster13(seed=2, rattle=0.15)
    c = _cluster_constraints(at)
    v0 = _values(at, c)
    ref = at.copy()
    ref.set_constraint(AseFixInternals(bonds=[[v0[0], [0, 1]]], angles_deg=[[v0[1], [2, 0, 3]]],
                                       dihedrals_deg=[[v0[2], [4, 0, 5, 6]]],
                                       bondcombos=[[v0[3], [[7, 8, 1.0], [8, 9, 1.0]]]]))
    ref.calc = LJCalculator()
    AseLBFGS(ref, logfile=None).run(fmax=1e-5, steps=5000)
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[c]).run(at, fmax=1e-5, steps=5000)
    assert r.converged
    assert np.abs(_dvals(_values(r.atoms, c), v0)).max() < 1e-7
    print(f"energy: turbomace {r.energy:.10f}, ASE {ref.get_potential_energy():.10f}")
    assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-7
    assert np.abs(r.atoms.get_all_distances() - ref.get_all_distances()).max() < 2e-3


def test_ase_fix_internals_converts():
    from ase.constraints import FixInternals as AseFixInternals

    at = cluster13()
    at.set_constraint(AseFixInternals(bonds=[[3.9, [0, 1]]], angles_deg=[[70.0, [2, 0, 3]]],
                                      dihedrals_deg=[[30.0, [4, 0, 5, 6]]], bondcombos=[[1.0, [[7, 8, 1.0], [8, 9, -1.0]]]]))
    ours, = constraints_from_ase(at)
    assert ours == FixInternals(bonds=[(3.9, (0, 1))], angles_deg=[(70.0, (2, 0, 3))],
                                dihedrals_deg=[(30.0, (4, 0, 5, 6))], bondcombos=[(1.0, ((7, 8, 1.0), (8, 9, -1.0)))])


def test_relax_moves_to_new_targets_and_works_with_fixed_atoms():
    """Targets other than the starting values are reached by the first position correction; FixAtoms atoms do not
    move (zero weight)."""
    at = cluster13(seed=4)
    a0 = internal_coordinate(at, "angle", (2, 0, 3))
    c = FixInternals(angles_deg=[(a0 + 5.0, (2, 0, 3))], bonds=[(4.0, (5, 6))])
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[c, FixAtoms([0])]).run(at, fmax=1e-4, steps=3000)
    assert r.converged
    assert abs(internal_coordinate(r.atoms, "angle", (2, 0, 3)) - (a0 + 5.0)) < 1e-6
    assert abs(r.atoms.get_distance(5, 6) - 4.0) < 1e-8
    assert np.array_equal(r.atoms.positions[0], at.positions[0])


# ---------------------------------------------------------------- MD

def test_md_keeps_the_coordinates_and_conserves_energy():
    at = cluster13(seed=5, rattle=0.05)
    MaxwellBoltzmannDistribution(at, temperature_K=30, rng=np.random.default_rng(1))
    c = _cluster_constraints(at)
    v0 = _values(at, c)
    r = MD(LJModel(), ensemble=NVE(), constraints=[c], timestep=4.0, trajectory_interval=1, log_interval=1, fix_com=False).run(at, steps=200)
    assert not r.failed
    frame = at.copy()
    for pos in r.trajectory:
        frame.positions = pos
        assert np.abs(_dvals(_values(frame, c), v0)).max() < 1e-7  # Angstrom and degrees
    etot = r.log["energy"] + r.log["kinetic"]
    k = r.log["kinetic"].mean()
    assert np.abs(etot - etot[0]).max() < 0.02 * k, (np.abs(etot - etot[0]).max(), k)
    dof = 3 * len(at) - 4
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (dof * units.kB))
    # the velocities are tangent: d/dt of every coordinate is zero
    from turbomace.constraints.internals import _ic_angle as ang

    x = torch.as_tensor(r.atoms.positions)
    v = torch.as_tensor(r.atoms.get_velocities())
    _, g = ang(x[[2, 0, 3]][None])
    assert abs(float((g[0] * v[[2, 0, 3]]).sum())) < 1e-8 * float(v.abs().max())


def test_md_thermostat_temperature_counts_the_constraints():
    structures = [cluster13(seed=s, rattle=0.05) for s in range(3)]
    c = FixInternals(angles_deg=[(None, (1, 0, 2)), (None, (3, 0, 4))], bonds=[(None, (5, 6)), (None, (7, 8))])
    rs = MD(LJModel(), ensemble=NVT(Langevin(friction=0.05)), timestep=5.0, constraints=[c], log_interval=5, seed=2).run(structures, temperature=20.0, steps=1500)
    t = np.concatenate([r.log["temperature"][len(r.log) // 3:] for r in rs])
    print(f"<T> {t.mean():.2f} K")
    assert abs(t.mean() / 20.0 - 1) < 0.06


def test_periodic_molecule_across_the_boundary():
    """A bent triatomic straddling the cell boundary: the angle is measured through the minimum images and stays
    fixed in NVE."""
    box = 12.0
    pos = np.array([[0.5, 6.0, 6.0], [-3.0, 6.0, 6.0], [-1.0, 9.2, 6.0], [6.0, 6.0, 6.0]])
    at = Atoms("Ar4", positions=pos, cell=[box] * 3, pbc=True)
    at.wrap()
    MaxwellBoltzmannDistribution(at, temperature_K=40, rng=np.random.default_rng(0))
    a0 = internal_coordinate(at, "angle", (0, 1, 2))
    ref = Atoms("Ar3", positions=pos[:3])
    assert abs(a0 - ref.get_angle(0, 1, 2)) < 1e-9
    c = FixInternals(angles_deg=[(None, (0, 1, 2))], bonds=[(None, (0, 1)), (None, (1, 2))])
    r = MD(LJModel(), ensemble=NVE(), constraints=[c], timestep=4.0, trajectory_interval=10).run(at, steps=200)
    frame = at.copy()
    for p in r.trajectory:
        frame.positions = p
        assert abs(internal_coordinate(frame, "angle", (0, 1, 2)) - a0) < 1e-7


def test_batches_like_single_runs():
    """The constraints of a structure are solved as in a run of its own. The batch's forces can round otherwise."""
    a, b, d = cluster13(seed=6), cluster13(seed=7), cluster13(seed=8)
    for s in (a, b, d):
        MaxwellBoltzmannDistribution(s, temperature_K=30, rng=np.random.default_rng(3))
    per = [[_cluster_constraints(a)], None, [FixInternals(dihedrals_deg=[(None, (1, 2, 3, 4))]), FixAtoms([0])]]
    kw = dict(ensemble=NVE(), timestep=4.0, steps=60)
    batched = MD._run_with_options([a, b, d], LJModel(), constraints=per, **kw)
    for at, c, rb in zip([a, b, d], per, batched):
        alone = MD._run_with_options(at, LJModel(), constraints=c or [], **kw)
        assert np.abs(alone.atoms.positions - rb.atoms.positions).max() < 1e-8
    rel_b = Relaxation(LJModel(), cell=NoCell(), constraints=per).run([a, b, d], fmax=1e-4, steps=2000)
    for at, c, rb in zip([a, b, d], per, rel_b):
        alone = Relaxation(LJModel(), cell=NoCell(), constraints=c or []).run(at, fmax=1e-4, steps=2000)
        assert alone.converged and rb.converged and abs(alone.energy - rb.energy) < 1e-8


def test_tensor_operations_give_the_trajectories_of_the_native_loop(monkeypatch):
    """``TM_BONDS_FUSED=0``, which HIP always takes, on a batch of different constraints."""
    structures = [cluster13(seed=9), cluster13(seed=10)]
    for s in structures:
        MaxwellBoltzmannDistribution(s, temperature_K=30, rng=np.random.default_rng(3))
    per = [[_cluster_constraints(structures[0])], [FixInternals(dihedrals_deg=[(None, (1, 2, 3, 4))]), FixAtoms([0])]]
    runs = []
    for fused in "0", "1":
        monkeypatch.setenv("TM_BONDS_FUSED", fused)
        runs.append(MD._run_with_options(structures, LJModel(), constraints=per, ensemble=NVE(), timestep=4.0, steps=60))
    for at, c, tensors, native in zip(structures, per, *runs):
        assert np.abs(tensors.atoms.positions - native.atoms.positions).max() < 1e-8
        assert np.abs(tensors.atoms.get_velocities() - native.atoms.get_velocities()).max() < 1e-8
        value = internal_coordinate(tensors.atoms, "dihedral", c[0].dihedrals_deg[0][1])
        assert abs(value - internal_coordinate(at, "dihedral", c[0].dihedrals_deg[0][1])) < 1e-7

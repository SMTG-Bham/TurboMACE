"""Constraints and restraints for md and relax (#45): the classes (validation, repr, to_dict), RATTLE bond lengths,
fixed atoms, centre of mass, lines and planes, restraint forces against finite differences, degrees of freedom of the
thermostats, FixSymmetry (the operations and symmetric relaxations), conversion of ASE constraints, batching, and
ASE's optimisers as black-box oracles for constrained minima.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.constraints import FixAtoms as AseFixAtoms
from ase.constraints import FixBondLengths as AseFixBondLengths
from ase.constraints import FixedPlane as AseFixedPlane
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from relax_helpers import LJCalculator, LJModel
from turbomace.constraints import BatchConstraints, Constraint, constraints_from_ase, find_symmetry
from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin, md
from turbomace.relax import (LBFGS, ExpCell, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom,
                             FixedLine, FixedPlane, FixSymmetry, Hookean, NoCell, relax)

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.26):
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    return at


def molecules(kind="dimer", n_side=3, spacing=7.0, bond=3.3, seed=0):
    """Ar dimers or triangles on a grid in a periodic box, randomly oriented (LJ stand-ins for rigid molecules)."""
    rng = np.random.default_rng(seed)
    pos, pairs = [], []
    shape = np.array([[0, 0, 0], [bond, 0, 0]]) if kind == "dimer" else \
        np.array([[0, 0, 0], [bond, 0, 0], [bond / 2, bond * math.sqrt(3) / 2, 0]])
    shape = shape - shape.mean(0)  # centred: neighbouring molecules stay at least spacing - 2 x circumradius apart
    step, box = spacing, spacing * n_side
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
                base = len(pos)
                pos.extend(np.array([ix, iy, iz]) * step + 2.0 + shape @ q.T)
                k = len(shape)
                pairs += [(base + i, base + j) for i in range(k) for j in range(i + 1, k)]
    at = Atoms(f"Ar{len(pos)}", positions=pos, cell=[box] * 3, pbc=True)
    at.wrap()  # molecules straddle the boundary: the minimum image is taken from the start
    return at, pairs


def bond_errors(pos, pairs, cell, bond):
    p = np.asarray(pairs)
    r = pos[p[:, 0]] - pos[p[:, 1]]
    f = r @ np.linalg.inv(cell)
    r = (f - np.round(f)) @ cell
    return np.abs(np.linalg.norm(r, axis=1) - bond) / bond


# ---------------------------------------------------------------- classes

CONSTRAINTS = [FixAtoms([0, 2]), FixAtoms(mask=[True, False, True]), FixCom(), FixCartesian([1], (True, False, True)),
               FixedLine([0, 1], (0, 0, 2)), FixedPlane([3], (1, 1, 0)), FixBondLengths([(0, 1), (1, 2)]),
               FixBondLengths([(0, 1)], bondlengths=[1.5], tolerance=1e-8, maxiter=50), Hookean(0, 1, k=2.0, rt=1.5),
               Hookean(0, (1.0, 2.0, 3.0), 1.0), ExternalForce(0, 3, -0.2), FixSymmetry(symprec=1e-3),
               FixSymmetry(adjust_cell=False)]


@pytest.mark.parametrize("c", CONSTRAINTS, ids=repr)
def test_constraint_round_trip_and_repr(c):
    assert eval(repr(c)) == c  # the repr is the constructor call
    d = c.to_dict()
    assert Constraint.from_dict(d) == c and Constraint.from_dict(d).to_dict() == d
    import json

    assert Constraint.from_dict(json.loads(json.dumps(d))) == c


@pytest.mark.parametrize("make", [
    lambda: FixAtoms(), lambda: FixAtoms([0, 0]), lambda: FixAtoms([-1]), lambda: FixAtoms([0.5]),
    lambda: FixAtoms(mask=[1, 0]), lambda: FixCartesian([0], (False, False, False)), lambda: FixCartesian([0], (1, 2)),
    lambda: FixedLine([0], (0, 0, 0)), lambda: FixedLine([0], (1, 0)), lambda: FixedPlane([], (0, 0, 1)),
    lambda: FixedPlane([0], (float("nan"), 0, 1)), lambda: FixBondLengths([]), lambda: FixBondLengths([(0, 0)]),
    lambda: FixBondLengths([(0, 1), (1, 0)]), lambda: FixBondLengths([(0, 1)], bondlengths=[-1.0]),
    lambda: FixBondLengths([(0, 1)], tolerance=0), lambda: FixBondLengths([(0, 1)], maxiter=0),
    lambda: Hookean(0, 0, 1.0), lambda: Hookean(0, 1, k=0), lambda: Hookean(0, 1, k=1, rt=-1),
    lambda: Hookean(0, (0, 0, 1, 0), 1.0), lambda: ExternalForce(1, 1, 0.1), lambda: ExternalForce(0, 1, float("inf")),
    lambda: FixSymmetry(symprec=0), lambda: FixSymmetry(adjust_cell=1),
    lambda: Constraint.from_dict({"type": "FixNothing"})])
def test_invalid_constraints_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_indices_are_checked_against_the_structure():
    with pytest.raises(ValueError, match="structure 1.*out of range"):
        md([argon(), argon((1, 1, 1))], LJModel(), constraints=[FixAtoms([10])], steps=1)


# ---------------------------------------------------------------- restraint forces: gradients of their energies

@pytest.mark.parametrize("c", [Hookean(0, 1, k=3.0, rt=1.0), Hookean(2, (0.5, 0.2, -0.3), k=1.5, rt=0.2),
                               ExternalForce(1, 3, 0.7)], ids=repr)
def test_restraint_forces_are_minus_the_energy_gradient(c):
    rng = np.random.default_rng(1)
    at = Atoms("Ar4", positions=rng.uniform(0, 4, (4, 3)), cell=[6.0] * 3, pbc=True)
    data = c.bind(at)
    cell = torch.as_tensor(at.cell.array)[None]
    batch = SimpleNamespace(system=torch.zeros(4, dtype=torch.int64), cell=cell)
    bc = BatchConstraints([[(c, data)]], [0], 1, torch.device("cpu"), torch.ones(4), torch.ones(4))

    def energy_forces(x):
        f, e = torch.zeros(4, 3), torch.zeros(1)
        bc.forces(batch, torch.as_tensor(x), f, e)
        return float(e[0]), f.numpy()

    x0 = at.positions.copy()
    e0, f0 = energy_forces(x0)
    assert e0 != 0
    h = 1e-6
    for i in range(4):
        for k in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[i, k] += h
            xm[i, k] -= h
            fd = -(energy_forces(xp)[0] - energy_forces(xm)[0]) / (2 * h)
            assert abs(fd - f0[i, k]) < 1e-7


# ---------------------------------------------------------------- md

def test_md_fixed_atoms_do_not_move_and_temperature_counts_constrained_dof():
    """Langevin NVT with a quarter of the atoms fixed: they never move, the temperature uses 3n - 3 n_fixed degrees
    of freedom (no centre-of-mass term: fixed atoms anchor the structure) and its mean is the target."""
    structures = [argon(seed=s) for s in range(4)]
    fixed = list(range(0, 32, 4))
    rs = md(structures, LJModel(), ensemble=NVT(Langevin(friction=0.05)), temperature=60.0, timestep=5.0,
            steps=1500, constraints=[FixAtoms(fixed)], log_interval=5, seed=3)
    temps = []
    for at0, r in zip(structures, rs):
        assert not r.failed
        assert np.array_equal(r.atoms.positions[fixed], at0.positions[fixed])
        assert np.all(r.atoms.get_velocities()[fixed] == 0)
        log = r.log
        dof = 3 * 32 - 3 * len(fixed)
        assert np.allclose(log["temperature"], 2 * log["kinetic"] / (dof * units.kB))
        temps.append(log["temperature"][len(log) // 3:])
    mean = np.concatenate(temps).mean()
    # with the wrong count (3n - 3) the mean would read 60 * 72 / 93 = 46 K
    assert abs(mean - 60.0) < 3.0, mean


def test_md_fix_com_keeps_the_centre_of_mass():
    at = argon(seed=4)
    at.set_velocities(at.get_velocities() + np.array([0.01, -0.02, 0.005]))  # a drifting start
    r = md(at, LJModel(), ensemble=NVE(), fix_com=False, constraints=[FixCom()], timestep=4.0, steps=200,
           trajectory_interval=10)
    m = at.get_masses()
    com = (m[:, None, None] * np.moveaxis(r.trajectory, 1, 0)).sum(0) / m.sum()
    com0 = (m[:, None] * at.positions).sum(0) / m.sum()
    assert np.abs(com - com0).max() < 1e-10
    assert np.abs((m[:, None] * r.atoms.get_velocities()).sum(0)).max() < 1e-12
    dof = 3 * len(at) - 3
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (dof * units.kB))


def test_md_lines_planes_and_cartesian_components():
    at = argon(seed=5)
    d, n = np.array([1.0, 2.0, 2.0]) / 3, np.array([0.0, 0.6, 0.8])
    cons = [FixedLine([0, 5], d), FixedPlane([1, 7], n), FixCartesian([2], (True, False, True))]
    r = md(at, LJModel(), ensemble=NVT(Langevin(friction=0.05)), temperature=80, timestep=4.0, steps=300,
           constraints=cons, trajectory_interval=1)
    disp = r.trajectory - at.positions[None]
    for i in (0, 5):
        perp = disp[:, i] - np.outer(disp[:, i] @ d, d)
        assert np.abs(perp).max() < 1e-10 and np.abs(disp[:, i] @ d).max() > 1e-2
    for i in (1, 7):
        assert np.abs(disp[:, i] @ n).max() < 1e-10
    assert np.abs(disp[:, 2][:, [0, 2]]).max() < 1e-12 and np.abs(disp[:, 2, 1]).max() > 1e-2
    dof = 3 * len(at) - 4 - 2 - 2
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (dof * units.kB))


@pytest.mark.parametrize("kind", ["dimer", "triangle"])
def test_md_rattle_keeps_bond_lengths_and_conserves_energy(kind):
    """NVE with RATTLE: every bond length within the tolerance at every step, r_ij . v_ij = 0, and the total energy
    conserved as by velocity Verlet (the triangles exercise the coupled, coloured SHAKE sweeps)."""
    at, pairs = molecules(kind, bond=3.3)
    MaxwellBoltzmannDistribution(at, temperature_K=120, rng=np.random.default_rng(2))
    r = md(at, LJModel(), ensemble=NVE(), constraints=[FixBondLengths(pairs)], timestep=5.0, steps=400,
           trajectory_interval=1, log_interval=1)
    assert not r.failed
    cell = at.cell.array
    for frame in r.trajectory:
        assert bond_errors(frame, pairs, cell, 3.3).max() < 1e-9
    p = np.asarray(pairs)
    x, v = r.atoms.positions, r.atoms.get_velocities()
    rij = x[p[:, 0]] - x[p[:, 1]]
    f = rij @ np.linalg.inv(cell)
    rij = (f - np.round(f)) @ cell
    vij = v[p[:, 0]] - v[p[:, 1]]
    assert np.abs((rij * vij).sum(1)).max() / (3.3 * np.abs(v).max()) < 1e-9
    etot = r.log["energy"] + r.log["kinetic"]
    k = r.log["kinetic"].mean()
    assert np.abs(etot - etot[0]).max() < 0.02 * k, (np.abs(etot - etot[0]).max(), k)
    dof = 3 * len(at) - len(pairs) - 3
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (dof * units.kB))


@pytest.mark.parametrize("thermostat", [Langevin(friction=0.02), Bussi(tau=50.0)], ids=repr)
def test_md_rattle_thermostat_temperature(thermostat):
    """Rigid triangles thermostatted: the mean temperature over 3n - n_bonds - 3 degrees of freedom is the target."""
    structures = [molecules("triangle", seed=s)[0] for s in range(2)]
    pairs = molecules("triangle")[1]
    rs = md(structures, LJModel(), ensemble=NVT(thermostat), temperature=100.0, timestep=5.0, steps=1000,
            constraints=[FixBondLengths(pairs)], log_interval=5, seed=1)
    t = np.concatenate([r.log["temperature"][len(r.log) // 3:] for r in rs])
    # without the bonds in the count (3n - 3) the mean would read 100 * 159 / 240 = 66 K
    assert abs(t.mean() - 100.0) < 5.0, t.mean()


def test_md_hookean_and_external_force_conserve_energy():
    at = argon(seed=6, temperature=40)
    cons = [Hookean(0, 9, k=0.5, rt=3.0), Hookean(4, at.positions[4] + 0.1, k=0.3, rt=0.0), ExternalForce(1, 2, 0.02)]
    r = md(at, LJModel(), ensemble=NVE(), constraints=cons, timestep=2.0, steps=500, log_interval=1)
    etot = r.log["energy"] + r.log["kinetic"]
    plain = md(at, LJModel(), ensemble=NVE(), constraints=[], timestep=2.0, steps=1, log_interval=1)
    assert r.log["energy"][0] != plain.log["energy"][0]  # the restraint energy is in the reported energy
    assert np.abs(etot - etot[0]).max() < 2e-3 * len(at) * units.kB * 40
    # a spring to a point anchors the structure: no centre-of-mass term in the degrees of freedom
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (3 * len(at) * units.kB))


def test_md_per_structure_constraints_batch_like_single_runs():
    a, b = argon(seed=7), argon(seed=8)
    mol, pairs = molecules("dimer", n_side=2, seed=3)
    MaxwellBoltzmannDistribution(mol, temperature_K=80, rng=np.random.default_rng(1))
    per = [[FixAtoms([1, 2, 3])], None, [FixBondLengths(pairs), Hookean(0, 3, k=0.2, rt=4.0)]]
    kw = dict(ensemble=NVE(), timestep=4.0, steps=60)
    batched = md([a, b, mol], LJModel(), constraints=per, **kw)
    for at, c, rb in zip([a, b, mol], per, batched):
        alone = md(at, LJModel(), constraints=c or [], **kw)
        assert np.abs(alone.atoms.positions - rb.atoms.positions).max() < 1e-12
        assert np.allclose(alone.log["temperature"], rb.log["temperature"], rtol=1e-12, atol=0)


def test_md_reads_ase_constraints():
    at = argon(seed=9)
    at.set_constraint(AseFixAtoms(indices=[0, 1]))
    r = md(at, LJModel(), ensemble=NVT(Langevin()), steps=50)
    assert np.array_equal(r.atoms.positions[:2], at.positions[:2])
    free = md(at, LJModel(), ensemble=NVT(Langevin()), steps=50, constraints=[])
    assert not np.allclose(free.atoms.positions[:2], at.positions[:2])


def test_ase_constraints_convert():
    from ase.constraints import ExternalForce as AseExternalForce
    from ase.constraints import FixBondLength as AseFixBondLength
    from ase.constraints import FixCartesian as AseFixCartesian
    from ase.constraints import FixCom as AseFixCom
    from ase.constraints import FixedLine as AseFixedLine
    from ase.constraints import FixScaled
    from ase.constraints import Hookean as AseHookean

    at = Atoms("Ar4", positions=np.eye(4, 3) * 2, cell=[8.0] * 3, pbc=True)
    at.set_constraint([AseFixAtoms(indices=[0]), AseFixCom(), AseFixedLine(1, (0, 0, 1)),
                       AseFixedPlane([2], (0, 1, 0)), AseFixCartesian(3, mask=(True, False, False)),
                       AseFixBondLengths([(0, 1), (1, 2)]), AseFixBondLength(2, 3), AseHookean(0, 1, k=2.0, rt=1.0),
                       AseHookean(2, (1.0, 1.0, 1.0), k=1.0, rt=0.5), AseExternalForce(0, 3, 0.1)])
    assert constraints_from_ase(at) == [
        FixAtoms([0]), FixCom(), FixedLine([1], (0, 0, 1)), FixedPlane([2], (0, 1, 0)),
        FixCartesian([3], (True, False, False)), FixBondLengths([(0, 1), (1, 2)]), FixBondLengths([(2, 3)]),
        Hookean(0, 1, 2.0, 1.0), Hookean(2, (1.0, 1.0, 1.0), 1.0, 0.5), ExternalForce(0, 3, 0.1)]
    at.set_constraint(FixScaled(0, mask=(True, False, False)))  # no equivalent (FixInternals now converts)
    with pytest.raises(ValueError, match="no unambiguous"):
        md(at, LJModel(), steps=1)
    md(at, LJModel(), steps=1, constraints=None)  # ignored on request


def test_md_rejects_unsupported_combinations():
    at = argon()
    with pytest.raises(NotImplementedError, match="barostat"):
        md(at, LJModel(), ensemble=NPT(Bussi(), CRescale()), constraints=[FixAtoms([0])], steps=1)
    with pytest.raises(NotImplementedError, match="relax only"):
        md(at, LJModel(), constraints=[FixSymmetry()], steps=1)
    with pytest.raises(NotImplementedError, match="domains"):
        md(at, LJModel(), constraints=[FixAtoms([0])], domains="auto", steps=1)
    with pytest.raises(ValueError, match="constraints must be"):
        md(at, LJModel(), constraints="all", steps=1)
    with pytest.raises(ValueError, match="one list per structure"):
        md([at, at], LJModel(), constraints=[[FixAtoms([0])]], steps=1)


# ---------------------------------------------------------------- relax against ASE's optimisers (oracles)

def ase_relax(at, cons, fmax):
    from ase.optimize import LBFGS as AseLBFGS

    a = at.copy()
    a.set_constraint(cons)
    a.calc = LJCalculator()
    AseLBFGS(a, logfile=None).run(fmax=fmax, steps=5000)
    return a


def test_relax_fixed_atoms_matches_ase():
    rng = np.random.default_rng(0)
    at = bulk("Ar", "fcc", a=5.4, cubic=True) * (2, 2, 2)
    at.positions += rng.normal(0, 0.15, at.positions.shape)
    fixed = [0, 3, 9, 20]
    ref = ase_relax(at, AseFixAtoms(indices=fixed), 1e-5)
    r = relax(at, LJModel(), cell=NoCell(), fmax=1e-5, constraints=[FixAtoms(fixed)])
    assert r.converged
    assert np.array_equal(r.atoms.positions[fixed], at.positions[fixed])
    assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-8
    assert np.abs(r.atoms.positions - ref.positions).max() < 1e-3
    assert np.abs(r.atoms.get_forces()[fixed]).max() == 0
    # ASE constraints on the input are used by default
    at2 = at.copy()
    at2.set_constraint(AseFixAtoms(indices=fixed))
    r2 = relax(at2, LJModel(), cell=NoCell(), fmax=1e-5)
    assert np.allclose(r2.atoms.positions, r.atoms.positions, atol=1e-12)


def cluster13(seed=1, rattle=0.1):
    """A 13-atom cuboctahedral argon cluster, rattled (a compact minimum that both optimisers find quickly)."""
    h = 5.3 / 2
    shell = [p for p in np.array(np.meshgrid([-h, 0, h], [-h, 0, h], [-h, 0, h])).reshape(3, -1).T
             if np.count_nonzero(p) == 2]
    at = Atoms("Ar13", positions=[[0, 0, 0]] + shell, cell=[20.0] * 3, pbc=False)
    at.positions += 10.0
    at.positions += np.random.default_rng(seed).normal(0, rattle, at.positions.shape)
    return at


def test_relax_bonds_and_plane_match_ase():
    at = cluster13()
    d = at.get_all_distances()
    np.fill_diagonal(d, np.inf)
    pairs, used = [], set()
    for i in range(len(at)):  # three disjoint nearest-neighbour pairs, kept at their (rattled) lengths
        j = int(np.argmin(np.where([k in used for k in range(len(at))], np.inf, d[i])))
        if i not in used and j not in used and len(pairs) < 3:
            pairs.append((i, j))
            used |= {i, j}
    ref = ase_relax(at, [AseFixBondLengths(pairs), AseFixedPlane([5], (0, 0, 1))], 1e-5)
    r = relax(at, LJModel(), cell=NoCell(), fmax=1e-5, steps=3000,
              constraints=[FixBondLengths(pairs), FixedPlane([5], (0, 0, 1))])
    assert r.converged
    assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-8
    # the minimum is degenerate under x/y translations and rotations about z: compare the shapes
    assert np.abs(r.atoms.get_all_distances() - ref.get_all_distances()).max() < 1e-3
    lengths0 = np.array([at.get_distance(i, j) for i, j in pairs])
    lengths = np.array([r.atoms.get_distance(i, j) for i, j in pairs])
    assert np.abs(lengths - lengths0).max() < 1e-8
    assert abs(r.atoms.positions[5, 2] - at.positions[5, 2]) < 1e-10


def test_relax_variable_cell_with_fixed_atoms_and_rejections():
    at = argon(seed=1)
    at.positions += np.random.default_rng(2).normal(0, 0.1, at.positions.shape)
    r = relax(at, LJModel(), cell=ExpCell(), fmax=1e-4, constraints=[FixAtoms([0, 1])])
    assert r.converged
    # a fixed atom keeps its position in the reference frame: it moves affinely with the cell
    s0 = at.positions[:2] @ np.linalg.inv(at.cell.array)
    s1 = r.atoms.positions[:2] @ np.linalg.inv(r.atoms.cell.array)
    assert np.abs(s1 - s0).max() < 1e-10
    for c in (FixBondLengths([(0, 1)]), FixedLine([0], (1, 0, 0)), Hookean(0, 1, 1.0)):
        with pytest.raises(NotImplementedError, match="variable cell"):
            relax(at, LJModel(), cell=ExpCell(), constraints=[c])
    with pytest.raises(NotImplementedError, match="domains"):
        relax(at, LJModel(), constraints=[FixAtoms([0])], domains="auto")


def test_relax_fix_com_and_restraints():
    rng = np.random.default_rng(3)
    at = Atoms("Ar6", positions=rng.uniform(0, 7, (6, 3)) + 5, cell=[20.0] * 3, pbc=False)
    m = at.get_masses()
    r = relax(at, LJModel(), cell=NoCell(), fmax=1e-5, steps=3000, constraints=[FixCom()])
    assert r.converged
    assert np.abs((m[:, None] * (r.atoms.positions - at.positions)).sum(0)).max() < 1e-9
    # a spring between atoms 0 and 1 and a pulling force on 2-3: at the minimum every projected force vanishes
    r = relax(at, LJModel(), cell=NoCell(), fmax=1e-5, steps=3000,
              constraints=[Hookean(0, 1, k=1.0, rt=3.0), ExternalForce(2, 3, 0.002)])
    assert r.converged


# ---------------------------------------------------------------- FixSymmetry

@pytest.mark.parametrize("atoms, n_ops", [
    (bulk("Ar", "fcc", a=5.26), 48), (bulk("Ar", "fcc", a=5.26, cubic=True), 192),
    (bulk("NaCl", "rocksalt", a=5.6, cubic=True), 192), (bulk("Mg", "hcp", a=3.2, c=5.2), 24),
    (bulk("Si", "diamond", a=5.43), 48), (bulk("Fe", "bcc", a=2.87, cubic=True), 96),
    (bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 1, 1), 64)],
    ids=["fcc", "fcc-cubic", "rocksalt", "hcp", "diamond", "bcc-cubic", "bcc-tetragonal-supercell"])
def test_find_symmetry_counts(atoms, n_ops):
    rots, trans, perms = find_symmetry(atoms.cell.array, atoms.positions, atoms.numbers, 1e-4)
    assert len(rots) == n_ops
    assert np.allclose(np.einsum("gij,gkj->gik", rots, rots), np.eye(3), atol=1e-12)
    for q, t, p in zip(rots, trans, perms):  # every operation maps the crystal onto itself
        y = atoms.positions @ q.T + t
        f = (y - atoms.positions[p]) @ np.linalg.inv(atoms.cell.array)
        assert np.abs(f - np.round(f)).max() < 1e-8
        assert np.array_equal(atoms.numbers[p], atoms.numbers)


def test_find_symmetry_of_a_rattled_crystal_is_trivial():
    at = bulk("Ar", "fcc", a=5.26, cubic=True)
    at.positions += np.random.default_rng(0).normal(0, 0.05, at.positions.shape)
    assert len(find_symmetry(at.cell.array, at.positions, at.numbers, 1e-3)[0]) == 1


def simple_cubic(a=3.7):
    return Atoms("Ar", positions=[[0, 0, 0]], cell=[a] * 3, pbc=True) * (2, 2, 2)


def test_relax_fix_symmetry_keeps_the_space_group():
    """A simple-cubic argon supercell with a 1e-4 Angstrom rattle: with FixSymmetry (symprec 1e-3) the relaxation stays
    simple cubic (all 384 operations) and reaches the energy and cell of the hydrostatic relaxation of the ideal
    crystal."""
    ideal = simple_cubic()
    at = ideal.copy()
    at.positions += np.random.default_rng(5).normal(0, 1e-4, at.positions.shape)
    n_ops = len(find_symmetry(ideal.cell.array, ideal.positions, ideal.numbers, 1e-3)[0])
    assert n_ops == 384
    sym = relax(at, LJModel(), cell=ExpCell(), fmax=1e-5, steps=2000, constraints=[FixSymmetry(symprec=1e-3)])
    assert sym.converged
    a = sym.atoms
    assert len(find_symmetry(a.cell.array, a.positions, a.numbers, 1e-3)[0]) == n_ops
    hydro = relax(ideal, LJModel(), cell=ExpCell(hydrostatic_strain=True), fmax=1e-6, constraints=[])
    assert abs(sym.energy - hydro.energy) / len(at) < 1e-8
    assert np.allclose(sym.atoms.cell.lengths(), hydro.atoms.cell.lengths(), atol=1e-3)


def test_relax_fix_symmetry_matches_ase():
    pytest.importorskip("spglib")
    from ase.constraints import FixSymmetry as AseFixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS as AseLBFGS

    at = simple_cubic()
    at.positions += np.random.default_rng(5).normal(0, 1e-4, at.positions.shape)
    ref = at.copy()
    ref.set_constraint(AseFixSymmetry(ref, symprec=1e-3))
    ref.calc = LJCalculator()
    AseLBFGS(FrechetCellFilter(ref), logfile=None).run(fmax=1e-5, steps=2000)
    r = relax(at, LJModel(), cell=ExpCell(), fmax=1e-5, constraints=[FixSymmetry(symprec=1e-3)])
    assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-8


def test_md_bonds_with_fixed_atoms_and_planes_on_shared_atoms():
    """Constraint classes acting on the same atoms (a bond with one end fixed, another with one end in a plane): the
    projections alternate until all hold together."""
    at, pairs = molecules("dimer", n_side=2, seed=6)
    MaxwellBoltzmannDistribution(at, temperature_K=100, rng=np.random.default_rng(3))
    i0, j0 = pairs[0]
    i1, _ = pairs[1]
    n = np.array([0.0, 0.0, 1.0])
    r = md(at, LJModel(), ensemble=NVT(Langevin(friction=0.05)), temperature=100, timestep=4.0, steps=150,
           constraints=[FixBondLengths(pairs), FixAtoms([i0]), FixedPlane([i1], n)], trajectory_interval=1)
    lengths = np.array([at.get_distance(i, j, mic=True) for i, j in pairs])
    for frame in r.trajectory:
        assert np.allclose(frame[i0], at.positions[i0], rtol=0, atol=0)
        assert abs((frame[i1] - at.positions[i1]) @ n) < 1e-9
        p = np.asarray(pairs)
        d = frame[p[:, 0]] - frame[p[:, 1]]
        f = d @ np.linalg.inv(at.cell.array)
        d = (f - np.round(f)) @ at.cell.array
        assert np.abs(np.linalg.norm(d, axis=1) - lengths).max() < 1e-8
    assert np.abs(r.trajectory[-1][pairs[0][1]] - at.positions[j0]).max() > 1e-2  # the free end moved


def test_removed_dof_counts_overlapping_constraints_once():
    from turbomace import constraints as cm
    from ase.build import molecule
    at = molecule("H2O")
    at.positions[:] += 0.1 * np.arange(9).reshape(3, 3) ** 0.5

    def dof(*cons):
        return cm.removed_dof([(c, c.bind(at)) for c in cons])

    assert dof(FixAtoms([0, 1])) == 6
    assert dof(FixAtoms([0, 1]), FixBondLengths([(0, 1)])) == 6
    assert dof(FixBondLengths([(0, 1)])) == 1
    assert dof(FixBondLengths([(0, 1), (1, 2)]), FixAtoms([2])) == 5
    assert dof(FixedPlane([0], (1, 0, 0)), FixedLine([0], (0, 0, 1))) == 2
    assert dof(FixedPlane([0], (0, 0, 1)), FixedPlane([0], (0, 0, 1))) == 1
    assert dof(FixCartesian([0], (True, False, False)), FixedPlane([0], (1, 0, 0))) == 1
    assert dof(FixedLine([0], (0, 0, 1)), FixBondLengths([(0, 1)])) == 3
    assert dof(FixedPlane([1], (0, 0, 1)), FixBondLengths([(0, 1)]), FixAtoms([0])) == 5

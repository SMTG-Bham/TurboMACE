"""Constraints and restraints for md and relax: the classes (validation, repr, to_dict), RATTLE bond lengths,
fixed atoms, centre of mass, lines and planes, restraint forces against finite differences, degrees of freedom of the
thermostats, FixSymmetry (the operations and symmetric relaxations), conversion of ASE constraints, batching, and
ASE's optimisers as black-box oracles for constrained minima.
"""

import math
import warnings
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

from support.constraint_helpers import bond_errors
from support.devices import requires_cuda
from support.relax_helpers import LJCalculator, LJModel, cluster13
from turbomace.constraints import BatchConstraints, Constraint, constraints_from_ase, find_symmetry
from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin, MD
from turbomace.relax import (BFGS, LBFGS, ExpCell, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom,
                             FixedLine, FixedPlane, FixInternals, FixSymmetry, FrechetCell, GradientDescent, Hookean,
                             NoCell, Relaxation, StrainCell, UnitCell)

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


# ---------------------------------------------------------------- classes

CONSTRAINTS = [FixAtoms(mask=[True, False, True]), FixCom(), FixCartesian([1], (True, False, True)),
               FixedLine([0, 1], (0, 0, 2)), FixedPlane([3], (1, 1, 0)),
               FixBondLengths([(0, 1)], bondlengths=[1.5], tolerance=1e-8, maxiter=50), Hookean(0, (1.0, 2.0, 3.0), 1.0),
               ExternalForce(0, 3, -0.2), FixSymmetry(adjust_cell=False)]


def _skewed(name):
    """Structures where rounding the fractional coordinates is far from the nearest image."""
    if name == "LiCoO2":  # the primitive rhombohedral cell, repeated in two directions
        a, c = 2.816, 14.05
        cell = np.array([[a / 2, a / 12 ** 0.5, c / 3], [-a / 2, a / 12 ** 0.5, c / 3], [0, -a / 3 ** 0.5, c / 3]])
        at = Atoms("LiCoO2", scaled_positions=[[x] * 3 for x in (0.5, 0, 0.26, -0.26)], cell=cell, pbc=True)
        at = at * (4, 4, 1)
        at.rattle(0.02, seed=0)  # no two images of a pair at the same distance
        return at
    positions = [[0, 4.9, 0], [0, 0, 0], [3, 1, 4.5], [7, 6, 9]]
    if name == "tilted box":  # a cubic lattice of 10 Angstrom, its second vector tilted by 32
        return Atoms("H4", positions=positions, cell=[[10, 0, 0], [32, 10, 0], [0, 0, 10]], pbc=True)
    # the third vector repeats nothing, so its direction must not matter
    return Atoms("H4", positions=positions, cell=[[10, 0, 0], [0, 10, 0], [35, 25, 20]], pbc=[True, True, False])


@pytest.mark.parametrize("name", ["tilted box", "LiCoO2", "slab"])
def test_constraints_use_the_nearest_image_in_skewed_cells(name):
    """Bond lengths, internal coordinates and restraints take the shortest of 13 images along each periodic vector.
    Rounding in the cell as given and comparing 27 images missed it, by 1.6 Angstrom for one O-O pair of LiCoO2."""
    at = _skewed(name)
    i, j = np.triu_indices(len(at), 1)
    images = np.stack(np.meshgrid(*[np.arange(-6, 7) * p for p in at.pbc], indexing="ij"), -1).reshape(-1, 3)
    r = (at.positions[i] - at.positions[j])[:, None] + images @ at.cell.array
    distance = np.linalg.norm(r, axis=2).min(1)
    lengths = np.sqrt(FixBondLengths(np.stack([i, j], 1)).bind(at)["d2"])
    np.testing.assert_allclose(lengths, distance, rtol=0, atol=1e-9)
    rounded = at.positions[i] - at.positions[j]
    rounded -= np.round(rounded @ np.linalg.inv(at.cell.array)) * at.pbc @ at.cell.array
    k = np.argmax(np.linalg.norm(rounded, axis=1) - distance)  # the pair that rounding misses by the most
    a, b, d = int(i[k]), int(j[k]), distance[k]
    assert np.linalg.norm(rounded[k]) > d + 0.4
    assert FixInternals(bonds=[(None, (a, b))]).bind(at)["target"][0] == pytest.approx(d, abs=1e-9)
    chain = FixInternals(angles_deg=[(None, (a, b, a - 1 if a else 3))]).bind(at)["angle"]
    x = at.positions[chain[0][0]] + chain[1][0] @ at.cell.array  # an angle unwraps its atoms link by link
    assert np.linalg.norm(x[0] - x[1]) == pytest.approx(d, abs=1e-9)
    for restraint, sign in ((Hookean(a, b, k=1.0), 1), (ExternalForce(a, b, f_ext=1.0), -1)):
        data = restraint.bind(at)
        r = sign * (at.positions[a] - at.positions[b]) + data["image"][0] @ at.cell.array
        assert np.linalg.norm(r) == pytest.approx(d, abs=1e-9)


@pytest.mark.parametrize("c", CONSTRAINTS, ids=repr)
def test_constraint_round_trip_and_repr(c):
    assert eval(repr(c)) == c  # the repr is the constructor call
    d = c.to_dict()
    assert Constraint.from_dict(d) == c and Constraint.from_dict(d).to_dict() == d
    import json

    assert Constraint.from_dict(json.loads(json.dumps(d))) == c


@pytest.mark.parametrize("make", [
    lambda: FixAtoms([0, 0]), lambda: FixCartesian([0], (False, False, False)), lambda: FixedLine([0], (0, 0, 0)),
    lambda: FixedPlane([0], (float("nan"), 0, 1)), lambda: FixBondLengths([(0, 1), (1, 0)]),
    lambda: Hookean(0, 1, k=0), lambda: ExternalForce(1, 1, 0.1), lambda: FixSymmetry(symprec=0),
    lambda: Constraint.from_dict({"type": "FixNothing"})])
def test_invalid_constraints_are_rejected(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("make, message", [
    (lambda: FixAtoms(), "FixAtoms needs indices or mask"),
    (lambda: FixAtoms([0], mask=[True]), "FixAtoms needs indices or mask"),
    (lambda: FixAtoms(mask=[0, 1]), "mask must be booleans"),
    (lambda: FixCartesian([0], (True, False)), "mask must be 3 booleans"),
    (lambda: FixCartesian([0], (2, 0, 0)), "mask must be 3 booleans"),
    (lambda: Hookean(0, 0, k=1.0), "a1 and a2 must be different atoms"),
    (lambda: Hookean(0, 1.5, k=1.0), "a2 must be an atom index or a point"),
    (lambda: Hookean(0, (1.0, 0.0, 0.0, 2.0), k=1.0), "Hookean to a plane"),
    (lambda: ExternalForce(2, 2, 0.1), "a1 and a2 must be different atoms"),
    (lambda: FixBondLengths([(0, 1), (2,)]), "pairs must be a sequence of atom index pairs"),
    (lambda: FixBondLengths([(0, 0)]), "a pair joins an atom to itself"),
    (lambda: FixBondLengths([(0, 1)], bondlengths=[1.0, 2.0]), "bondlengths must be one positive length per pair"),
    (lambda: FixBondLengths([(0, 1)], bondlengths=[-1.0]), "bondlengths must be one positive length per pair"),
    (lambda: FixSymmetry(adjust_positions=1), "adjust_positions must be True or False"),
    (lambda: FixSymmetry(rotations=[np.eye(3, dtype=int)]), "rotations and translations go together"),
    (lambda: FixSymmetry(rotations="abc", translations=[(0, 0, 0)]), "rotations must be integer 3x3 matrices"),
    (lambda: FixSymmetry(rotations=[0.5 * np.eye(3)], translations=[(0, 0, 0)]),
     "rotations must be a sequence of integer 3x3 matrices"),
    (lambda: FixSymmetry(rotations=np.eye(4, dtype=int), translations=[(0, 0, 0)]),
     "rotations must be a sequence of integer 3x3 matrices"),
    (lambda: FixSymmetry(rotations=[np.eye(3, dtype=int)], translations="abc"),
     "translations must be one fractional 3-vector per rotation, got"),
    (lambda: FixSymmetry(rotations=[np.eye(3, dtype=int)], translations=[(0, 0, 0), (0.5, 0, 0)]),
     r"translations must be one finite fractional 3-vector per rotation \(1\)"),
    (lambda: FixSymmetry(rotations=[np.eye(3, dtype=int)], translations=[(float("nan"), 0, 0)]),
     "translations must be one finite fractional 3-vector"),
    (lambda: FixInternals(bondcombos=[(1.0, ())]), "bondcombos: invalid terms"),
    (lambda: FixInternals(bondcombos=[(1.0, ((0, 1, float("nan")),))]), "bondcombos: invalid terms"),
    (lambda: FixInternals(angles_deg=[(100.0, 5)]), "angles_deg entries are"),
])
def test_invalid_constraints_name_the_problem(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_binding_refuses_structures_a_constraint_cannot_hold():
    from turbomace.constraints import symmetrize

    with pytest.raises(ValueError, match="FixBondLengths: a pair of atoms sits at the same position"):
        FixBondLengths([(0, 1)]).bind(Atoms("Ar2", positions=[[1.0, 1.0, 1.0]] * 2))
    cluster = Atoms("Ar2", positions=[[0, 0, 0], [0, 0, 3.7]], cell=[10, 10, 10], pbc=(True, True, False))
    with pytest.raises(ValueError, match="FixSymmetry needs a structure periodic in all three directions"):
        FixSymmetry().bind(cluster)
    with pytest.raises(ValueError, match="symmetrize needs a structure periodic in all three directions"):
        symmetrize(cluster)
    with pytest.raises(ValueError, match="rotations and translations go together"):
        symmetrize(argon(), translations=[(0, 0, 0)])


def test_constraints_argument_and_driver_flags_are_checked():
    from turbomace.constraints import bind_all
    from turbomace.constraints.batch import per_structure

    with pytest.raises(ValueError, match="constraints must be a list of turbomace constraints, got 5"):
        per_structure(5, [argon()])

    class _RelaxOnlyForTest(Constraint):
        in_md = False

    class _MDOnlyForTest(Constraint):
        in_relax = False

    class _FixedCellOnlyForTest(Constraint):
        variable_cell = False

    at = argon()
    with pytest.raises(NotImplementedError, match="_RelaxOnlyForTest is implemented for relax only, not md"):
        bind_all([[_RelaxOnlyForTest()]], [at], "md")
    with pytest.raises(NotImplementedError, match="_MDOnlyForTest is implemented for md only, not relax"):
        bind_all([[_MDOnlyForTest()]], [at], "relax")
    message = r"_FixedCellOnlyForTest with a variable cell is not implemented; use cell=NoCell\(\) \(structure 0\)"
    with pytest.raises(NotImplementedError, match=message):
        bind_all([[_FixedCellOnlyForTest()]], [at], "relax", variable_cell=True)
    (bound,), = bind_all([[_RelaxOnlyForTest()]], [at], "relax")
    assert isinstance(bound[0], _RelaxOnlyForTest) and bound[1] == {}


def test_indices_are_checked_against_the_structure():
    with pytest.raises(ValueError, match="structure 1.*out of range"):
        MD(LJModel(), constraints=[FixAtoms([10])]).run([argon(), argon((1, 1, 1))], steps=1)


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
    rs = MD(LJModel(), ensemble=NVT(Langevin(friction=0.05)), timestep=5.0, constraints=[FixAtoms(fixed)], log_interval=5, seed=3).run(structures, temperature=60.0, steps=750)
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
    r = MD(LJModel(), ensemble=NVE(), fix_com=False, constraints=[FixCom()], timestep=4.0, trajectory_interval=10).run(at, steps=200)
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
    r = MD(LJModel(), ensemble=NVT(Langevin(friction=0.05)), timestep=4.0, constraints=cons, trajectory_interval=1).run(at, temperature=80, steps=300)
    disp = r.trajectory - at.positions[None]
    for i in (0, 5):
        perp = disp[:, i] - np.outer(disp[:, i] @ d, d)
        assert np.abs(perp).max() < 1e-10 and np.abs(disp[:, i] @ d).max() > 1e-2
    for i in (1, 7):
        assert np.abs(disp[:, i] @ n).max() < 1e-10
    assert np.abs(disp[:, 2][:, [0, 2]]).max() < 1e-12 and np.abs(disp[:, 2, 1]).max() > 1e-2
    dof = 3 * len(at) - 4 - 2 - 2
    assert np.allclose(r.log["temperature"], 2 * r.log["kinetic"] / (dof * units.kB))


@pytest.mark.parametrize("fixed", [(), (0,), (0, 1)])
@pytest.mark.parametrize("unit_weights", [True, False])
def test_coupled_bonds_match_sweeps_for_mixed_components_and_virials(monkeypatch, fixed, unit_weights):
    from ase.build import molecule
    from turbomace.constraints import bind_all, bonds

    # Two water molecules, one crossing the cell, a three-bond star, a single bond, a chain of ten bonds and one of 39,
    # which has too many for a direct solve. Shuffle the bonds and reverse some.
    rng = np.random.default_rng(305)
    water = molecule("H2O")
    water.translate([.1, .1, .1])
    second = water.copy()
    second.translate([6., 6., 6.])
    at = water + second
    at += Atoms("CH3", positions=[[4, 4, 4], [4.8, 4.6, 4], [4, 4.5, 4.9], [3.3, 4.5, 3.4]])
    at += Atoms("OH", positions=[[8, 3, 2], [9, 3, 2]])
    at += Atoms("C11", positions=[[2 + i, 9 + i % 2, 5] for i in range(11)])
    at += Atoms("C40", positions=[[i, 2 + .2 * i + i % 2, 14] for i in range(40)])
    at.set_cell([[16, 0, 0], [1., 15, 0], [0, 1., 17.]])
    at.pbc = True
    at.wrap()
    pairs = [(0, 1), (2, 0), (1, 2), (3, 4), (3, 5), (4, 5), (6, 7), (8, 6), (6, 9), (11, 10)]
    pairs.extend((i, i + 1) for i in range(12, 62) if i != 22)
    rng.shuffle(pairs)
    cons = [FixBondLengths(pairs, tolerance=1.e-12)]
    if fixed:
        cons.append(FixAtoms(fixed))
    bound = bind_all([cons], [at], "md")
    batch = SimpleNamespace(system=torch.zeros(len(at), dtype=torch.int64), cell=torch.as_tensor(at.cell.array[None]))
    mass = torch.as_tensor(at.get_masses())
    pos = torch.as_tensor(at.positions)
    velocity, force = [torch.from_numpy(rng.standard_normal(pos.shape)) for _ in range(2)]
    velocity[list(fixed)] = 0.
    drift = pos + .02 * velocity

    def run(limit, fused="0"):
        monkeypatch.setattr(bonds, "_DIRECT_LIMIT", limit)
        monkeypatch.setenv("TM_BONDS_FUSED", fused)
        weights = torch.ones_like(mass) if unit_weights else 1. / mass
        bc = BatchConstraints.build(bound, [0], 1, torch.device("cpu"), weights, mass)
        if fused == "0":
            parts = bc.internal[0].parts
            assert sum(isinstance(p, bonds._CoupledBonds) for p in parts) == (3 if limit else 0)
            assert sum(isinstance(p, bonds._Sweeps) for p in parts) == 1
        else:
            assert sorted(g.args.n_groups for g in bc.internal[0].groups) == ([2, 4] if limit else [6])
        x, v, f = drift.clone(), velocity.clone(), force.clone()
        ctx = bc._ctx(batch)
        bc.internal[0].adjust_positions(ctx, pos, x)
        bc.internal[0].project(ctx, v, x)
        if fixed:
            assert torch.equal(x[list(fixed)], pos[list(fixed)])
            assert torch.equal(v[list(fixed)], velocity[list(fixed)])
        virial = torch.zeros(1, 3, 3)
        bc.forces(batch, pos, f, torch.zeros(1), virial=virial)
        shake = bc.shake_virial(batch, pos, drift, .02, .04)
        return x, v, f, virial, shake

    swept = run(0)
    for other in run(8), run(8, "1"), run(0, "1"):
        for a, b in zip(other, swept):
            torch.testing.assert_close(a, b, rtol=1.e-9, atol=2.e-9)


@pytest.mark.parametrize("fused", ["0", "1", "coordinates"])
def test_dependent_rigid_bonds_fall_back_without_changing_input_before_sweeps(monkeypatch, fused):
    from turbomace.constraints import bind_all, bonds

    monkeypatch.setenv("TM_BONDS_FUSED", "0" if fused == "0" else "1")
    # A redundant distance on a line makes both linear systems singular.
    at = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    pairs = [(0, 1), (1, 2), (2, 0)]
    cons = FixInternals(bonds=[(None, p) for p in pairs]) if fused == "coordinates" else FixBondLengths(pairs)
    bound = bind_all([[cons]], [at], "md")
    bc = BatchConstraints.build(bound, [0], 1, torch.device("cpu"), torch.ones(3), torch.ones(3))
    batch = SimpleNamespace(system=torch.zeros(3, dtype=torch.int64), cell=torch.eye(3)[None])
    ctx = bc._ctx(batch)
    packed = bc.internal[0]
    assert len(packed.groups) == 1 if fused != "0" else isinstance(packed.parts[0], bonds._CoupledBonds)
    pos = torch.as_tensor(at.positions)
    v = torch.tensor([[1., 0, 0], [-2., 0, 0], [1., 0, 0]])
    trial = pos + .01 * v
    packed.adjust_positions(ctx, pos, trial)
    packed.project(ctx, v, pos)
    torch.testing.assert_close(trial, pos, rtol=0, atol=1.e-9)
    torch.testing.assert_close(v, torch.zeros_like(v), rtol=0, atol=1.e-9)


DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])]
KINDS = ["bonds", "coordinates"]


def _molecules_batch(n, device, kind, **options):
    """``n`` rigid waters, four-atom stars and pairs in one periodic structure each, with one fixed atom. ``kind``: held
    by ``FixBondLengths``, or by ``FixInternals`` with an angle, a dihedral angle and a bond combination."""
    from turbomace.constraints import bind_all

    rng = np.random.default_rng(7)
    unit = Atoms("OH2CH3NH", positions=[[0, 0, 0], [.96, 0, 0], [-.24, .93, 0], [4, 4, 4], [4.8, 4.6, 4], [4, 4.5, 4.9],
                                        [3.3, 4.5, 3.4], [7, 1, 1], [8, 1, 1]], cell=[9, 9, 9], pbc=True)
    structures, speeds = [], []
    for _ in range(n):
        at = unit.copy()
        at.rattle(.05, rng=rng)
        at.wrap()
        structures.append(at)
        speeds.append(rng.normal(scale=.1, size=(len(at), 3)))
    pairs = [(0, 1), (2, 0), (1, 2), (3, 4), (3, 5), (6, 3), (7, 8)]
    cons = FixBondLengths(pairs, **options) if kind == "bonds" else FixInternals(
        bonds=[(None, p) for p in pairs[1:]], angles_deg=[(None, (4, 3, 5))], dihedrals_deg=[(None, (4, 3, 5, 6))],
        bondcombos=[(None, ((0, 1, 1.), (1, 2, -.5)))], **options)
    bound = bind_all([[cons, FixAtoms([7])]] * n, structures, "md")
    mass = torch.as_tensor(np.concatenate([a.get_masses() for a in structures]), device=device)
    m = len(unit)
    ctx = SimpleNamespace(system=torch.arange(n, device=device).repeat_interleave(m),
                          cell=torch.as_tensor(np.stack([a.cell.array for a in structures]), device=device))
    bc = BatchConstraints.build(bound, [m * i for i in range(n)], n, torch.device(device), 1. / mass, mass)
    pos = torch.as_tensor(np.concatenate([a.positions for a in structures]), device=device)
    v = torch.as_tensor(np.concatenate(speeds), device=device)
    return bc, ctx, pos, v


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_bonds_solve_each_molecule_alone(device, kind):
    """A molecule's bits do not depend on the batch, the CPU's threads or the sum of the other speeds."""
    out = {}
    for n in (1, 400):
        bc, ctx, pos, v = _molecules_batch(n, device, kind)
        assert bc.zero_drift and [g.args.n_groups for g in bc.internal[0].groups] == [3 * n]
        bc.project(ctx, v, pos)
        assert not v.view(n, -1, 3)[:, 7].any()
        bc.adjust_velocities(ctx, pos, v, .5)
        x = pos + .5 * v
        f = v.clone()
        bc.forces(ctx, x, f, torch.zeros(n, device=device))
        bc.check()
        out[n] = [t[:9].cpu() for t in (x, v, f)]
        # the lengths of every structure
        for i, j in ((0, 1), (0, 2), (3, 6), (7, 8)):
            before, after = (t.view(n, -1, 3)[:, i] - t.view(n, -1, 3)[:, j] for t in (pos, x))
            before, after = before - 9 * torch.round(before / 9), after - 9 * torch.round(after / 9)
            torch.testing.assert_close(before.norm(dim=1), after.norm(dim=1), rtol=1e-10 if kind == "bonds" else 1e-9,
                                       atol=0.)
    for alone, batched in zip(out[1], out[400]):
        assert torch.equal(alone, batched)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_bonds_drift_as_corrected_positions(device, kind):
    bc, ctx, pos, v = _molecules_batch(3, device, kind)
    bc.project(ctx, v, pos)
    x = pos + .5 * v
    bc.adjust_positions(ctx, pos, x)
    before = v.clone()
    bc.adjust_velocities(ctx, pos, v, .5)
    torch.testing.assert_close(pos + .5 * v, x, rtol=0., atol=1e-12)
    assert (v - before).abs().max() > 1e-6


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_bonds_warn_when_they_miss_the_tolerance(device, kind):
    bc, ctx, pos, v = _molecules_batch(2, device, kind, tolerance=1e-15, maxiter=1)
    x = pos + 3. * v
    with pytest.warns(RuntimeWarning, match="(FixBondLengths: SHAKE|FixInternals: the position correction).* did not converge in 1 sweeps"):
        bc.adjust_positions(ctx, pos, x)
        bc.check()
    with warnings.catch_warnings():  # once
        warnings.simplefilter("error")
        bc.adjust_positions(ctx, pos, pos + 3. * v)
        bc.check()


def test_md_rattle_keeps_bond_lengths_and_conserves_energy():
    """NVE with RATTLE on triangles: every bond length within the tolerance at every step, r_ij . v_ij = 0, and the
    total energy conserved as by velocity Verlet (the coupled, coloured SHAKE sweeps)."""
    at, pairs = molecules("triangle", bond=3.3)
    MaxwellBoltzmannDistribution(at, temperature_K=120, rng=np.random.default_rng(2))
    r = MD(LJModel(), ensemble=NVE(), constraints=[FixBondLengths(pairs)], timestep=5.0, trajectory_interval=1, log_interval=1).run(at, steps=400)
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


def test_md_rattle_thermostat_temperature():
    """Rigid triangles thermostatted (Bussi): the mean temperature over 3n - n_bonds - 3 degrees of freedom is the
    target."""
    structures = [molecules("triangle", seed=s)[0] for s in range(2)]
    pairs = molecules("triangle")[1]
    rs = MD(LJModel(), ensemble=NVT(Bussi(tau=50.0)), timestep=5.0, constraints=[FixBondLengths(pairs)], log_interval=5, seed=1).run(structures, temperature=100.0, steps=1000)
    t = np.concatenate([r.log["temperature"][len(r.log) // 3:] for r in rs])
    # without the bonds in the count (3n - 3) the mean would read 100 * 159 / 240 = 66 K
    assert abs(t.mean() - 100.0) < 5.0, t.mean()


def test_md_hookean_and_external_force_conserve_energy():
    at = argon(seed=6, temperature=40)
    cons = [Hookean(0, 9, k=0.5, rt=3.0), Hookean(4, at.positions[4] + 0.1, k=0.3, rt=0.0), ExternalForce(1, 2, 0.02)]
    r = MD(LJModel(), ensemble=NVE(), constraints=cons, timestep=2.0, log_interval=1).run(at, steps=500)
    etot = r.log["energy"] + r.log["kinetic"]
    plain = MD(LJModel(), ensemble=NVE(), constraints=[], timestep=2.0, log_interval=1).run(at, steps=1)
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
    batched = MD._run_with_options([a, b, mol], LJModel(), constraints=per, **kw)
    for at, c, rb in zip([a, b, mol], per, batched):
        alone = MD._run_with_options(at, LJModel(), constraints=c or [], **kw)
        assert np.abs(alone.atoms.positions - rb.atoms.positions).max() < 1e-12
        assert np.allclose(alone.log["temperature"], rb.log["temperature"], rtol=1e-12, atol=0)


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
        MD(LJModel()).run(at, steps=1)
    MD(LJModel(), constraints=None).run(at, steps=1)  # ignored on request


@pytest.mark.parametrize("positions, cell", [(False, True), (True, False)])
def test_ase_symmetry_conversion_preserves_flags(positions, cell):
    from ase.constraints import FixSymmetry as AseFixSymmetry

    pytest.importorskip("spglib")
    atoms = bulk("Ar", "fcc", a=5.3, cubic=True)
    atoms.set_constraint(AseFixSymmetry(atoms, symprec=0.005, adjust_positions=positions, adjust_cell=cell))
    constraint, = constraints_from_ase(atoms)
    assert isinstance(constraint, FixSymmetry)
    assert (constraint.symprec, constraint.adjust_positions, constraint.adjust_cell) == (0.005, positions, cell)


def test_md_rejects_unsupported_combinations():
    at = argon()
    MD(LJModel(), ensemble=NPT(Bussi(), CRescale()), constraints=[FixAtoms([0])]).run(at, steps=1)
    MD(LJModel(), constraints=[FixSymmetry()]).run(at, steps=1)
    with pytest.raises(ValueError, match="distributed"):
        MD(LJModel(), constraints=[FixAtoms([0])], domains="auto").run(at, steps=1)
    with pytest.raises(ValueError, match="constraints must be"):
        MD(LJModel(), constraints="all").run(at, steps=1)
    with pytest.raises(ValueError, match="one list per structure"):
        MD(LJModel(), constraints=[[FixAtoms([0])]]).run([at, at], steps=1)
    with pytest.raises(ValueError, match="noise"):
        MD(LJModel(), noise="random")
    with pytest.raises(ValueError, match="domains="):
        MD(LJModel()).run(at, checkpoint_dir="ck", steps=1)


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
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[FixAtoms(fixed)]).run(at, fmax=1e-5)
    assert r.converged
    assert np.array_equal(r.atoms.positions[fixed], at.positions[fixed])
    assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-8
    assert np.abs(r.atoms.positions - ref.positions).max() < 1e-3
    assert np.abs(r.atoms.get_forces()[fixed]).max() == 0
    # ASE constraints on the input are used by default
    at2 = at.copy()
    at2.set_constraint(AseFixAtoms(indices=fixed))
    r2 = Relaxation(LJModel(), cell=NoCell()).run(at2, fmax=1e-5)
    assert np.allclose(r2.atoms.positions, r.atoms.positions, atol=1e-12)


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
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[FixBondLengths(pairs), FixedPlane([5], (0, 0, 1))]).run(at, fmax=1e-5, steps=3000)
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
    r = Relaxation(LJModel(), cell=ExpCell(), constraints=[FixAtoms([0, 1])]).run(at, fmax=1e-4)
    assert r.converged
    # a fixed atom keeps its position in the reference frame: it moves affinely with the cell
    s0 = at.positions[:2] @ np.linalg.inv(at.cell.array)
    s1 = r.atoms.positions[:2] @ np.linalg.inv(r.atoms.cell.array)
    assert np.abs(s1 - s0).max() < 1e-10
    # every constraint runs with a variable cell, except bonds and internals with StrainCell (the atoms follow
    # the cell there, as with ASE's StrainFilter, so the strain would stretch them)
    for c in (FixBondLengths([(0, 1)]), FixInternals(angles_deg=[(None, (0, 1, 2))])):
        with pytest.raises(NotImplementedError, match="StrainCell"):
            Relaxation(LJModel(), cell=StrainCell(), constraints=[c]).run(at)
    r = Relaxation(LJModel(), cell=StrainCell(), constraints=[FixedLine([0], (1, 0, 0)), Hookean(0, [1.0, 2.0, 3.0], 1.0)]).run(at, fmax=1e-4)
    assert r.converged and np.allclose(r.atoms.get_scaled_positions(), at.get_scaled_positions(), atol=1e-12)
    with pytest.raises(ValueError, match="distributed"):
        Relaxation(LJModel(), constraints=[FixAtoms([0])], domains="auto").run(at)
    from turbomace.domain_decomposition.constraints import domain_constraints

    for c in (FixBondLengths([(0, 1)]), FixedLine([0], (1, 0, 0)), FixCartesian([0])):  # the Cartesian step: one device
        with pytest.raises(NotImplementedError, match="domains="):
            domain_constraints([c], at, "relax", variable_cell=True)
    assert domain_constraints([FixAtoms([0]), FixCom()], at, "relax", variable_cell=True)[1]
    assert domain_constraints([FixedLine([0], (1, 0, 0))], at, "relax", variable_cell=False)[1]


def _pair_restraint_case():
    at = Atoms("Ar4", positions=[[0.5, 0.2, 0.1], [2.9, 1.1, 0.4], [1.0, 3.3, 2.2], [3.4, 3.0, 3.1]],
               cell=[[6.0, 0.4, 0.0], [0.0, 5.5, 0.3], [0.2, 0.0, 5.8]], pbc=True)
    cons = [Hookean(0, 1, k=0.7, rt=1.5), Hookean(2, 3, k=0.3), ExternalForce(1, 2, 0.05)]
    return at, cons


def test_pair_restraint_virial_is_the_strain_derivative_of_the_restraint_energy():
    """The virial the restraints add (dE/d eps_ab = -f_a r_b per pair) equals the finite-difference derivative of
    their energy under a general homogeneous strain of the positions and the cell; the spring to a point has none."""
    from turbomace.constraints import bind_all

    at, cons = _pair_restraint_case()
    bound = bind_all([cons], [at], "md", variable_cell=True)
    bc = BatchConstraints.build(bound, np.array([0]), 1, torch.device("cpu"), torch.ones(4), torch.as_tensor(at.get_masses()))
    assert bc.has_restraint_virial
    pos, cell = torch.as_tensor(at.positions), torch.as_tensor(at.cell.array)
    batch = SimpleNamespace(system=torch.zeros(4, dtype=torch.int64), cell=cell[None])
    w = torch.zeros(1, 3, 3)
    f, e = torch.zeros(4, 3), torch.zeros(1)
    bc.forces(batch, pos, f, e, virial=w)
    assert torch.allclose(e, bc.restraint_energy(batch, pos, cell[None]), rtol=1e-14, atol=0)

    def energy(eps):
        s = torch.eye(3) + torch.as_tensor(eps)
        return float(bc.restraint_energy(batch, pos @ s.T, (cell @ s.T)[None])[0])

    h = 1e-6
    for a in range(3):
        for b in range(3):
            d = np.zeros((3, 3))
            d[a, b] = h
            fd = (energy(d) - energy(-d)) / (2 * h)
            assert abs(fd - float(w[0, a, b])) < 1e-8, (a, b, fd, float(w[0, a, b]))
    assert torch.abs(w).max() > 1e-3
    # a spring to a point binds with a variable cell (ASE's cell filters give it no cell term) and has no virial
    bound = bind_all([[Hookean(0, [1.0, 1.0, 1.0], 1.0)]], [at], "md", variable_cell=True)
    bc = BatchConstraints.build(bound, np.array([0]), 1, torch.device("cpu"), torch.ones(4), torch.as_tensor(at.get_masses()))
    w = torch.zeros(1, 3, 3)
    e = torch.zeros(1)
    bc.forces(batch, pos, torch.zeros(4, 3), e, virial=w)
    assert float(e[0]) > 0 and torch.equal(w, torch.zeros(1, 3, 3))


@pytest.mark.parametrize("switch, cartesian", [("", False), ("0", False), ("", True)],
                         ids=["default", "TM_RELAX_RESTRAINT_VIRIAL=0", "default-with-FixCartesian"])
def test_relax_variable_cell_with_pair_restraints_is_stationary_in_the_total_enthalpy(switch, cartesian, monkeypatch):
    """With ``ExpCell`` an atom-pair Hookean spring and an ExternalForce add their virial to the cell gradient
    by default. At the converged structure the derivative of E_LJ + E_restraints along an isotropic scaling
    (computed here with ASE and by hand, independently of the virial code) vanishes; without their virial it would be
    off by their trace. With ``TM_RELAX_RESTRAINT_VIRIAL=0`` the cell force is the stress alone, as in ASE's cell
    filters: then the derivative of E_LJ alone vanishes, and the total one is off by that trace. With a FixCartesian
    atom too (the Cartesian step after the cell's, with the virial in the cell gradient) the total one vanishes: the
    isotropic scaling moves the fixed atom affinely, as the constraint allows under a changing cell."""
    monkeypatch.setenv("TM_RELAX_RESTRAINT_VIRIAL", switch)
    at = argon(seed=1)
    at.positions += np.random.default_rng(2).normal(0, 0.1, at.positions.shape)
    d = at.get_distances(0, range(1, len(at)), mic=True)
    j = 1 + int(np.argmin(d))
    k, rt, f_ext = 0.5, 3.0, 0.02
    cons = [Hookean(0, j, k=k, rt=rt), ExternalForce(2, 3, f_ext)]
    if cartesian:
        fixed = next(i for i in range(len(at)) if i not in (0, j, 2, 3))
        cons.append(FixCartesian([fixed], (False, False, True)))
    r = Relaxation(LJModel(), cell=ExpCell(), constraints=cons).run(at, fmax=1e-4, steps=4000)
    assert r.converged

    def total(eps, restraints=True):
        a = r.atoms.copy()
        a.set_cell(r.atoms.cell.array * np.exp(eps), scale_atoms=True)
        a.calc = LJCalculator()
        stretch = max(a.get_distance(0, j, mic=True) - rt, 0.0)
        # the spring's virial at this structure, trace over three: what the engine's own virial would miss
        e_r = 0.5 * k * stretch ** 2 - f_ext * a.get_distance(2, 3, mic=True)
        return a.get_potential_energy() + (e_r if restraints else 0.0)

    h = 1e-5
    dh = (total(h) - total(-h)) / (2 * h)
    d_lj = (total(h, False) - total(-h, False)) / (2 * h)
    d0 = r.atoms.get_distance(0, j, mic=True)
    missed = k * max(d0 - rt, 0.0) * d0 - f_ext * r.atoms.get_distance(2, 3, mic=True)  # trace of the restraints' virial
    assert abs(missed) > 0.05  # the restraints matter
    if switch != "0":
        assert abs(dh) < 0.02, (dh, missed)
    else:
        assert abs(d_lj) < 0.02 and abs(dh - missed) < 0.02, (d_lj, dh, missed)


def test_md_barostat_pressure_includes_the_pair_restraint_virial():
    """The logged pressure of an NPT run starts at the LJ and kinetic one less the spring's tr(W)/(3 V); a spring
    to a point is refused with a barostat."""
    at = argon(seed=2)
    d = at.get_distances(0, range(1, len(at)), mic=True)
    j = 1 + int(np.argmin(d))
    k, rt = 0.4, 2.0
    kw = dict(ensemble=NPT(Bussi(), CRescale(tau=1e6)), timestep=1.0, log_interval=1, seed=1)
    plain = MD(LJModel(), constraints=[], **kw).run(at.copy(), steps=1)
    held = MD(LJModel(), constraints=[Hookean(0, j, k=k, rt=rt)], **kw).run(at.copy(), steps=1)
    dist = at.get_distance(0, j, mic=True)
    want = -k * (dist - rt) * dist / (3 * at.get_volume()) / units.GPa  # P = (2K - tr W) / (3 V): a stretched spring pulls in
    assert want < -1e-3
    assert abs((held.log["pressure"][0] - plain.log["pressure"][0]) - want) < 1e-9 * max(1.0, abs(want))
    with pytest.raises(NotImplementedError, match="point"):
        MD(LJModel(), constraints=[Hookean(0, at.positions[1] + 0.1, k=1.0)], **kw).run(at.copy(), steps=1)


def test_relax_fix_com_and_restraints():
    rng = np.random.default_rng(3)
    at = Atoms("Ar6", positions=rng.uniform(0, 7, (6, 3)) + 5, cell=[20.0] * 3, pbc=False)
    m = at.get_masses()
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[FixCom()]).run(at, fmax=1e-5, steps=3000)
    assert r.converged
    assert np.abs((m[:, None] * (r.atoms.positions - at.positions)).sum(0)).max() < 1e-9
    # a spring between atoms 0 and 1 and a pulling force on 2-3: at the minimum every projected force vanishes
    r = Relaxation(LJModel(), cell=NoCell(), constraints=[Hookean(0, 1, k=1.0, rt=3.0), ExternalForce(2, 3, 0.002)]).run(at, fmax=1e-5, steps=3000)
    assert r.converged


# ---------------------------------------------------------------- variable cell: ASE's cell filters step for step
# ASE (3.29) UnitCellFilter / FrechetCellFilter: each step set_cell(..., scale_atoms=True), then set_positions with the
# constraints acting on the rest of the step from the scaled positions; the cell force is the stress alone.

@pytest.fixture(scope="module")
def mace():
    """A synthetic MACE model (H, C, O) on the CPU, and the TurboMACE ASE calculator on the same engine."""
    from support.helpers import make_model
    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), radial="exact")
    return tm, TurboMACECalculator(tm)


def hco_crystal():
    """16 H/C/O atoms on a rattled, sheared diamond lattice, all of mass 12: ASE weights bond and internal-coordinate
    constraints by the masses, a relaxation by ones, which agree for equal masses."""
    from support.helpers import sample_structures

    at = sample_structures()[0].copy()
    at.set_masses(np.full(len(at), 12.0))
    return at


def _chain(at, length, cut=1.7):
    """Atom indices linked by bonds shorter than ``cut`` that do not cross the cell boundary (the minimum images, so
    ASE's FixInternals without ``mic`` and ExternalForce, which take plain differences, see the same vectors)."""
    d = np.linalg.norm(at.positions[:, None] - at.positions[None], axis=-1)
    nb = [np.flatnonzero((d[i] < cut) & (d[i] > 0)) for i in range(len(at))]

    def grow(path):
        if len(path) == length:
            return path
        for j in nb[path[-1]]:
            if int(j) not in path and (p := grow(path + [int(j)])):
                return p
        return None

    return next(p for i in range(len(at)) if (p := grow([i])))


def _variable_cell_cases(at, cut=1.7, k=1.0, rt=1.0, k_point=2.0, offset=(0.3, -0.2, 0.1), f_ext=0.1):
    """Name -> (TurboMACE constraints, a function returning ASE's equivalents)."""
    from ase.constraints import ExternalForce as AseExternalForce
    from ase.constraints import FixCartesian as AseFixCartesian
    from ase.constraints import FixCom as AseFixCom
    from ase.constraints import FixedLine as AseFixedLine
    from ase.constraints import FixInternals as AseFixInternals
    from ase.constraints import Hookean as AseHookean

    a, b, c, d = _chain(at, 4, cut)
    rest = [i for i in range(len(at)) if i not in (a, b, c, d)]
    e, f = (rest[i] for i in _chain(at[rest], 2, cut))
    point = at.positions[a] + np.asarray(offset)
    return {
        "FixAtoms": ([FixAtoms([a, e])], lambda: [AseFixAtoms([a, e])]),
        "FixCom": ([FixCom()], lambda: [AseFixCom()]),
        "FixCartesian": ([FixCartesian([a, e], (True, False, True))],
                         lambda: [AseFixCartesian([a, e], (True, False, True))]),
        "FixedLine": ([FixedLine([a, e], (1, 1, 0))], lambda: [AseFixedLine([a, e], (1, 1, 0))]),
        "FixedPlane": ([FixedPlane([a, e], (0, 1, 1))], lambda: [AseFixedPlane([a, e], (0, 1, 1))]),
        "FixBondLengths": ([FixBondLengths([(a, b), (c, d)])], lambda: [AseFixBondLengths([(a, b), (c, d)])]),
        "FixInternals": ([FixInternals(bonds=[(None, (a, b))], angles_deg=[(None, (a, b, c))],
                                       dihedrals_deg=[(None, (a, b, c, d))])],
                         lambda: [AseFixInternals(bonds=[[None, [a, b]]], angles_deg=[[None, [a, b, c]]],
                                                  dihedrals_deg=[[None, [a, b, c, d]]])]),
        "Hookean-point": ([Hookean(a, point, k=k_point)], lambda: [AseHookean(a, point, k=k_point, rt=0.0)]),
        "pair-restraints": ([Hookean(a, b, k=k, rt=rt), ExternalForce(e, f, f_ext)],
                            lambda: [AseHookean(a, b, k=k, rt=rt), AseExternalForce(e, f, f_ext)]),
    }


def _ase_without_rigid_body_projection(monkeypatch):
    """ASE's FixInternals also removes the whole structure's rigid translations and rotations from the forces (its
    adjust_forces); TurboMACE's does not (they are not symmetries of a periodic structure at a given cell). This
    makes ASE's projection the plain one onto the constraints' Jacobians, to show that it is the only difference."""
    from ase.constraints import FixInternals as AseFixInternals

    def adjust_forces(self, atoms, forces):
        self.initialize(atoms)
        for c in self.constraints:
            c.setup_jacobian(atoms.positions)
        q, _ = np.linalg.qr(np.column_stack([c.jacobian.ravel() for c in self.constraints]))
        forces -= (q @ (q.T @ forces.ravel())).reshape(-1, 3)

    monkeypatch.setattr(AseFixInternals, "adjust_forces", adjust_forces)


def _ase_steepest_descent(filt, steps, lr, cell_lr, maxstep):
    """GradientDescent's update on an ASE filter: x <- x + rate f, the longest row capped at maxstep; the frames."""
    a, n = filt.atoms, len(filt.atoms)
    frames = [(a.positions.copy(), a.cell.array.copy())]
    for _ in range(steps):
        f = filt.get_forces()
        dx = np.vstack([lr * f[:n], cell_lr * f[n:]])
        dx *= min(1.0, maxstep / np.linalg.norm(dx, axis=1).max())
        filt.set_positions(filt.get_positions() + dx)
        frames.append((a.positions.copy(), a.cell.array.copy()))
    return frames


def _frames(model, at, cons, cell, opt, ks):
    """TurboMACE's geometry after ``k`` steps for every ``k`` in ``ks`` (each a fresh deterministic run)."""
    out = []
    for k in ks:
        r = Relaxation(model, optimizer=opt, cell=cell, constraints=cons).run(at.copy(), fmax=1e-12, steps=k)
        assert r.steps == k and not r.failed
        out.append((r.atoms.positions.copy(), r.atoms.cell.array.copy()))
    return out


def _check_holds(name, cons, frames):
    """What each constraint keeps from one frame to the next under ASE's rule: the step after the atoms moved with
    the new cell (``y``, the previous positions scaled by C_new C_old^-1) respects the constraint."""
    c = cons[0]
    p0, c0 = frames[0]
    for (p_old, c_old), (p, cell) in zip(frames, frames[1:]):
        y = p_old @ np.linalg.solve(c_old, cell)
        if name == "FixAtoms":
            assert np.abs(np.linalg.solve(cell.T, p[list(c.indices)].T).T
                          - np.linalg.solve(c0.T, p0[list(c.indices)].T).T).max() < 1e-12
        elif name == "FixCom":  # equal masses: the centre of the positions, in fractional coordinates
            assert np.abs(np.linalg.solve(cell.T, p.mean(0)) - np.linalg.solve(c0.T, p0.mean(0))).max() < 1e-12
        elif name == "FixCartesian":
            assert np.abs((p - y)[list(c.indices)][:, list(c.mask)]).max() < 1e-12
        elif name == "FixedLine":
            assert np.abs(np.cross(p - y, c.direction)[list(c.indices)]).max() < 1e-12
        elif name == "FixedPlane":
            assert np.abs(((p - y) @ np.asarray(c.direction))[list(c.indices)]).max() < 1e-12
        elif name == "FixBondLengths":
            for i, j in c.pairs:
                assert abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(p0[i] - p0[j])) < 1e-9
        elif name == "FixInternals":
            from turbomace.constraints import internal_coordinate

            now, start = Atoms(positions=p, cell=cell, pbc=True), Atoms(positions=p0, cell=c0, pbc=True)
            for kind, items in (("bond", c.bonds), ("angle", c.angles_deg), ("dihedral", c.dihedrals_deg)):
                for _, idx in items:
                    diff = internal_coordinate(now, kind, idx) - internal_coordinate(start, kind, idx)
                    assert abs((diff + 180) % 360 - 180) < 1e-7, (kind, idx, diff)
    assert np.abs(frames[-1][1] - c0).max() > 1e-4  # the cell moved


VC_CASES = ["FixAtoms", "FixCom", "FixCartesian", "FixedLine", "FixedPlane", "FixBondLengths", "FixInternals", "Hookean-point",
            "pair-restraints"]


@pytest.mark.parametrize("filters", [(UnitCell, "UnitCellFilter"), (FrechetCell, "FrechetCellFilter")],
                         ids=["UnitCell", "FrechetCell"])
@pytest.mark.parametrize("name", VC_CASES)
def test_variable_cell_constraints_take_ase_cell_filter_steps(name, filters, mace, monkeypatch):
    """Steepest descent (``GradientDescent``, the same update written on ASE's filter) with each constraint, a
    synthetic MACE model and its ASE calculator: every frame is ASE's to rounding (measured 2e-15 Angstrom with
    UnitCell, 5e-13 with FrechetCell, whose logm/expm round trip adds rounding), and each constraint holds at every
    step in ASE's sense. FixInternals matches once ASE's extra rigid-body projection is taken out (5e-11: the two
    iterations' tolerances); with it the first step already differs by 4e-3 Angstrom."""
    import ase.filters

    monkeypatch.setenv("TM_RELAX_RESTRAINT_VIRIAL", "0")  # ASE's cell filters leave the restraints' virial out
    tm, calc = mace
    cell_cls, ase_filter = filters
    at = hco_crystal()
    cons, ase_cons = _variable_cell_cases(at)[name]
    if name == "FixInternals":
        _ase_without_rigid_body_projection(monkeypatch)
    ref = at.copy()
    ref.set_constraint(ase_cons())
    ref.calc = calc
    lr, cell_lr, maxstep, k = 0.02, 0.1, 0.05, 5
    want = _ase_steepest_descent(getattr(ase.filters, ase_filter)(ref), k, lr, cell_lr, maxstep)
    got = [(at.positions, at.cell.array)] + _frames(tm, at, cons, cell_cls(), GradientDescent(lr, cell_lr, maxstep),
                                                    range(1, k + 1))
    tol = 1e-9 if name == "FixInternals" else 1e-11
    for (p, c), (pw, cw) in zip(got, want):
        assert np.abs(p - pw).max() < tol and np.abs(c - cw).max() < tol, (np.abs(p - pw).max(), np.abs(c - cw).max())
    _check_holds(name, cons, got)


@pytest.mark.parametrize("name", ["FixCartesian", "FixedLine", "FixBondLengths", "Hookean-point", "pair-restraints"])
def test_variable_cell_constraints_bfgs_follows_ase(name, mace, monkeypatch):
    """TurboMACE's BFGS with UnitCell and ASE's BFGS with UnitCellFilter (TurboMACE ASE calculator, same model)
    take the same steps with each constraint (measured to 2e-13 Angstrom over 20 steps)."""
    from ase.filters import UnitCellFilter
    from ase.optimize import BFGS as AseBFGS

    monkeypatch.setenv("TM_RELAX_RESTRAINT_VIRIAL", "0")  # ASE's cell filters leave the restraints' virial out
    tm, calc = mace
    at = hco_crystal()
    cons, ase_cons = _variable_cell_cases(at)[name]
    ref = at.copy()
    ref.set_constraint(ase_cons())
    ref.calc = calc
    want = []
    opt = AseBFGS(UnitCellFilter(ref), logfile=None)
    opt.attach(lambda: want.append((ref.positions.copy(), ref.cell.array.copy())))
    opt.run(fmax=1e-12, steps=10)
    for k, (p, c) in zip((3, 10), _frames(tm, at, cons, UnitCell(), BFGS(), (3, 10))):
        assert np.abs(p - want[k][0]).max() < 1e-10 and np.abs(c - want[k][1]).max() < 1e-10


@pytest.mark.parametrize("cell_cls", [UnitCell, FrechetCell])
def test_variable_cell_constrained_minima_match_ase(cell_cls, monkeypatch):
    """LJ argon (32 atoms, all of the same mass) relaxed to fmax 1e-4 with BFGS and each constraint reaches ASE's
    end point (BFGS with UnitCellFilter / FrechetCellFilter): with the same step counts 4e-11 Angstrom apart (measured;
    FrechetCell with FixedPlane ended one step earlier than ASE, within the threshold: 6e-5 Angstrom). FixInternals
    is checked alone (ASE's differs by its rigid-body projection): it converges with its coordinates held. The
    restraints with ``TM_RELAX_RESTRAINT_VIRIAL=0``, as ASE leaves their virial out of the cell force."""
    import ase.filters
    from ase.optimize import BFGS as AseBFGS

    monkeypatch.setenv("TM_RELAX_RESTRAINT_VIRIAL", "0")
    rng = np.random.default_rng(7)
    at = bulk("Ar", "fcc", a=5.3, cubic=True) * (2, 2, 2)
    at.rattle(0.08, seed=7)
    at.set_cell(at.cell @ (np.eye(3) + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
    ase_filter = getattr(ase.filters, {UnitCell: "UnitCellFilter", FrechetCell: "FrechetCellFilter"}[cell_cls])
    cases = _variable_cell_cases(at, cut=4.2, k=0.2, rt=3.0, k_point=0.5, offset=(0.4, -0.3, 0.2), f_ext=0.01)
    for name, (cons, ase_cons) in cases.items():
        if name == "FixInternals":  # TurboMACE alone: converged, the coordinates held, the cell relaxed
            from turbomace.constraints import internal_coordinate

            r = Relaxation(LJModel(), optimizer=BFGS(), cell=cell_cls(), constraints=cons).run(at.copy(), fmax=1e-4, steps=3000)
            assert r.converged, name
            c = cons[0]
            for kind, items in (("bond", c.bonds), ("angle", c.angles_deg), ("dihedral", c.dihedrals_deg)):
                for _, idx in items:
                    diff = internal_coordinate(r.atoms, kind, idx) - internal_coordinate(at, kind, idx)
                    assert abs((diff + 180) % 360 - 180) < 1e-7, (kind, idx, diff)
            assert np.abs(r.atoms.cell.array - at.cell.array).max() > 1e-3
            continue
        ref = at.copy()
        ref.set_constraint(ase_cons())
        ref.calc = LJCalculator()
        assert AseBFGS(ase_filter(ref), logfile=None).run(fmax=1e-4, steps=3000), name
        r = Relaxation(LJModel(), optimizer=BFGS(), cell=cell_cls(), constraints=cons).run(at.copy(), fmax=1e-4, steps=3000)
        assert r.converged, name
        assert abs(r.energy - ref.get_potential_energy()) / len(at) < 1e-8, name
        assert np.abs(r.atoms.positions - ref.positions).max() < 5e-4, name
        assert np.abs(r.atoms.cell.array - ref.cell.array).max() < 5e-4, name


def test_variable_cell_cartesian_step_only_where_needed():
    """Fixed atoms, the centre of mass, the symmetrised step and the restraints keep the reference-frame step of
    a variable cell (bit for bit); the other constraints take the Cartesian one."""
    at = simple_cubic()
    for cons, cartesian in (([FixAtoms([0]), FixCom(), FixSymmetry()], False), ([Hookean(0, 1, 1.0), ExternalForce(0, 1, 0.1)], False),
                            ([FixAtoms([0]), FixedLine([1], (1, 0, 0))], True), ([FixCartesian([1])], True),
                            ([FixedPlane([1], (0, 0, 1))], True), ([FixBondLengths([(0, 1)])], True),
                            ([FixInternals(bonds=[(None, (0, 1))])], True)):
        bound = [[(c, c.bind(at)) for c in cons]]
        bc = BatchConstraints.build(bound, np.array([0]), 1, torch.device("cpu"), torch.ones(len(at)),
                                    torch.as_tensor(at.get_masses()))
        assert bc.cartesian_steps is cartesian, cons


def test_variable_cell_constraints_batch_like_single_runs():
    """Structures of different sizes with different constraints (Cartesian-step ones, fixed atoms only, none)
    relaxed together with UnitCell and refills give their single runs: each system's step uses its own deformation
    gradient and cell. Not bit for bit: the Cartesian step is taken for the whole batch once one structure needs it, so
    a FixAtoms-only structure goes through the change of frame there."""
    rng = np.random.default_rng(3)
    structures, cons = [], []
    for i, (reps, c) in enumerate([((1, 1, 1), [FixedLine([0], (1, 1, 0))]), ((2, 1, 1), [FixBondLengths([(0, 1)])]),
                                   ((1, 1, 2), [FixAtoms([0])]), ((2, 2, 1), [FixCartesian([1], (True, False, False))]),
                                   ((1, 2, 1), None)]):
        at = bulk("Ar", "fcc", a=5.3, cubic=True) * reps
        at.rattle(0.08, seed=i)
        at.set_cell(at.cell @ (np.eye(3) + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
        structures.append(at)
        cons.append(c)
    alone = [Relaxation(LJModel(), optimizer=LBFGS(), cell=UnitCell(), constraints=c or []).run(a.copy(), fmax=1e-4)
             for a, c in zip(structures, cons)]
    res, st = Relaxation(LJModel(), optimizer=LBFGS(), cell=UnitCell(), constraints=cons, max_atoms=24,
                         refill="eager").run([a.copy() for a in structures], fmax=1e-4, return_stats=True)
    assert st.refills >= 1
    for a, b in zip(alone, res):
        assert a.converged and b.converged and a.steps == b.steps
        assert np.abs(a.atoms.positions - b.atoms.positions).max() < 1e-9
        assert np.abs(a.atoms.cell.array - b.atoms.cell.array).max() < 1e-9


# ---------------------------------------------------------------- FixSymmetry

@pytest.mark.parametrize("atoms, n_ops", [
    (bulk("Ar", "fcc", a=5.26, cubic=True), 192), (bulk("NaCl", "rocksalt", a=5.6, cubic=True), 192),
    (bulk("Mg", "hcp", a=3.2, c=5.2), 24), (bulk("Si", "diamond", a=5.43), 48),
    (bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 1, 1), 64)],
    ids=["fcc-cubic", "rocksalt", "hcp", "diamond", "bcc-tetragonal-supercell"])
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
    sym = Relaxation(LJModel(), cell=ExpCell(), constraints=[FixSymmetry(symprec=1e-3)]).run(at, fmax=1e-5, steps=2000)
    assert sym.converged
    a = sym.atoms
    assert len(find_symmetry(a.cell.array, a.positions, a.numbers, 1e-3)[0]) == n_ops
    hydro = Relaxation(LJModel(), cell=ExpCell(hydrostatic_strain=True), constraints=[]).run(ideal, fmax=1e-6)
    assert abs(sym.energy - hydro.energy) / len(at) < 1e-8
    assert np.allclose(sym.atoms.cell.lengths(), hydro.atoms.cell.lengths(), atol=1e-3)


def test_md_bonds_with_fixed_atoms_and_planes_on_shared_atoms():
    """Constraint classes acting on the same atoms (a bond with one end fixed, another with one end in a plane): the
    projections alternate until all hold together."""
    at, pairs = molecules("dimer", n_side=2, seed=6)
    MaxwellBoltzmannDistribution(at, temperature_K=100, rng=np.random.default_rng(3))
    i0, j0 = pairs[0]
    i1, _ = pairs[1]
    n = np.array([0.0, 0.0, 1.0])
    r = MD(LJModel(), ensemble=NVT(Langevin(friction=0.05)), timestep=4.0, constraints=[FixBondLengths(pairs), FixAtoms([i0]), FixedPlane([i1], n)], trajectory_interval=1).run(at, temperature=100, steps=150)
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


def test_constraints_on_different_atoms_take_one_pass(monkeypatch):
    """Projections alternate only where an atom has constraints of two classes, not for a fixed slab with an adsorbate
    on a line, or for structures of unlike constraints in one batch. One pass gives the same steps."""
    from turbomace.constraints import batch as cb

    def one_pass(*per_structure):
        bound = [[(c, c.bind(at)) for c in cons] for cons in per_structure]
        w = torch.ones(len(at) * len(bound), dtype=torch.float64)
        offsets = np.arange(len(bound)) * len(at)
        return cb.BatchConstraints(bound, offsets, len(bound), torch.device("cpu"), w, w).one_pass

    at = simple_cubic()
    at.positions += np.random.default_rng(5).normal(0, 0.05, at.positions.shape)
    line, plane = FixedLine([1], (1, 1, 1)), FixedPlane([2, 4], (0, 0, 1))
    assert one_pass([FixAtoms([0, 3]), line, plane, FixBondLengths([(5, 6)])])
    assert one_pass([FixAtoms([0])], [FixCom()], [FixSymmetry()], [line], [])
    assert one_pass([FixAtoms([1]), FixAtoms([1, 2])], [Hookean(1, 2, 1.0, 1.0), line])
    assert not one_pass([FixAtoms([0, 1]), line])
    assert not one_pass([line], [FixBondLengths([(2, 3)]), plane])
    assert not one_pass([FixCom(), line])
    runs = []
    for apart in (cb._apart, lambda *a: False):
        monkeypatch.setattr(cb, "_apart", apart)
        relax = Relaxation(LJModel(), constraints=[FixAtoms([0, 3]), line, plane]).run(at, fmax=1e-3, steps=20)
        md = MD(LJModel(), ensemble=NVT(Langevin(friction=0.05)), timestep=4.0, seed=3,
                constraints=[FixAtoms([0, 3]), line, plane]).run(at, temperature=100, steps=20)
        runs.append((relax.atoms.positions, md.atoms.positions, md.atoms.get_momenta()))
    for one, many in zip(*runs):
        assert np.allclose(one, many, rtol=0, atol=1e-10)


def test_only_fixed_names_the_atoms_of_a_batch_with_nothing_else():
    from turbomace.constraints.batch import BatchConstraints

    def only_fixed(*per_structure):
        at = simple_cubic()
        w = torch.ones(len(at) * len(per_structure), dtype=torch.float64)
        bound = [[(c, c.bind(at)) for c in cons] for cons in per_structure]
        return BatchConstraints(bound, np.arange(len(bound)) * len(at), len(bound), w.device, w, w).only_fixed()

    n = len(simple_cubic())
    assert sorted(only_fixed([FixAtoms([0, 3])], [], [FixAtoms([1])]).tolist()) == [0, 3, 2 * n + 1]
    assert only_fixed([FixAtoms([0])], [FixedPlane([1], (0, 0, 1))]) is None


def test_relaxation_kernels_take_constraints_that_act_on_the_forces_alone():
    """The CUDA relaxation kernels take linear projections that do not disturb each other; with a variable cell also
    only those whose steps are in the frame of the cell, and no mask over a symmetrised cell gradient."""
    from types import SimpleNamespace

    from turbomace.relax._fused import _forces_suffice

    at = simple_cubic()
    w = torch.ones(len(at), dtype=torch.float64)

    def suffice(*cons, relax_cell=False, mask=None):
        bc = BatchConstraints.build([[(c, c.bind(at)) for c in cons]], [0], 1, torch.device("cpu"), w, w)
        return _forces_suffice(SimpleNamespace(cons=bc, relax_cell=relax_cell, cellf=SimpleNamespace(mask=mask)))

    line = FixedLine([1], (1, 1, 1))
    assert suffice(FixAtoms([0, 3]), line, FixedPlane([2, 4], (0, 0, 1)), Hookean(1, 2, 1.0, 1.0))
    assert not suffice(FixAtoms([0, 1]), line)
    assert not suffice(FixBondLengths([(5, 6)]))
    assert suffice(FixSymmetry(), relax_cell=True)
    assert suffice(FixSymmetry(), mask=torch.ones(6))
    assert not suffice(FixSymmetry(), relax_cell=True, mask=torch.ones(6))
    assert not suffice(FixSymmetry(adjust_cell=False), relax_cell=True)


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

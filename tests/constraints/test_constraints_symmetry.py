"""FixSymmetry in MD and with a barostat, constraints with a barostat, the symmetry tools (supplied operations,
``angle_tolerance``, ``symmetrize``, ``space_group``, ``symmetry_kept``) and ``md(..., log_stress=True)``.

All on the CPU with the Lennard-Jones stand-in model (``support.relax_helpers.LJModel``); the domains versions are in
``tests/domain_decomposition/test_constraints_domains.py`` (CUDA).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from support.constraint_helpers import bond_errors
from support.relax_helpers import LJModel
from support.devices import requires_cuda, skip_unless_cuda
from turbomace.constraints import (
    BatchConstraints,
    Constraint,
    FixAtoms,
    FixBondLengths,
    FixInternals,
    FixSymmetry,
    bind_all,
    find_symmetry,
    space_group,
    symmetrize,
)
from turbomace.constraints.symmetry import _atom_maps, _frac_ops
from turbomace.md import NPT, NVT, BerendsenBarostat, Bussi, CRescale, Langevin, MaskedMTK, MD
from turbomace.relax import LBFGS, ExpCell, Relaxation

torch.set_default_dtype(torch.float64)


def orthorhombic(seed=0, temperature=40.0):
    """8 Ar atoms in a centred orthorhombic cell (inversion included) with two free z parameters: (0,0,+-z1) and
    (0,1/2,+-z2) with their centring images, every pair at least 3.6 A apart. Velocities drawn at ``temperature``
    (not symmetric: the run projects them)."""
    a, b, c = 5.6, 6.0, 15.0
    z1, z2 = 0.13, 0.38  # not 1/2 - z1, which would merge the two orbits
    frac = [
        (0, 0, z1),
        (0, 0, -z1),
        (0.5, 0.5, z1),
        (0.5, 0.5, -z1),
        (0, 0.5, z2),
        (0, 0.5, -z2),
        (0.5, 0, z2),
        (0.5, 0, -z2),
    ]
    at = Atoms("Ar8", scaled_positions=np.array(frac) % 1.0, cell=[a, b, c], pbc=True)
    assert at.get_all_distances(mic=True)[np.triu_indices(8, 1)].min() > 3.5
    if temperature:
        MaxwellBoltzmannDistribution(
            at, temperature_K=temperature, rng=np.random.default_rng(seed)
        )
    return at


def tetragonal_argon(cells=(2, 2, 2), strain=1.04, temperature=40.0, seed=0):
    at = bulk("Ar", "fcc", a=5.3, cubic=True) * cells
    at.set_cell(at.cell.array @ np.diag([1.0, 1.0, strain]), scale_atoms=True)
    if temperature:
        MaxwellBoltzmannDistribution(
            at, temperature_K=temperature, rng=np.random.default_rng(seed)
        )
    return at


def tetragonal_two_atoms(temperature=40.0, seed=0):
    """Two Ar atoms on the 4-fold axes of a tetragonal cell (P4mm): only their z coordinates are free, so the symmetric
    subspace has degrees of freedom (the fcc argon above has none: every atom sits on a special position)."""
    at = Atoms("Ar2", scaled_positions=[(0, 0, 0.1), (0.5, 0.5, 0.4)], cell=[5.6, 5.6, 9.0], pbc=True)
    if temperature:
        MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    return at


def projector_rank(at, c=FixSymmetry()):
    """Trace of the group-average projector, built column by column through the packed constraint."""
    data = c.bind(at)
    n = len(at)
    packed = FixSymmetry.pack([(c, data, 0, 0)], _ctx(n))
    eye = torch.eye(3 * n).reshape(3 * n, n, 3)
    tr = 0.0
    for k in range(3 * n):
        u = eye[k].clone()
        packed.project(None, u, None)
        tr += float(u.reshape(-1)[k])
    return tr


def _ctx(n):
    from types import SimpleNamespace

    return SimpleNamespace(device=torch.device("cpu"), S=1)


# ---------------------------------------------------------------- the averages

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
def test_native_averages_match_the_tensor_operations(device):
    """The loop on the CPU and the kernel on CUDA give the averages of the PyTorch operations to rounding, leave other
    structures and refused parts alone, and do not depend on the batch."""
    from types import SimpleNamespace

    rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136, cellpar=[4.6, 4.6, 3.0, 90, 90, 90])
    parts = [(FixSymmetry(), rutile * (2, 2, 2)), (None, bulk("Ar", cubic=True)), (FixSymmetry(adjust_cell=False), rutile),
             (FixSymmetry(adjust_positions=False), tetragonal_two_atoms(0)), (FixSymmetry(), tetragonal_argon(temperature=0))]
    offsets = np.concatenate([[0], np.cumsum([len(at) for _, at in parts])])
    rng = np.random.default_rng(0)
    f64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)  # noqa: E731
    x, u, g = (f64(rng.normal(size=s)) for s in ((offsets[-1], 3), (offsets[-1], 3), (len(parts), 3, 3)))
    w = f64(np.concatenate([1.0 / at.get_masses() for _, at in parts]))

    def averages(native, only=slice(None)):
        ks = range(len(parts))[only]
        rows = torch.cat([torch.arange(offsets[k], offsets[k + 1]) for k in ks]).to(device)
        starts = np.cumsum([0] + [len(parts[k][1]) for k in ks])
        entries = [(c, c.bind(at), int(starts[j]), j) for j, (c, at) in enumerate(parts[k] for k in ks) if c]
        packed = FixSymmetry.pack(entries, SimpleNamespace(device=torch.device(device), S=len(ks)))
        if not native:
            packed = packed.without_native()
        ctx, old = SimpleNamespace(w=w[rows]), x[rows]
        displaced, forces, moved = u[rows], u[rows], u[rows]
        packed.project(ctx, displaced, old)
        packed.project_forces(ctx, forces, old)
        packed.adjust_positions(ctx, old, moved)
        return displaced, forces, moved, packed.cell(ctx, g[only])

    native, tensor = averages(True), averages(False)
    for a, b in zip(native, tensor):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)
    other = slice(offsets[1], offsets[2])
    assert all(torch.equal(a[other], u[other]) for a in native[:3])
    assert torch.equal(native[2][offsets[3]:offsets[4]], u[offsets[3]:offsets[4]])
    assert torch.equal(native[3][[1, 2]], g[[1, 2]]) and not torch.equal(native[3][0], g[0])
    alone = averages(True, slice(0, 1))
    assert all(torch.equal(a[:offsets[1]], b) for a, b in zip(native[:3], alone)) and torch.equal(native[3][:1], alone[3])


def test_sums_over_atoms_keep_their_plan():
    """On CUDA the plan of a sum costs a sort: one per index, not one per step."""
    from turbomace.constraints.base import _Packed

    packed, index = _Packed(), torch.tensor([2, 0, 2])
    out = packed._add("rows", torch.zeros(3), index, torch.tensor([1.0, 2.0, 3.0]))
    assert out.tolist() == [2.0, 0.0, 4.0]
    plan = packed._plans["rows"]
    packed._add("rows", out, index, torch.ones(3))
    assert out.tolist() == [3.0, 0.0, 6.0] and packed._plans["rows"] is plan
    packed._add("rows", torch.zeros(4), index.clone(), torch.ones(3))
    assert packed._plans["rows"] is not plan and len(packed._plans) == 1


# ---------------------------------------------------------------- degrees of freedom


def test_removed_dof_is_three_n_less_the_projector_rank():
    at = tetragonal_argon(temperature=0)
    c = FixSymmetry()
    data = c.bind(at)
    rank = projector_rank(at, c)
    assert abs(rank - round(rank)) < 1e-9
    assert c.removed_dof(data) == 3 * len(at) - round(rank)
    # uniform translations kept by every rotation: the dimension of the common fixed space of the Q_g
    q = data["rot"]
    fixed = np.linalg.matrix_rank(np.concatenate([qq - np.eye(3) for qq in q]))
    assert c.free_translations(data) == 3 - fixed


def test_md_rejects_unequal_masses_in_an_orbit_but_relax_runs():
    at = orthorhombic(temperature=0)
    m = at.get_masses()
    m[0] *= 2
    at.set_masses(m)
    with pytest.raises(ValueError, match="equal masses"):
        MD(LJModel(), constraints=[FixSymmetry()]).run(at, steps=1)
    r = Relaxation(LJModel(), cell=ExpCell(), constraints=[FixSymmetry()]).run(
        at, steps=5
    )
    assert not r.failed


# ---------------------------------------------------------------- symmetric MD


def test_md_keeps_the_space_group():
    ensemble = NVT(Langevin(friction=0.02))
    at = tetragonal_argon()
    order = len(find_symmetry(at.cell.array, at.positions, at.numbers, 1e-8)[0])
    r = MD(LJModel(), ensemble=ensemble, constraints=[FixSymmetry()], seed=1).run(
        at, temperature=60.0, steps=60
    )
    assert not r.failed and r.symmetry_kept is True
    end = r.atoms
    assert (
        len(find_symmetry(end.cell.array, end.positions, end.numbers, 1e-8)[0]) == order
    )
    free = MD(LJModel(), ensemble=ensemble, constraints=[], seed=1).run(
        at, temperature=60.0, steps=60
    )
    assert free.symmetry_kept is None and free.space_group_start is None


def test_md_symmetric_temperature_uses_the_free_degrees_of_freedom():
    at = orthorhombic(temperature=80.0)
    c = FixSymmetry()
    dof = 3 * len(at) - c.removed_dof(c.bind(at)) - c.free_translations(c.bind(at))
    assert 0 < dof < 3 * len(at) - 3
    r = MD(
        LJModel(),
        ensemble=NVT(Langevin(friction=0.05)),
        timestep=4.0,
        constraints=[c],
        log_interval=4,
        seed=3,
    ).run(at, temperature=80.0, steps=4000)
    assert not r.failed and r.symmetry_kept
    # 2K / (dof kB): with the right count the mean is the target (few degrees of freedom: a loose bound)
    t = r.log["temperature"][len(r.log) // 4 :]
    assert abs(t.mean() / 80.0 - 1) < 0.2, t.mean()


@pytest.mark.parametrize("name,count", [("rocksalt", 192 * 8), ("skewed", 192 * 8), ("hcp", 24 * 24), ("vacancy", 48),
                                        ("P1", 1)])
def test_search_finds_every_operation_of_a_supercell(name, count):
    """The number of operations is known, each maps every atom onto one of its species, and the maps found again from
    the operations are the same."""
    salt = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    at = {"rocksalt": salt, "skewed": salt.copy(), "hcp": bulk("Mg") * (2, 2, 6),
          "vacancy": salt[1:], "P1": salt.copy()}[name]
    if name == "skewed":  # another basis of the same lattice, atoms outside the cell
        at.set_cell(np.array([[1, 0, 0], [1, 1, 0], [0, -1, 1]]) @ salt.cell.array)
        at.positions += [30.0, -7.0, 0.1]
    if name == "P1":
        at.rattle(0.2, seed=1)
    rots, trans, perm = find_symmetry(at.cell.array, at.positions, at.numbers)
    assert perm.shape == (count, len(at))
    assert (np.sort(perm, axis=1) == np.arange(len(at))).all() and (at.numbers[perm] == at.numbers).all()
    d = np.einsum("gij,nj->gni", rots, at.positions) + trans[:, None] - at.positions[perm]
    f = d @ np.linalg.inv(at.cell.array)
    assert np.abs((f - np.round(f)) @ at.cell.array).max() < 1e-9
    w_rot, w_trans = _frac_ops(at.cell.array, rots, trans)
    maps, far = _atom_maps(at.cell.array, at.positions, at.numbers, w_rot, w_trans, 0.01)
    assert far is None and np.array_equal(maps, perm)
    moved = at.positions.copy()
    moved[0, 0] += 0.3
    maps, far = _atom_maps(at.cell.array, moved, at.numbers, w_rot, w_trans, 0.01)
    assert (maps is None and 0.01 < far <= 0.61) if count > 1 else far is None


def test_supplied_operations_match_found_ones_and_round_trip():
    at = tetragonal_argon(temperature=0)
    rot, trans, perm = find_symmetry(at.cell.array, at.positions, at.numbers, 0.01)
    w_rot, w_trans = _frac_ops(at.cell.array, rot, trans)
    c = FixSymmetry(rotations=w_rot, translations=w_trans)
    d = c.bind(at)
    assert np.array_equal(d["perm"], perm) and np.abs(d["rot"] - rot).max() < 1e-12
    assert eval(repr(c), {"FixSymmetry": FixSymmetry}) == c
    assert Constraint.from_dict(c.to_dict()) == c
    assert (
        "rotations" not in FixSymmetry().to_dict()
        and repr(FixSymmetry())
        == "FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True)"
    )  # unchanged when not set
    bad = at.copy()
    bad.positions[0] += 0.2
    with pytest.raises(ValueError, match="do not map"):
        FixSymmetry(rotations=w_rot, translations=w_trans).bind(bad)
    with pytest.raises(ValueError, match="together"):
        FixSymmetry(rotations=w_rot)


def _quartz():
    return crystal(["Si", "O"], basis=[(0.4697, 0, 0), (0.4133, 0.2672, 0.1188)],
                   spacegroup=152, cellpar=[4.914, 4.914, 5.405, 90, 90, 120])


@pytest.mark.parametrize("seed", [4, 10])
def test_noisy_quartz_projects_onto_a_closed_group(seed):
    at = _quartz()
    at.rattle(0.002, seed=seed)
    c = FixSymmetry()
    data = c.bind(at)
    if seed == 4:  # the single-anchor search found three of six operations, leaving twelve free coordinates
        assert len(data["rot"]) == 6
        assert 3 * len(at) - c.removed_dof(data) == 6
    else:  # a marginal match must be dropped to close the group
        assert 1 < len(data["rot"]) < 6
    assert c.kept(at, data)
    assert projector_rank(at) == pytest.approx(3 * len(at) - c.removed_dof(data), abs=1e-12)
    packed = c.pack([(c, data, 0, 0)], _ctx(len(at)))
    v = torch.tensor(np.random.default_rng(seed).normal(size=(len(at), 3)))
    packed.project(None, v, None)
    once = v.clone()
    packed.project(None, v, None)
    torch.testing.assert_close(v, once, atol=1e-12, rtol=0)


def test_strained_quartz_maps_unwrapped_atoms_and_rotations_compose():
    at = _quartz()
    rng = np.random.default_rng(2)
    at.set_cell(at.cell.array + rng.normal(0, 1e-3, (3, 3)), scale_atoms=True)
    c = FixSymmetry()
    wrapped = c.bind(at)
    at.positions += rng.integers(-30, 31, size=(len(at), 3)) @ at.cell.array
    d = c.bind(at)
    assert len(d["rot"]) == 6
    assert np.array_equal(d["perm"], wrapped["perm"])
    for q, p in zip(d["rot"], d["perm"]):
        for r, s in zip(d["rot"], d["perm"]):
            matches = np.flatnonzero((d["perm"] == p[s]).all(axis=1))
            assert len(matches) == 1
            np.testing.assert_allclose(d["rot"][matches[0]], q @ r, atol=1e-12, rtol=0)


def test_given_operations_must_form_a_group_modulo_lattice_translations():
    at = Atoms("Ar", positions=[[0, 0, 0]], cell=[4, 4, 5], pbc=True)
    unit = np.eye(3, dtype=int)
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    zero = np.zeros(3)
    for rotations, translations in (
        ([unit, quarter], [zero, zero]),  # missing products
        ([unit, unit], [zero, [1, 0, 0]]),  # duplicate
        ([unit, -unit], [[0, 0, 0.001], zero]),  # perturbed identity still passes the atom tolerance
        ([unit, np.diag([1, 1, 0])], [zero, zero]),  # singular
    ):
        with pytest.raises(ValueError, match="form a group"):
            FixSymmetry(rotations=rotations, translations=translations).bind(at)
        with pytest.raises(ValueError, match="form a group"):
            symmetrize(at, rotations=rotations, translations=translations)
    assert len(FixSymmetry(rotations=[unit, -unit], translations=[[1, 0, 0], zero]).bind(at)["rot"]) == 2


def test_symmetrize_is_exact_and_idempotent():
    at = tetragonal_argon(temperature=0)
    order = len(find_symmetry(at.cell.array, at.positions, at.numbers, 1e-8)[0])
    noisy = at.copy()
    noisy.rattle(2e-3, seed=4)
    noisy.set_cell(
        noisy.cell.array + np.random.default_rng(5).normal(0, 1e-3, (3, 3)),
        scale_atoms=True,
    )
    assert (
        len(find_symmetry(noisy.cell.array, noisy.positions, noisy.numbers, 1e-8)[0])
        < order
    )
    s = symmetrize(noisy, symprec=0.02)
    assert len(find_symmetry(s.cell.array, s.positions, s.numbers, 1e-8)[0]) == order
    again = symmetrize(s, symprec=0.02)
    assert np.abs(again.positions - s.positions).max() < 1e-10
    assert np.abs(again.cell.array - s.cell.array).max() < 1e-10
    assert (
        np.abs(noisy.positions - s.positions).max() < 0.02
    )  # a small move, orientation kept
    rough = at.copy()
    rough.rattle(0.02, seed=6)
    s = symmetrize(
        rough, symprec=0.1
    )  # noisy translations: refined until the structure is exact
    assert len(find_symmetry(s.cell.array, s.positions, s.numbers, 1e-8)[0]) == order


def test_angle_tolerance_accepts_a_slightly_sheared_square_cell():
    # a = b with gamma 90.3 degrees: the four-fold rotation maps a onto b (equal lengths) but the angle is off by
    # 0.6 degrees, beyond symprec on the dot products and within a 1 degree angle tolerance
    a, c, gamma = 4.0, 6.5, np.radians(90.3)
    cell = [[a, 0, 0], [a * np.cos(gamma), a * np.sin(gamma), 0], [0, 0, c]]
    pos, num = np.zeros((1, 3)), np.array([18])
    strict = len(find_symmetry(cell, pos, num, 1e-3)[0])
    loose = len(find_symmetry(cell, pos, num, 1e-3, angle_tolerance=1.0)[0])
    assert strict < 16 and loose == 16, (strict, loose)  # 4/mmm
    assert FixSymmetry(angle_tolerance=0.5).to_dict()["angle_tolerance"] == 0.5


def test_symmetry_search_refuses_a_huge_lattice_box_before_allocating():
    """The lattice-rotation search lists every lattice point within the longest cell vector. A needle cell
    (1000 A along c, 0.1 A across) spans 20003 x 20003 x 5 = 2.0e9 points (about 200 GB at the search's peak): refused
    with a clear error before anything is allocated. A 1000 A slab
    of a 3 A surface cell (669 x 669 x 5) is searched as before."""
    pos, num = np.zeros((1, 3)), np.array([18])
    with pytest.raises(ValueError, match=r"symmetry search: the cell's longest vector spans 2e\+09 lattice points "
                                         r"\(20003 x 20003 x 5\), more than 67108864; the cell is too thin"):
        find_symmetry(np.diag([0.1, 0.1, 1000.0]), pos, num, 0.01)
    assert len(find_symmetry(np.diag([3.0, 3.0, 1000.0]), pos, num, 0.01)[0]) > 0


def test_space_group_needs_moyopy():
    at = bulk("Ar", "fcc", a=5.3)
    try:
        import moyopy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="moyopy"):
            space_group(at)
        return
    assert space_group(at)[0] == 225
    r = Relaxation(
        LJModel(), cell=ExpCell(), constraints=[FixSymmetry()], optimizer=LBFGS()
    ).run(tetragonal_argon(temperature=0), steps=20)
    assert (
        r.symmetry_kept is True
        and r.space_group_start == r.space_group_end
        and r.space_group_start[0] == 139
    )


def test_relax_reports_symmetry_kept_only_with_fixsymmetry():
    at = tetragonal_argon(temperature=0)
    at.rattle(0.02, seed=1)
    s = symmetrize(at, symprec=0.1)
    r = Relaxation(
        LJModel(), cell=ExpCell(), constraints=[FixSymmetry(symprec=0.01)]
    ).run(s, steps=30)
    assert r.symmetry_kept is True
    assert Relaxation(LJModel(), constraints=[]).run(s, steps=5).symmetry_kept is None


# ---------------------------------------------------------------- constraints with a barostat


@pytest.mark.parametrize(
    "barostat",
    [
        CRescale(pressure=0.5, compressibility=0.05, tau=100.0, anisotropic=True),
        BerendsenBarostat(
            pressure=0.5, compressibility=0.05, tau=100.0, mode="anisotropic"
        ),
    ],
    ids=["crescale_aniso", "berendsen_aniso"],
)
def test_npt_keeps_the_space_group_and_the_cell_shape(barostat):
    at = tetragonal_argon()
    order = len(find_symmetry(at.cell.array, at.positions, at.numbers, 1e-8)[0])
    r = MD(
        LJModel(),
        ensemble=NPT(Bussi(tau=50.0), barostat),
        constraints=[FixSymmetry()],
        seed=2,
        noise="hash",
    ).run(at, temperature=60.0, steps=80)
    assert not r.failed and r.symmetry_kept is True
    assert abs(r.log["volume"][-1] / r.log["volume"][0] - 1) > 1e-4  # the cell moved
    cell = r.atoms.cell
    a, b, c, al, be, ga = cell.cellpar()
    assert abs(a - b) < 1e-9 and max(abs(al - 90), abs(be - 90), abs(ga - 90)) < 1e-7
    assert (
        np.abs(cell.array - np.diag(np.diag(cell.array))).max() < 1e-7
    )  # orientation kept (q ~ I)
    end = r.atoms
    assert (
        len(find_symmetry(end.cell.array, end.positions, end.numbers, 1e-7)[0]) == order
    )


@pytest.mark.parametrize("mask", [(False, False, True), (True, True, False)], ids=["z", "xy"])
def test_masked_mtk_with_fixsymmetry_keeps_the_group_and_only_the_masked_axes_move(mask):
    """A mask the group leaves invariant: ``z`` alone, or the ``x`` and ``y`` axes the 4-fold axis exchanges.
    The cell moves only along the masked axes, stays tetragonal and the atoms keep the symmetry."""
    at = tetragonal_two_atoms()
    order = len(find_symmetry(at.cell.array, at.positions, at.numbers, 1e-8)[0])
    cell0 = at.cell.array.copy()
    r = MD(
        LJModel(),
        ensemble=NPT(Bussi(tau=50.0), MaskedMTK(mask=mask, pressure=0.5, tau=200.0)),
        constraints=[FixSymmetry()],
        seed=2,
        noise="hash",
    ).run(at, temperature=60.0, steps=80)
    assert not r.failed and r.symmetry_kept is True
    cell = r.atoms.cell.array
    lengths0, lengths = np.linalg.norm(cell0, axis=1), np.linalg.norm(cell, axis=1)
    moved = np.abs(lengths / lengths0 - 1) > 1e-6
    assert moved.tolist() == list(mask)
    assert abs(lengths[0] - lengths[1]) < 1e-9
    assert np.abs(cell - np.diag(np.diag(cell))).max() < 1e-9
    end = r.atoms
    assert len(find_symmetry(end.cell.array, end.positions, end.numbers, 1e-7)[0]) == order


def test_npt_keeps_fixed_atoms_in_the_frame_of_the_cell():
    at = tetragonal_argon()
    fixed = [0, 5]
    r = MD(
        LJModel(),
        ensemble=NPT(
            Bussi(tau=50.0),
            CRescale(pressure=1.0, compressibility=0.05, tau=100.0, anisotropic=True),
        ),
        constraints=[FixAtoms(fixed)],
        seed=2,
    ).run(at, temperature=60.0, steps=60)
    assert not r.failed
    assert abs(r.log["volume"][-1] / r.log["volume"][0] - 1) > 1e-4
    s0 = at.positions[fixed] @ np.linalg.inv(at.cell.array)
    s1 = r.atoms.positions[fixed] @ np.linalg.inv(r.atoms.cell.array)
    assert np.abs(s1 - s0).max() < 1e-9
    assert np.abs(r.atoms.get_velocities()[fixed]).max() == 0.0


def dimers(n_side=3, spacing=7.0, bond=3.3, seed=0):
    """Ar dimers on a grid, randomly oriented, wrapped into the box (some straddle the boundary)."""
    rng = np.random.default_rng(seed)
    pos, pairs = [], []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                d = rng.standard_normal(3)
                d *= bond / 2 / np.linalg.norm(d)
                c = np.array([ix, iy, iz]) * spacing + 2.0
                pairs.append((len(pos), len(pos) + 1))
                pos += [c - d, c + d]
    at = Atoms(f"Ar{len(pos)}", positions=pos, cell=[spacing * n_side] * 3, pbc=True)
    at.wrap()
    return at, pairs


def test_npt_with_rigid_dimers_keeps_the_bonds():
    at, pairs = dimers(n_side=3)
    MaxwellBoltzmannDistribution(at, temperature_K=60.0, rng=np.random.default_rng(1))
    r = MD(
        LJModel(),
        ensemble=NPT(
            # 0.5 GPa: the volume falls by a third in 80 steps; at 50 GPa the gas blew up (1e14 K)
            Bussi(tau=50.0), CRescale(pressure=0.5, compressibility=0.5, tau=100.0)
        ),
        timestep=2.0,
        constraints=[FixBondLengths(pairs)],
        seed=1,
        log_stress=True,
    ).run(at, temperature=60.0, steps=80)
    assert not r.failed
    assert abs(r.log["volume"][-1] / r.log["volume"][0] - 1) > 1e-4
    assert bond_errors(r.atoms.positions, pairs, r.atoms.cell.array, 3.3).max() < 1e-8


def test_bond_virial_is_the_constraint_forces_virial():
    """The virial a barostat sees with bonds is -sum x f_c over the molecules made whole (minimum image)."""
    at, pairs = dimers(n_side=2)
    from turbomace.constraints import bind_all
    from turbomace.md.integrators import system_sum

    bound = bind_all([[FixBondLengths(pairs)]], [at], "md")
    n = len(at)
    mass = torch.as_tensor(at.get_masses())
    bc = BatchConstraints.build(bound, [0], 1, torch.device("cpu"), 1.0 / mass, mass)
    assert bc.has_bonds
    from types import SimpleNamespace

    cell = torch.as_tensor(at.cell.array)[None]
    batch = SimpleNamespace(
        system=torch.zeros(n, dtype=torch.int64),
        cell=cell,
        sum=lambda v: system_sum(v, torch.zeros(n, dtype=torch.int64), 1),
    )
    pos = torch.as_tensor(at.positions)
    f = torch.as_tensor(np.random.default_rng(0).normal(size=(n, 3)))
    f0 = f.clone()
    virial = torch.zeros((1, 3, 3))
    bc.forces(batch, pos, f, torch.zeros(1), virial=virial)
    fc = (f - f0).numpy()
    p = np.asarray(pairs)
    # pairwise: the constraint force on i is +g r_ij, on j -g r_ij, so -sum x f = -sum r_ij f_c,i over pairs
    r = at.positions[p[:, 0]] - at.positions[p[:, 1]]
    fr = r @ np.linalg.inv(at.cell.array)
    r = (fr - np.round(fr)) @ at.cell.array
    want = -np.einsum("pi,pj->ij", r, fc[p[:, 0]])
    assert np.abs(virial[0].numpy() - want).max() < 1e-10


def water_constraints(kind):
    """Three rigid water molecules (O, H, H), one across the cell boundary, held by ``kind``; ``values(x, cell)``
    gives the constrained quantities as ``(9,)``."""
    o = np.array([[1.0, 1.2, 0.9], [4.1, 3.0, 2.2], [6.9, 5.1, 4.8]])
    h = 0.9572 * np.array([[np.cos(a), np.sin(a), 0.0] for a in (0.3, 0.3 + np.radians(104.52))])
    turn = [np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3)))[0] for k in range(3)]
    at = Atoms("OH2" * 3, positions=np.concatenate([np.vstack([c, c + h @ q]) for c, q in zip(o, turn)]),
               cell=[7.0, 7.3, 7.1], pbc=True)
    at.wrap()
    i = 3 * np.arange(3)[:, None] + [[0, 1, 2]]
    pairs = np.concatenate([i[:, [0, 1]], i[:, [0, 2]], i[:, [1, 2]]])
    angles = i[:, [1, 0, 2]]
    frac = np.linalg.solve(at.cell.array.T, (at.positions[pairs[:, 0]] - at.positions[pairs[:, 1]]).T).T
    image = -np.round(frac)

    def values(x, cell):
        r = x[pairs[:, 0]] - x[pairs[:, 1]] + image @ cell
        d = np.linalg.norm(r, axis=1)
        if kind == "bonds":
            return d * d
        return np.r_[d[:6], np.arccos((r[:3] * r[3:6]).sum(1) / (d[:3] * d[3:6]))]

    if kind == "bonds":
        return at, FixBondLengths(pairs, tolerance=1e-12), values
    return at, FixInternals(bonds=[[None, p] for p in pairs[:6].tolist()],
                            angles_deg=[[None, a] for a in angles.tolist()], tolerance=1e-12), values


@pytest.mark.parametrize("kind", ["bonds", "internals"])
@pytest.mark.parametrize("fixed", [(), (3,), (0, 4, 6, 7, 8), (0, 1, 5)])
def test_bond_virial_counts_the_forces_on_fixed_atoms(kind, fixed):
    """The virial of bonds, angles and distances with fixed ends is ``-sum_k lam_k ds_k/dstrain`` with the multipliers
    ``lam_k`` that hold the constraints ``s_k`` while the fixed atoms rest, here from finite differences of ``s_k``. It
    must not change when all atoms move together, for the force projection and for the drift."""
    at, cons, values = water_constraints(kind)
    cell, n = at.cell.array, len(at)
    bound = bind_all([[cons, FixAtoms(fixed)] if fixed else [cons]], [at], "md")
    mass = torch.as_tensor(at.get_masses())
    bc = BatchConstraints.build(bound, [0], 1, torch.device("cpu"), 1.0 / mass, mass)
    batch = SimpleNamespace(system=torch.zeros(n, dtype=torch.int64), cell=torch.as_tensor(cell)[None])
    rng = np.random.default_rng(5)
    f, v = (torch.as_tensor(rng.normal(size=(n, 3))) for _ in range(2))
    v[list(fixed)] = 0.0

    def virials(shift):
        pos = torch.as_tensor(at.positions + shift)
        w = torch.zeros((1, 3, 3), dtype=torch.float64)
        bc.forces(batch, pos, f.clone(), torch.zeros(1), virial=w)
        return w[0].numpy(), bc.shake_virial(batch, pos, pos + 0.02 * v, 0.02, 0.04)[0].numpy()

    eps = 1e-5
    x0 = at.positions
    grad, strain = np.zeros((9, n, 3)), np.zeros((9, 3, 3))
    for i, b in np.ndindex(n, 3):
        dx = np.zeros((n, 3))
        dx[i, b] = eps
        grad[:, i, b] = (values(x0 + dx, cell) - values(x0 - dx, cell)) / (2 * eps)
    for a, b in np.ndindex(3, 3):
        e = np.eye(3)
        e[a, b] += eps
        m = 2 * np.eye(3) - e
        strain[:, a, b] = (values(x0 @ e, cell @ e) - values(x0 @ m, cell @ m)) / (2 * eps)
    free = np.ones(n)
    free[list(fixed)] = 0.0
    wg = grad * (free / at.get_masses())[None, :, None]
    lam = -np.linalg.pinv(np.einsum("kia,lia->kl", grad, wg), rcond=1e-8) @ np.einsum("kia,ia->k", wg, f.numpy())
    want = -np.einsum("k,kab->ab", lam, strain)
    force, drift = virials(0.0)
    np.testing.assert_allclose(force, want, rtol=0, atol=1e-7)
    assert np.abs(want).max() > 0.1 and np.abs(drift).max() > 0.01
    moved = virials([3.0, -2.0, 5.0])
    np.testing.assert_allclose(moved[0], force, rtol=0, atol=1e-8)
    np.testing.assert_allclose(moved[1], drift, rtol=1e-8, atol=1e-8)
    if fixed and not bc.several_held:  # one fixed atom per molecule: the general form gives the same
        bc.several_held = True
        np.testing.assert_allclose(virials(0.0), (force, drift), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("fused", ["0", "1"])
def test_pressure_with_bonds_to_fixed_atoms_does_not_depend_on_the_origin(monkeypatch, fused):
    monkeypatch.setenv("TM_BONDS_FUSED", fused)
    at, pairs = dimers(n_side=3)
    MaxwellBoltzmannDistribution(at, temperature_K=60.0, rng=np.random.default_rng(1))

    def pressure(shift):
        moved = at.copy()
        moved.positions += shift
        return MD(LJModel(), ensemble=NPT(Bussi(tau=50.0), CRescale(pressure=0.5, compressibility=0.5, tau=100.0)),
                  timestep=2.0, constraints=[FixBondLengths(pairs), FixAtoms([0, 7])], seed=1, log_interval=1,
                  ).run(moved, temperature=60.0, steps=5).log["pressure"]

    np.testing.assert_allclose(pressure([2.0, 1.0, -3.0]), pressure(0.0), rtol=0, atol=1e-9)


# ---------------------------------------------------------------- log_stress


def test_log_stress_is_opt_in_and_matches_the_pressure():
    at = tetragonal_argon()
    plain = MD(LJModel(), log_interval=5).run(at, steps=10)
    assert "stress" not in plain.log.dtype.names
    r = MD(LJModel(), log_interval=5, log_stress=True).run(at, steps=10)
    assert r.log["stress"].shape == (len(r.log), 3, 3)
    np.testing.assert_allclose(
        -np.trace(r.log["stress"], axis1=1, axis2=2) / 3,
        r.log["pressure"],
        rtol=1e-10,
        atol=1e-12,
    )
    for k in ("energy", "temperature", "pressure"):
        np.testing.assert_array_equal(r.log[k], plain.log[k])  # nothing else changes


# ---------------------------------------------------------------- review follow-ups


def test_rigid_dimer_gas_pressure_counts_the_constraint_virial():
    """An ideal gas of rigid dimers (no interactions: further apart than the cutoff) has P = N_mol kT / V. Without
    the constraint virial (here all of it is the centripetal, SHAKE, part) the logged pressure would be 5/3 of
    that: the barostat must see the constrained system's pressure."""
    at, pairs = dimers(n_side=3, spacing=12.0)
    MaxwellBoltzmannDistribution(at, temperature_K=300.0, rng=np.random.default_rng(2))
    # a barostat so slow that the cell stays put: only the virial it reads matters here
    ens = NPT(
        Langevin(friction=0.02),
        BerendsenBarostat(pressure=0.0, compressibility=1e-6, tau=1e9),
    )
    r = MD(
        LJModel(),
        ensemble=ens,
        timestep=2.0,
        log_interval=5,
        constraints=[FixBondLengths(pairs)],
        seed=4,
    ).run(at, temperature=300.0, steps=1500)
    assert not r.failed
    from ase import units

    want = len(pairs) * units.kB * 300.0 / at.get_volume() / units.GPa
    p = r.log["pressure"][len(r.log) // 5 :]
    assert abs(p.mean() / want - 1) < 0.25, (p.mean(), want)


def test_symmetry_dof_with_other_constraints_is_counted_in_the_symmetric_subspace():
    from turbomace.constraints import FixCom, bind_all, removed_dof

    at = orthorhombic(temperature=0)
    n = len(at)
    assert abs(projector_rank(at) - 2) < 1e-9  # two free z parameters (one per orbit)
    m = at.get_masses()
    alone = removed_dof(bind_all([[FixSymmetry()]], [at], "md")[0], m)
    assert alone == 3 * n - 2
    with_atom = removed_dof(
        bind_all([[FixSymmetry(), FixAtoms([0])]], [at], "md")[0], m
    )
    assert (
        with_atom == 3 * n - 1
    )  # fixing one atom of an orbit fixes its z parameter, not 3 more
    with_com = removed_dof(bind_all([[FixSymmetry(), FixCom()]], [at], "md")[0], m)
    assert (
        with_com == 3 * n - 2
    )  # symmetric displacements already keep the centre of mass (inversion)


def test_symmetry_dof_counts_bond_rows_and_refuses_what_it_cannot_count():
    from turbomace.constraints import FixCom, FixInternals, bind_all
    from turbomace.constraints.batch import SYMMETRY_DOF_MAX_ATOMS, _removed_with_symmetry

    at = orthorhombic(temperature=0)  # symmetric subspace: one z parameter per orbit
    m = at.get_masses()

    def bound(*cons):
        return bind_all([[FixSymmetry(), *cons]], [at], "md")[0]

    # a bond between the orbits ties the two z parameters together; the symmetric images of the same bond add nothing,
    # and the centre of mass is already kept by the inversion
    assert _removed_with_symmetry(bound(FixBondLengths([(0, 4)])), m) == 3 * len(at) - 1
    assert _removed_with_symmetry(bound(FixBondLengths([(0, 4), (1, 5)])), m) == 3 * len(at) - 1
    assert _removed_with_symmetry(bound(FixBondLengths([(0, 4)]), FixCom()), m) == 3 * len(at) - 1
    with pytest.raises(NotImplementedError, match="FixSymmetry with FixCom needs the masses"):
        _removed_with_symmetry(bound(FixCom()), None)
    with pytest.raises(NotImplementedError, match="FixInternals together with FixSymmetry in MD is not implemented"):
        _removed_with_symmetry(bound(FixInternals(bonds=[(None, (0, 1))])), m)
    with pytest.raises(NotImplementedError, match="more than one FixSymmetry on a structure in MD"):
        _removed_with_symmetry(bound(FixSymmetry(symprec=0.02)), m)
    n = SYMMETRY_DOF_MAX_ATOMS + 1
    big = [(FixSymmetry(), {"rot": np.eye(3)[None], "perm": np.arange(n)[None]})]
    with pytest.raises(NotImplementedError, match=f"dense {3 * n} x {3 * n} projector; up to "):
        _removed_with_symmetry(big, None)


def test_barostat_refusals():
    from turbomace.constraints import Hookean
    from turbomace.md import LangevinPiston, MaskedMTK, MonteCarloBarostat

    at = tetragonal_argon()
    with pytest.raises(NotImplementedError, match="Hookean"):  # a spring to a point has no virial
        MD(
            LJModel(),
            ensemble=NPT(Bussi(), CRescale()),
            constraints=[Hookean(0, at.positions[1] + 0.1, 1.0)],
        ).run(at, steps=1)
    MD(LJModel(), ensemble=NPT(Bussi(), CRescale()), constraints=[Hookean(0, 1, 1.0)]).run(at, steps=1)  # a pair: ok
    with pytest.raises(NotImplementedError, match="FixSymmetry"):
        MD(
            LJModel(),
            ensemble=NPT(Bussi(), MonteCarloBarostat()),
            constraints=[FixSymmetry()],
        ).run(at, steps=1)
    with pytest.raises(NotImplementedError, match="FixSymmetry"):
        MD(
            LJModel(),
            ensemble=NPT(Bussi(), LangevinPiston(anisotropic=True)),
            constraints=[FixSymmetry()],
        ).run(at, steps=1)
    with pytest.raises(ValueError, match="space group"):  # the 4-fold axis maps x onto y: the mask is not invariant
        MD(
            LJModel(),
            ensemble=NPT(Bussi(), MaskedMTK(mask=(True, False, False))),
            constraints=[FixSymmetry()],
        ).run(tetragonal_two_atoms(), steps=1)
    # isotropic piston is fine
    MD(
        LJModel(),
        ensemble=NPT(Bussi(), LangevinPiston(compressibility=0.05, tau=500.0)),
        constraints=[FixSymmetry()],
    ).run(at, steps=2)


def test_reused_symmetric_configuration_keeps_run_state_independent():
    at = orthorhombic()
    before = at.positions.copy()
    sim = MD(
        LJModel(), constraints=[FixSymmetry()], log_stress=True, log_interval=1, seed=7
    )
    first = sim.run(at, steps=4, temperature=40.0)
    first.log["stress"][:] = 999.0
    second = sim.run(at, steps=4, temperature=40.0)
    assert first.symmetry_kept and second.symmetry_kept
    np.testing.assert_array_equal(first.atoms.positions, second.atoms.positions)
    np.testing.assert_array_equal(
        first.atoms.get_velocities(), second.atoms.get_velocities()
    )
    assert not np.any(second.log["stress"] == 999.0)
    np.testing.assert_array_equal(at.positions, before)


def test_monte_carlo_barostat_rejects_constraints_before_evaluation():
    from turbomace.md import MonteCarloBarostat

    with pytest.raises(NotImplementedError, match="MonteCarloBarostat"):
        MD(
            "unused.tmace",
            ensemble=NPT(Bussi(), MonteCarloBarostat()),
            constraints=[FixBondLengths([(0, 1)]), FixAtoms([2])],  # a cluster and a fixed atom
        ).run(tetragonal_argon(), steps=1)


@pytest.mark.cuda
def test_cuda_symmetric_md_repeats_and_logs_constrained_stress():
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from support.helpers import make_model

    skip_unless_cuda("needs a CUDA build and a GPU")
    at = orthorhombic(temperature=0)
    at.set_atomic_numbers(np.full(len(at), 6))
    model = load(export_model(make_model()), device="cuda:0", precision="fp64")
    sim = MD(
        model,
        ensemble=NPT(Bussi(), CRescale(compressibility=0.01, tau=1000.0)),
        constraints=[FixSymmetry()],
        timestep=0.05,
        log_interval=1,
        log_stress=True,
        noise="hash",
        seed=5,
    )
    first = sim.run(at, steps=4, temperature=40.0)
    second = sim.run(at, steps=4, temperature=40.0)
    assert not first.failed and not second.failed
    assert first.symmetry_kept and second.symmetry_kept
    np.testing.assert_allclose(
        first.atoms.positions, second.atoms.positions, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        first.log["stress"], second.log["stress"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        -np.trace(first.log["stress"], axis1=1, axis2=2) / 3,
        first.log["pressure"],
        rtol=1e-10,
        atol=1e-12,
    )

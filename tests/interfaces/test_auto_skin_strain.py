"""The automatic CUDA strain shortcut must imply the original list's full reuse test."""

import numpy as np
import pytest
from ase.build import bulk

from turbomace import _auto_skin, _core
from turbomace.neighbors import SkinGraphBuilder


def _case(factor=1.01):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 3
    nl = SkinGraphBuilder(6., lambda z: z, skin=.04, backend="native")
    nl.topology(atoms)
    atoms.set_cell(atoms.cell * factor, scale_atoms=True)

    def reuse():
        return _auto_skin._strain_reuse(nl, atoms, atoms.positions, atoms.cell.array.tobytes())

    return nl, atoms, reuse


def test_strain_centred_pair_bound(monkeypatch):
    nl, a, reuse = _case()
    a.positions[:, 0] += .25  # common translation cancels in the centred residuals
    a.positions[:2, 0] += .02
    anchor = a.positions.copy()
    for _ in range(2):
        assert reuse()[0]

    # The two outliers move together against all other sites. Their combined
    # centred distance is 2*(.02 + 2*d)*(1 - 2/N), with .1004 A of clearance.
    direction = np.full(len(a), -1.)
    direction[:2] = 1.
    a.positions[:, 0] = anchor[:, 0] + .014 * direction
    assert nl.reusable(a)
    with monkeypatch.context() as ctx:
        ctx.setattr(nl, "reusable", lambda _: pytest.fail("missed a certified hit"))
        assert reuse() == (True, pytest.approx(a.get_volume()))
    a.positions[:, 0] = anchor[:, 0] + .018 * direction
    assert not nl.reusable(a)
    assert reuse() == (False, None)


@pytest.mark.parametrize("change", ["species", "pbc", "image", "nan", "shear"])
def test_strain_rechecks_current_inputs(change):
    nl, a, reuse = _case()
    for _ in range(3):
        assert reuse()[0]
    if change == "species":
        a.numbers[-1] = 32
    elif change == "pbc":
        a.pbc[1] = False
    elif change == "image":
        a.positions[-1] += a.cell[0]
    elif change == "nan":
        a.positions[-1, 1] = np.nan
    else:
        volume = a.get_volume()
        a.cell[1, 0] += .3  # same determinant and positions, different image vectors
        assert a.get_volume() == pytest.approx(volume)
    assert not nl.reusable(a)
    assert reuse() == (False, None)


def test_strain_near_boundary_uses_full_check():
    nl, a, reuse = _case((6. + 5e-10) / 6.04)
    assert nl.reusable(a)
    assert not _auto_skin._strain_bound(nl, a.positions, a.cell.array.tobytes())
    for _ in range(3):
        assert reuse()[0]


@pytest.mark.parametrize("already_anchored", [False, True])
def test_strain_checks_masked_positions(already_anchored):
    nl, a, reuse = _case()
    assert reuse()[0]
    pos = np.ma.array(a.positions, mask=False, copy=True)
    pos.mask[104] = True
    a.arrays["positions"] = pos
    if already_anchored:
        assert reuse()[0]
    # Site 104 starts at (5.43, 5.43, 5.43) before strain. Its zero-image
    # pair with site 0 enters the cutoff, even though the move is masked.
    pos.data[104] = [.019, .011, .013]
    assert not nl.reusable(a)
    assert reuse() == (False, None)


def test_strain_cache_keeps_two_distinct_cells(monkeypatch):
    nl, atoms, reuse = _case()
    first = atoms.copy()
    second = atoms.copy()
    second.set_cell(second.cell * 1.004, scale_atoms=True)
    for frame in (first, second) * 2:
        atoms.set_cell(frame.cell)
        atoms.positions[:] = frame.positions
        assert reuse()[0]
    with monkeypatch.context() as ctx:
        ctx.setattr(nl, "reusable", lambda _: pytest.fail("missed a certified hit"))
        for frame in (first, second):
            atoms.set_cell(frame.cell)
            atoms.positions[:] = frame.positions
            assert reuse() == (True, pytest.approx(frame.get_volume()))
    for _ in range(4):
        atoms.set_cell(atoms.cell * 1.001, scale_atoms=True)
        assert reuse()[0]
        assert len(nl._ref["strain"]) <= 2


def _rotated_case():
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 3
    nl = SkinGraphBuilder(6., lambda z: z, skin=.04, backend="native")
    nl.topology(a)
    return nl, a


def test_strain_motion_cycles_and_revalidates(monkeypatch):
    nl, a = _rotated_case()
    original = nl._ref
    # A rotation plus translation needs centring and a genuine bound on stretch.
    b = a.copy()
    b.rotate(5., "z", rotate_cell=True)
    b.translate([.2, -.1, .05])
    b.rattle(.001, seed=31)
    with monkeypatch.context() as ctx:
        ctx.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("unexpected SVD"))
        for x in (b, a, b):
            assert nl.topology(x)[0] is original
    for name in ("species", "periodic", "image", "invalid"):
        x = b.copy()
        if name == "species":
            x.numbers[-1] = 32
        elif name == "periodic":
            x.pbc[-1] = False
        elif name == "image":
            x.positions[-1] += x.cell[1]
        else:
            x.positions[-1, 0] = np.nan
        assert not nl.reusable(x)
    # A volume-preserving shear can shorten one direction enough to expire the list.
    shear = a.copy()
    cell = a.cell.array.copy()
    cell[1, 0] += .04 * cell[0, 0]
    shear.set_cell(cell, scale_atoms=True)
    assert not nl.reusable(shear)
    assert nl.topology(shear)[0] is not original


def test_strain_motion_leaves_ties_to_full_check():
    nl, a = _rotated_case()
    ref = nl._ref
    a.set_cell(a.cell * 1.01, scale_atoms=True)

    def quick():
        return _core._skin_strain_motion(a.positions, ref["frac"], a.cell.array, ref["cinv"], ref["cell"],
                                         nl.cutoff, nl.skin, ref["condition"], ref["position_scale"], ref["roundoff"])

    # Equal, opposite residuals attain the farthest-corner bound exactly.
    room = 1.01 * (nl.cutoff + nl.skin) - nl.cutoff
    sign = np.ones(len(a))
    sign[::2] = -1.
    base = a.positions[:, 0].copy()
    for gap, fast, allowed in ((1e-4, True, True), (1e-8, False, True), (-1e-8, False, False)):
        a.positions[:, 0] = base + .5 * (room - gap) * sign
        assert quick() is fast
        assert nl.reusable(a) is allowed

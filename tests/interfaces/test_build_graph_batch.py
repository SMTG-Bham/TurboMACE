"""``build_graph`` of a batch through one native ``neighbor_list_batch`` call (#311, with #310's image indices).

For two or more structures on the native list, ``build_graph`` makes one ``_core.neighbor_list_batch`` call
instead of one ``_core.neighbor_list`` per structure. The claim tested here: every array of the graph (positions,
species, system, sender, receiver, shifts, and the cells and periodic flags) is identical, dtype and bits, to the
per-structure loop that ``TM_NL_PAR=0`` keeps, with and without ``images``; errors are the loop's, in its order;
``compute`` on a batch gives bit-identical results either way.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph


def _sp(z):
    return np.asarray(z, dtype=np.int32)


def _structures():
    out = sample_structures()
    big = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 2)
    big.rattle(0.05, seed=3)
    out.append(big)
    slab = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 1)
    slab.rattle(0.05, seed=4)
    slab.pbc = [True, False, True]
    out.append(slab)
    rng = np.random.default_rng(5)
    for k in range(24):  # many small systems: searched one per thread in the batch call
        a = bulk("C", "diamond", a=3.57, cubic=True)
        a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
        a.rattle(0.05, seed=10 + k)
        out.append(a)
    return out


def _graphs(atoms, cutoff, images, monkeypatch):
    monkeypatch.setenv("TM_NL_PAR", "0")
    ref = build_graph(atoms, cutoff, _sp, images=images)
    monkeypatch.delenv("TM_NL_PAR")
    new = build_graph(atoms, cutoff, _sp, images=images)
    return ref, new


def _assert_same(ref, new):
    (g0, c0, p0), (g1, c1, p1) = ref, new
    for k in ("positions", "species", "system", "sender", "receiver", "shifts"):
        a, b = np.asarray(getattr(g0, k)), np.asarray(getattr(g1, k))
        assert a.dtype == b.dtype and a.shape == b.shape, k
        assert a.tobytes() == b.tobytes(), k  # bit for bit
    assert g0.n_systems == g1.n_systems and g0.version == g1.version == -1
    assert len(c0) == len(c1) and len(p0) == len(p1)
    for x, y in zip(c0, c1):
        assert x.dtype == y.dtype and np.array_equal(x, y)
    for x, y in zip(p0, p1):
        assert x.dtype == y.dtype and np.array_equal(x, y)


@pytest.mark.parametrize("images", [False, True])
@pytest.mark.parametrize("cutoff", [3.0, 5.0])
def test_batch_graph_matches_loop(images, cutoff, monkeypatch):
    ref, new = _graphs(_structures(), cutoff, images, monkeypatch)
    assert len(new[0].sender) > 0
    _assert_same(ref, new)


@pytest.mark.parametrize("images", [False, True])
def test_batch_makes_one_native_call(images, monkeypatch):
    from turbomace import _core

    def per_structure(*args):
        raise AssertionError("the per-structure list ran")

    monkeypatch.setattr(_core, "neighbor_list", per_structure)
    g, _, _ = build_graph(_structures(), 4.0, _sp, images=images)
    assert g.n_systems == len(_structures())


@pytest.mark.parametrize("images", [False, True])
def test_batch_with_empty_structure_matches_loop(images, monkeypatch):
    atoms = sample_structures()
    atoms.insert(1, Atoms(cell=np.eye(3) * 5.0, pbc=True))
    _assert_same(*_graphs(atoms, 4.0, images, monkeypatch))


def _raises(atoms, species_of, monkeypatch):
    msgs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("TM_NL_PAR", flag)
        with pytest.raises((RuntimeError, ValueError)) as info:
            build_graph(atoms, 4.0, species_of, images=True)
        msgs.append((type(info.value), str(info.value)))
    assert msgs[0] == msgs[1]
    return msgs[0]


def test_batch_errors_are_the_loops(monkeypatch):
    atoms = _structures()[:6]
    bad = atoms[4].copy()
    bad.positions[3] = bad.positions[1]  # coincident atoms in structure 4 (the list fails there)
    atoms[4] = bad
    kind, msg = _raises(atoms, _sp, monkeypatch)
    assert kind is RuntimeError and "coincident atoms 1 and 3" in msg

    def no_oxygen(z):
        if 8 in set(int(x) for x in z):
            raise ValueError("element 8 not in the model")
        return _sp(z)

    # the loop meets the species error of structure 0 before the list error of structure 4
    kind, msg = _raises(atoms, no_oxygen, monkeypatch)
    assert kind is ValueError and msg == "element 8 not in the model"


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_compute_batch_bit_identical(variant_cases, monkeypatch, precision):
    (prog, _), *_ = variant_cases("residual")
    tm = load(prog, precision=precision)
    atoms = _structures()
    monkeypatch.setenv("TM_NL_PAR", "0")
    ref = tm.compute(atoms, forces=True, stress=True, node_energy=True)
    monkeypatch.delenv("TM_NL_PAR")
    new = tm.compute(atoms, forces=True, stress=True, node_energy=True)
    for k in ("energy", "forces", "stress", "node_energy"):
        x, y = np.asarray(ref[k]), np.asarray(new[k])
        assert x.shape == y.shape and np.array_equal(x, y), (k, float(np.abs(x - y).max()))

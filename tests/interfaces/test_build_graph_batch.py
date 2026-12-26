"""``build_graph`` of a batch through one native ``neighbor_list_batch`` call.

For two or more structures on the native list, ``build_graph`` makes one ``_core.neighbor_list_batch`` call
instead of one ``_core.neighbor_list`` per structure. The claim tested here: every array of the graph (positions,
species, system, sender, receiver, shifts, and the cells and periodic flags) is identical, dtype and bits, to the
per-structure loop that ``TM_NL_PAR=0`` keeps, with and without ``images``; errors are the loop's, in its order.
On the CPU ``compute`` evaluates the graph ``build_graph`` makes, so its results are bit-identical either way.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.helpers import sample_structures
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
def test_batch_graph_matches_loop(images, monkeypatch):
    ref, new = _graphs(_structures(), 5.0, images, monkeypatch)
    assert len(new[0].sender) > 0
    _assert_same(ref, new)


def test_batch_makes_one_native_call(monkeypatch):
    from turbomace import _core

    def per_structure(*args):
        raise AssertionError("the per-structure list ran")

    monkeypatch.setattr(_core, "neighbor_list", per_structure)
    g, _, _ = build_graph(_structures(), 4.0, _sp, images=True)
    assert g.n_systems == len(_structures())


def test_batch_with_empty_structure_matches_loop(monkeypatch):
    atoms = sample_structures()
    atoms.insert(1, Atoms(cell=np.eye(3) * 5.0, pbc=True))
    _assert_same(*_graphs(atoms, 4.0, True, monkeypatch))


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



@pytest.mark.parametrize("backend", ["native", "vesin", "cuda", "hip"])
@pytest.mark.parametrize("images", [False, True])
def test_no_structures_requires_no_neighbour_search(backend, images, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an empty sequence has no atoms to map or neighbours to find")

    monkeypatch.setattr("turbomace.neighbors._single_nl", unexpected)
    graph, cells, pbcs = build_graph((), 4.5, unexpected, backend=backend, images=images)
    assert graph.n_systems == 0 and graph.version == -1
    assert cells == pbcs == []
    assert graph.positions.shape == graph.shifts.shape == (0, 3)
    assert graph.positions.dtype == np.float64
    assert graph.shifts.dtype == (np.int32 if images and backend != "cuda" else np.float64)
    for indices in graph.species, graph.system, graph.sender, graph.receiver:
        assert indices.dtype == np.int32 and indices.shape == (0,)
    with pytest.raises(ValueError, match="neighbor_backend"):
        build_graph([], 4.5, unexpected, backend="invalid")


@pytest.mark.parametrize("images", [False, True])
def test_empty_graph_and_one_empty_structure(variant_cases, images):
    from turbomace import load

    program, _ = variant_cases()[0]
    model = load(program)
    for structures in ([], [Atoms()]):
        graph, cells, pbcs = build_graph(structures, model.r_max, model.species_of, images=images)
        assert graph.n_systems == len(cells) == len(pbcs) == len(structures)
        outputs = model.compute_graph(graph, cells=cells, pbc=pbcs, node_energy=True)
        assert outputs["energy"].shape == (len(structures),)
        assert outputs["dE_dstrain"].shape == (len(structures), 3, 3)
        assert outputs["forces"].shape == (0, 3) and outputs["node_energy"].shape == (0,)

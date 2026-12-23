"""The engine's own neighbour search of small lists (prepare_graph_search): the graph of the separate search and
prepare_graph, so the same results bit for bit, for periodic and open structures, batches and changing inputs."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from support.devices import requires_cuda
from support.halo_helpers import _cell

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(params=["fp32", "fp64"])
def model(request, variant_cases, tmp_path):
    from turbomace import load

    path = tmp_path / "model.tmace"
    variant_cases("three_layers")[0][0].save(str(path))
    m = load(str(path), device="cuda", precision=request.param)
    if not hasattr(m.engine, "prepare_graph_search"):
        pytest.skip("built without prepare_graph_search")
    m._engine_search_sm100 = True  # below 128 atoms on every GPU
    return m


def _structures():
    base = _cell(reps=1)
    z = sorted(set(base.numbers))
    rng = np.random.default_rng(5)
    big = _cell(reps=3)
    big.rattle(0.03, seed=1)
    moved = big.copy()
    moved.rattle(0.02, seed=2)
    outside = big.copy()  # atoms outside the cell: image indices of the unwrapped input
    outside.positions += rng.integers(-1, 2, size=(len(big), 3)) @ big.cell.array
    order = big[rng.permutation(len(big))]
    swapped = big.copy()
    swapped.numbers = np.where(big.numbers == z[0], z[-1], big.numbers)
    slab = big.copy()
    slab.pbc = (True, True, False)
    cluster = big.copy()
    cluster.pbc = False
    strained = big.copy()
    strained.set_cell(big.cell.array @ (np.eye(3) + 0.01 * rng.normal(size=(3, 3))), scale_atoms=True)
    tiny = base[:1]  # one atom in a short cell: image indices beyond one
    pair = Atoms([z[0], z[-1]], [[0, 0, 0], [0, 0, 1.7]])
    return dict(big=big, moved=moved, outside=outside, order=order, swapped=swapped, slab=slab, cluster=cluster,
                strained=strained, tiny=tiny, again=moved, pair=pair, batch=[big, tiny, cluster, slab, pair],
                small=[base, tiny])


def test_matches_the_separate_search(model, monkeypatch):
    cases = _structures()
    want = {}
    monkeypatch.setenv("TM_NL_ENGINE", "0")
    monkeypatch.setattr("turbomace.model._cuda_gpu_list", lambda atoms: True)
    for name, atoms in cases.items():
        want[name] = model.compute(atoms, skin=0.0)
    assert model.engine.memory_report()["graph_searches"] == 0
    monkeypatch.delenv("TM_NL_ENGINE")
    for name, atoms in cases.items():
        got = model.compute(atoms, skin=0.0)
        for k, v in want[name].items():
            np.testing.assert_array_equal(got[k], v, err_msg=f"{name} {k}")
    report = model.engine.memory_report()
    assert report["graph_searches"] == len(cases)
    # moved after big (and outside after moved) keep the sorted nodes, so do slab, cluster and strained
    assert report["graph_search_sorts"] < len(cases)


def test_grows_and_shrinks(model):
    small, large = _cell(reps=2), _cell(reps=4)
    small.rattle(0.02, seed=1)
    first = model.compute(small, skin=0.0)
    big = model.compute(large, skin=0.0)
    for atoms, want in ((small, first), (large, big), (small, first)):
        got = model.compute(atoms, skin=0.0)
        for k in want:
            np.testing.assert_array_equal(got[k], want[k])


def test_falls_back_and_reports_errors(model, monkeypatch):
    atoms = _cell(reps=2)
    want = model.compute(atoms, skin=0.0)
    searches = model.engine.memory_report()["graph_searches"]
    # an atom with more than 256 neighbours takes the separate search
    dense = bulk("Cu", "fcc", a=2.4, cubic=True)
    dense.numbers[:] = atoms.numbers[0]
    monkeypatch.setenv("TM_NL_ENGINE", "0")
    monkeypatch.setattr("turbomace.model._cuda_gpu_list", lambda a: True)
    ref = model.compute(dense, skin=0.0)
    monkeypatch.delenv("TM_NL_ENGINE")
    got = model.compute(dense, skin=0.0)
    np.testing.assert_array_equal(got["forces"], ref["forces"])
    if (model.engine.memory_report()["graph_searches"] == searches) != (_degree(dense, model.r_max) > 256):
        pytest.fail("the engine search ran on the wrong side of its neighbour limit")
    twice = atoms.copy()
    twice.positions[1] = twice.positions[0]
    with pytest.raises(RuntimeError, match="coincident atoms 0 and 1"):
        model.compute(twice, skin=0.0)
    lost = atoms.copy()
    lost.positions[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite position"):
        model.compute(lost, skin=0.0)
    got = model.compute(atoms, skin=0.0)  # and the engine goes on
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])


def _degree(atoms, cutoff):
    from ase.neighborlist import neighbor_list

    return int(np.bincount(neighbor_list("i", atoms, cutoff)).max())


def test_isolated_atoms(model):
    far = molecule("H2")
    far.numbers[:] = _cell(reps=1).numbers[0]
    far.positions[1] += 50.0
    got = model.compute(far, skin=0.0)
    assert not np.any(got["forces"])

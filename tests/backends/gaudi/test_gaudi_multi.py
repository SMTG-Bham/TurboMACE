"""MultiHPU (#157): batches across a node's Gaudi cards, one worker process per card.

A worker must acquire its card itself, so the cards used are those this test process does not hold: with one
card assigned, run this file in its own pytest process (it skips when an earlier test file holds the card). Needs
the runtime, the fixtures (see test_gaudi.py) and a Gaudi allocation; ``--gpus=2`` or more also exercises the split.
"""
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FIX = os.environ.get("TM_GAUDI_FIXTURES", os.path.join(ROOT, "build", "gaudi", "fixtures"))
from turbomace.gaudi.runtime import lib_dir  # noqa: E402

pytestmark = [
    pytest.mark.gaudi,
    pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                       reason="no Gaudi card assigned"),
    pytest.mark.skipif(not os.path.exists(os.path.join(lib_dir(), "libtm_gaudi_rt.so")),
                       reason="Gaudi runtime not built (bench/gaudi/build.sh)"),
    pytest.mark.skipif(not os.path.exists(os.path.join(FIX, "mp0_medium.tmace")),
                       reason="fixtures missing (python -m bench.gaudi_fixtures)"),
]
TOL_E, TOL_F = 2e-5, 2e-4  # fp32 on the card against the fp64 CPU engine (test_gaudi.py)


def _free_cards():
    from turbomace.gaudi import runtime as grt
    from turbomace.gaudi.multi import assigned_cards

    held = grt._RT.card if grt._RT is not None and not grt._RT._closed else None
    return [c for c in range(assigned_cards()) if c != held]


@pytest.fixture(scope="module")
def pool():
    from turbomace.gaudi import MultiHPU

    cards = _free_cards()
    if not cards:
        pytest.skip("this process holds the only assigned card: run test_gaudi_multi.py in its own pytest process")
    with MultiHPU(os.path.join(FIX, "mp0_medium.tmace"), cards=cards) as p:
        yield p


def _structures():
    from ase.build import bulk, molecule

    cu = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    cu.rattle(0.03, seed=1)
    nacl = bulk("NaCl", "rocksalt", a=5.64) * (2, 2, 2)
    nacl.rattle(0.03, seed=2)
    h2o = molecule("H2O")
    h2o.center(vacuum=6.0)
    big = bulk("Cu", "fcc", a=3.61, cubic=True) * (4, 4, 4)
    big.rattle(0.03, seed=3)
    return [cu, nacl, h2o, big]


def test_compute_matches_cpu_in_input_order(pool):
    import turbomace as tm

    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    items = _structures()
    r, c = pool.compute(items), cpu.compute(items)
    n = np.array([len(a) for a in items])
    assert r["energy"].shape == (len(items),) and r["forces"].shape == (n.sum(), 3)
    assert (np.abs(r["energy"] - c["energy"]) / n).max() < TOL_E
    assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
    assert np.abs(r["stress"] - c["stress"]).max() < TOL_E
    one = pool.compute(items[2])  # a single structure keeps the single-structure layout
    assert np.ndim(one["energy"]) == 0 and abs(one["energy"] - c["energy"][2]) < TOL_E * n[2]


def test_relax_and_md_through_the_pool(pool):
    """relax and md through the workers: results in input order, per-structure options split with the structures,
    and the same NVE trajectory as a second pool call (initial velocities follow each structure's id)."""
    from turbomace.md import NVE
    from turbomace.relax import NoCell

    items = [a for a in _structures() if a.pbc.all()]
    relaxed = pool.relax(items, steps=10, cell=NoCell())
    assert [len(r.atoms) for r in relaxed] == [len(a) for a in items]
    temps = [300.0 + 10 * k for k in range(len(items))]
    a = pool.md(items, ensemble=NVE(), temperature=temps, steps=5, seed=3)
    b = pool.md(items[::-1], ensemble=NVE(), temperature=temps[::-1], steps=5, seed=3,
                structure_ids=list(range(len(items)))[::-1])
    for x, y in zip(a, b[::-1]):
        assert np.allclose(x.atoms.positions, y.atoms.positions, rtol=0, atol=1e-5)


def test_relax_chunks_from_a_shared_queue(pool):
    """Relaxations go out as chunks from a shared queue (#408): every structure comes back in input order with the
    result of a fixed split, and return_stats merges each card's chunks."""
    from turbomace.relax import NoCell

    items = []
    for k in range(6):
        a = _structures()[k % 2].copy()
        a.rattle(0.02 + 0.02 * (k % 3), seed=10 + k)
        items.append(a)
    old = pool.relax_chunks
    try:
        pool.relax_chunks = 1
        fixed = pool.relax(items, fmax=0.02, steps=300, cell=NoCell())
        pool.relax_chunks = 3
        queued, stats = pool.relax(items, fmax=0.02, steps=300, cell=NoCell(), return_stats=True)
    finally:
        pool.relax_chunks = old
    for a, x, y in zip(items, fixed, queued):
        assert len(y.atoms) == len(a) and x.converged and y.converged
        assert abs(x.energy - y.energy) < 1e-4
    assert sum(st.steps for st in stats.values()) > 0 and set(stats) <= {m.device for m in pool.models}


def test_pipelined_compute_in_the_workers(pool):
    """#405: with pipeline_atoms each worker runs its share in chunks through compute_pipelined; the results keep
    the batch layout and input order, and match one call per share to float32 rounding."""
    items = _structures() * 3
    old = pool.pipeline_atoms
    try:
        pool.pipeline_atoms = 0
        ref = pool.compute(items)
        pool.pipeline_atoms = 200
        res = pool.compute(items)
    finally:
        pool.pipeline_atoms = old
    assert set(res) == set(ref)
    for key in ref:
        assert np.shape(res[key]) == np.shape(ref[key])
    n = np.array([len(a) for a in items])
    assert (np.abs(res["energy"] - ref["energy"]) / n).max() < 1e-6
    assert np.abs(res["forces"] - ref["forces"]).max() < 1e-5
    assert np.abs(res["stress"] - ref["stress"]).max() < 1e-6


def test_unpicklable_option_is_reported(pool):
    from turbomace.md import NVE

    with pytest.raises(TypeError, match="picklable"):
        pool.md(_structures()[:2], ensemble=NVE(), temperature=300.0, steps=2, callback=lambda *a: None)


def test_release_workspace_in_every_worker(pool):
    """#403: the workers keep their buffers between calls; release_workspace frees them in every worker, and the
    next call gives the same results."""
    items = _structures()
    before = pool.compute(items)
    held = [r["total"] for r in pool.memory_report()]
    freed = pool.release_workspace()
    assert len(freed) == len(pool.cards) == len(held)
    for f, h, r in zip(freed, held, pool.memory_report()):
        assert 0 <= f <= h and r["total"] == h - f
    assert sum(freed) > 0
    after = pool.compute(items)
    assert np.array_equal(after["energy"], before["energy"]) and np.array_equal(after["forces"], before["forces"])

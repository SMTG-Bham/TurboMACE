"""Relaxation and NpT above 2^21 atoms with the counts-only graph (#122; #88/#89 follow-up: only fixed-cell NVT, NpT
at 2.1M atoms and relaxation at 1.1M atoms had been compared with stored edges, never fp64, FIRE or a relaxation
above 2.1M atoms). From 2^21 atoms the drivers pick the counts-only graph themselves (``TM_MD_REGEN`` unset): no
edge arrays, the engine regenerates every tile's edges from the search's cell list. At a fixed tile size that must
follow the stored-edge list (``TM_MD_REGEN=0``) bit for bit, rebuilds included, with ``TM_REGEN_ONCE=0`` (the edges
regenerated in every pass) and with its default (materialised once per call when they fit, #105). The small-system
twins are in ``test_relax.py`` / ``tests/md/test_md.py``. Needs an 80 GB GPU; a few minutes per case on an A100."""

import numpy as np
import pytest
import torch

from turbomace.relax import LBFGS, ExpCell, Relaxation

LARGE = 1 << 21

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]


def _needs_memory(gib=70):
    if torch.cuda.get_device_properties(0).total_memory < gib * 2**30:
        pytest.skip(f"needs a GPU with {gib} GiB")


def _program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _large(seed):
    from support.helpers import sample_structures

    base = [s for s in sample_structures() if s.pbc.all()][0]  # 16 atoms
    a = base * (64, 64, 33)  # 2,162,688 atoms
    assert len(a) > LARGE
    a.rattle(0.05, seed=seed)
    return a


def _engine(tm):
    e = tm.engine  # one plan in both modes, so the results are the same bits
    e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 32768, 0, 1, 1, 1
    return e


def test_cuda_relax_above_2m_counts_only_matches_stored_edges(monkeypatch):
    from support.helpers import regen_cases, regen_env
    from turbomace import load

    _needs_memory()
    program = _program()
    a = _large(seed=4)
    res = {}
    for mode, once in regen_cases(counts=None):
        regen_env(monkeypatch, mode, once)
        tm = load(program, device="cuda", precision="fp32")
        e = _engine(tm)
        res[mode, once], st = Relaxation(tm, optimizer=LBFGS(), cell=ExpCell(), skin=0.02).run(
            [a], fmax=1e-9, steps=8, return_stats=True)
        assert st.rebuilds > 1, mode
        if once == "0":
            assert bool(e.memory_report()["graph_counts_only"]) == (mode is None), mode
        del tm, e
        torch.cuda.empty_cache()
    for case in regen_cases(counts=None)[1:]:
        x, y = res["0", "0"][0], res[case][0]
        assert not x.failed and not y.failed
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert x.energy == y.energy


@pytest.mark.parametrize("precision", ["fp64"])
def test_cuda_npt_above_2m_counts_only_matches_stored_edges(monkeypatch, precision):
    from support.helpers import regen_cases, regen_env
    from turbomace import load
    from turbomace.md import MD, NPT, CRescale, Langevin

    _needs_memory()
    program = _program()
    a = _large(seed=5)
    runs = {}
    for mode, once in regen_cases(counts=None):
        regen_env(monkeypatch, mode, once)
        tm = load(program, device="cuda", precision=precision)
        e = _engine(tm)
        ens = NPT(Langevin(0.05), CRescale(pressure=0.05, compressibility=0.3, tau=50.0))
        runs[mode, once], st = MD(tm, ensemble=ens, timestep=1.0, skin=0.02, log_interval=2, seed=2).run(
            [a], steps=8, temperature=600, return_stats=True)
        assert st.rebuilds > 1, mode
        if once == "0":
            assert bool(e.memory_report()["graph_counts_only"]) == (mode is None), mode
        del tm, e
        torch.cuda.empty_cache()
    for case in regen_cases(counts=None)[1:]:
        x, y = runs["0", "0"][0], runs[case][0]
        assert not x.failed and not y.failed
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert x.log.tobytes() == y.log.tobytes()

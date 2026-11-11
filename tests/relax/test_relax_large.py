"""Relaxation and NpT above 2^21 atoms with the counts-only graph (#122; #88/#89 follow-up: only fixed-cell NVT, NpT
at 2.1M atoms and relaxation at 1.1M atoms had been compared with stored edges, never fp64, FIRE or a relaxation
above 2.1M atoms). From 2^21 atoms the drivers pick the counts-only graph themselves (``TM_MD_REGEN`` unset): no
edge arrays, the engine regenerates every tile's edges from the search's cell list. At a fixed tile size that must
follow the stored-edge list (``TM_MD_REGEN=0``) bit for bit, rebuilds included. The small-system twins with every
optimiser are in ``test_relax.py`` / ``tests/md/test_md.py``. BFGS keeps a dense (3N)^2 Hessian, so it is tested
there only. Needs an 80 GB GPU; a few minutes per case on an A100."""

import numpy as np
import pytest
import torch

from turbomace.relax import FIRE, LBFGS, ExpCell, relax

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


@pytest.mark.parametrize("precision,optimizer", [("fp64", "fire"), ("fp32", "lbfgs"), ("fp64", "lbfgs")])
def test_cuda_relax_above_2m_counts_only_matches_stored_edges(monkeypatch, precision, optimizer):
    from turbomace import load

    _needs_memory()
    program = _program()
    a = _large(seed=4)
    res = {}
    for mode in ("0", None):
        if mode is None:
            monkeypatch.delenv("TM_MD_REGEN", raising=False)
        else:
            monkeypatch.setenv("TM_MD_REGEN", mode)
        tm = load(program, device="cuda", precision=precision)
        e = _engine(tm)
        opt = {"fire": FIRE, "lbfgs": LBFGS}[optimizer]()
        res[mode], st = relax([a], tm, optimizer=opt, cell=ExpCell(), fmax=1e-9, steps=30 if optimizer == "fire" else 8,
                                   skin=0.02, return_stats=True)  # FIRE starts with small steps: rebuilds come later
        assert st.rebuilds > 1, mode
        assert bool(e.memory_report()["graph_counts_only"]) == (mode is None), mode
        del tm, e
        torch.cuda.empty_cache()
    x, y = res["0"][0], res[None][0]
    assert not x.failed and not y.failed
    assert np.array_equal(x.atoms.positions, y.atoms.positions)
    assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
    assert x.energy == y.energy


@pytest.mark.parametrize("precision", ["fp64"])
def test_cuda_npt_above_2m_counts_only_matches_stored_edges(monkeypatch, precision):
    from turbomace import load
    from turbomace.md import NPT, CRescale, Langevin, md

    _needs_memory()
    program = _program()
    a = _large(seed=5)
    runs = {}
    for mode in ("0", None):
        if mode is None:
            monkeypatch.delenv("TM_MD_REGEN", raising=False)
        else:
            monkeypatch.setenv("TM_MD_REGEN", mode)
        tm = load(program, device="cuda", precision=precision)
        e = _engine(tm)
        ens = NPT(Langevin(0.05), CRescale(pressure=0.05, compressibility=0.3, tau=50.0))
        runs[mode], st = md([a], tm, ensemble=ens, timestep=1.0, steps=8, temperature=600, skin=0.02, log_interval=2,
                            seed=2, return_stats=True)
        assert st.rebuilds > 1, mode
        assert bool(e.memory_report()["graph_counts_only"]) == (mode is None), mode
        del tm, e
        torch.cuda.empty_cache()
    x, y = runs["0"][0], runs[None][0]
    assert not x.failed and not y.failed
    assert np.array_equal(x.atoms.positions, y.atoms.positions)
    assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
    assert x.log.tobytes() == y.log.tobytes()

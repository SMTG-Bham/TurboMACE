"""Receiver tiling of interaction layers (#25-#34): tiled results match the untiled path, are deterministic,
and keeping the tile values the backward reads (#34) gives the same bits as recomputing them per tile."""

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("name", ["residual", "three_layers", "att", "agnesi_zbl", "bias_readout_multihead"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tiled_matches_untiled(name, precision):
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    from helpers import make_model, sample_structures
    from test_export_reference import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    ref = tm.compute_graph(g, node_energy=True)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for rows in (7, 40):
        tm.engine.tile_rows = rows
        for ckpt in (False, True):
            tm.engine.checkpointing = ckpt
            by_mode = {}
            for keep in (0, 1):
                tm.engine.keep_tiles = keep
                out = tm.compute_graph(g, node_energy=True)
                again = tm.compute_graph(g, node_energy=True)
                for k in ref:
                    assert np.array_equal(out[k], again[k]), (rows, ckpt, keep, k)
                    scale = np.abs(ref[k]).max() + 1e-30
                    assert np.abs(out[k] - ref[k]).max() / scale < tol, (rows, ckpt, keep, k)
                by_mode[keep] = out
            for k in ref:
                assert np.array_equal(by_mode[0][k], by_mode[1][k]), (rows, ckpt, k)
    tm.engine.keep_tiles = -1
    tm.engine.tile_rows = 0
    assert tm.engine.keep_tiles == -1
    with pytest.raises(ValueError):
        tm.engine.keep_tiles = 2


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_capacity_profile_matches_speed(precision):
    """The capacity profile (#35) builds each tile's sender lists on demand and never keeps layer values;
    it must give the same bits as the speed profile at the same tile size."""
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    from helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    assert tm.engine.profile == "auto"
    tm.engine.tile_rows = 7
    tm.engine.checkpointing = True
    tm.engine.keep_tiles = 0
    tm.engine.profile = "speed"
    fast = tm.compute_graph(g, node_energy=True)
    assert not tm.engine.capacity_active
    tm.engine.profile = "capacity"
    lean = tm.compute_graph(g, node_energy=True)
    assert tm.engine.capacity_active
    for k in fast:
        assert np.array_equal(fast[k], lean[k]), k
    with pytest.raises(ValueError):
        tm.engine.profile = "fast"

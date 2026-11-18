"""Receiver tiling (#25) of polar models on CUDA (#427, step 2).

A tiled layer of a polar model covers its conv and the row-local ops before the first long-range op; the long-range
stage runs whole after the tiles, and the long-range ops' dE/dpos and strain derivatives are added after the tiles'
forces and virial. Forced tiles, with the geometry per tile or graph-sized, must give the untiled results to the
rounding tests/backends/cuda/test_cuda_tiling.py allows for the other models, on the structures of
tests/parity/test_polar.py alone and as one batch, and the automatic choice must tile a polar model whose untiled
plan does not fit (engine.reserve_external).
"""

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def program():
    import torch

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    try:
        return export_model(make_polar_model(num_interactions=3, recursion_steps=2))
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")


def _structures():
    from support.polar_cases import structures, with_inputs

    return with_inputs(structures())


def _close(out, ref, tol, what):
    for k in ("energy", "forces", "stress"):
        r, o = np.asarray(ref[k]), np.asarray(out[k])
        scale = max(np.nanmax(np.abs(r)), 1e-30)
        assert np.array_equal(np.isnan(o), np.isnan(r)), (what, k)
        assert np.nanmax(np.abs(o - r)) / scale < tol, (what, k, np.nanmax(np.abs(o - r)) / scale)


@pytest.mark.parametrize("radial", ["exact", "spline"])
@pytest.mark.parametrize("geometry", [1, 0])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tiled_polar_model_matches_untiled(program, precision, geometry, radial):
    from turbomace import load

    tm = load(program, radial=radial, precision=precision, device="cuda")
    e = tm.engine
    # fp32: the polar stage sums in float64 from float32 features, and tiles change the order the layers sum in;
    # tests/parity/test_polar.py allows 2e-4 relative for fp32 on CUDA
    tol = 1e-12 if precision == "fp64" else 1e-4
    ats = _structures()
    for batch in [[a] for a in ats] + [ats]:
        n = sum(len(a) for a in batch)
        e.tile_rows, e.tile_geometry = 0, -1
        ref = tm.compute(batch, forces=True, stress=True)
        e.tile_rows, e.tile_geometry = 7, geometry
        out = tm.compute(batch, forces=True, stress=True)
        if n > 7:
            assert e.memory_report()["tile_rows_active"] == 7
            if not geometry:
                assert not e.geometry_tiled
            elif radial == "spline":  # every conv tiled: the polar stage is left out of the tiles
                assert e.geometry_tiled
        _close(out, ref, tol, (n, geometry))
        again = tm.compute(batch, forces=True, stress=True)
        for k in ("energy", "forces", "stress"):
            assert np.array_equal(again[k], out[k], equal_nan=True), k  # deterministic


def test_automatic_tiles_for_a_polar_model_that_does_not_fit(program):
    import torch

    from turbomace import load

    tm = load(program, radial="exact", device="cuda")
    e = tm.engine
    ats = _structures()
    big = ats[3] * (6, 6, 6)  # 3456 atoms: tile sizes of 1024 and 2048 rows are candidates
    big.info.update(ats[3].info)
    ref = tm.compute(big, forces=True, stress=True)
    assert e.memory_report()["tile_rows_active"] == 0
    free, _ = torch.cuda.mem_get_info()
    e.reserve_external = int(free)  # as if the caller kept all free memory: the untiled plan no longer fits
    try:
        out = tm.compute(big, forces=True, stress=True)
        assert e.memory_report()["tile_rows_active"] > 0 or e.checkpoint_active
        _close(out, ref, 1e-12, "auto")
    finally:
        e.reserve_external = 0

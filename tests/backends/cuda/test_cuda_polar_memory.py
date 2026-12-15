"""Layer checkpointing and receiver tiling of polar models on CUDA (the two ways a polar model fits in memory).

The structures are those of tests/parity/test_polar.py: a crystal (k-space), an open molecule (real space), a slab
(dipole correction), a larger crystal and a cell too small for any k-vector, each with its own charge, spin and
field, alone and as one batch.

Checkpointing: a checkpointed call replays a middle layer's ops before its backward; the polar ops are pure functions
of their inputs and of the call's cached k-space geometry, so forced checkpointing gives the plain results (to the
rounding tests/backends/cuda/test_cuda_memory.py allows for the other models), automatic checkpointing gives the
forced results bit for bit, and the node arena does not grow. Three interaction layers leave two middle layers to
replay.

Tiling: a tiled layer of a polar model covers its conv and the row-local ops before the first long-range op; the
long-range stage runs whole after the tiles. The edge geometry and the harmonics, of (y, z, x) for PolarMACE, are per
tile when asked (tile_geometry=1) or graph-sized (0). Forced tiles must give the untiled results to the rounding
tests/backends/cuda/test_cuda_tiling.py allows for the other models, and the automatic choice must tile a polar model
whose untiled plan does not fit (engine.reserve_external).
"""

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def program():
    import torch

    skip_unless_cuda()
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
            assert e.geometry_tiled == bool(geometry)  # per tile when asked, as other models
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


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_checkpointing_a_polar_model_gives_the_plain_results(program, precision):
    from turbomace import load

    tm = load(program, radial="exact", precision=precision, device="cuda")
    tm.engine.auto_checkpoint = 0
    tol = 1e-13 if precision == "fp64" else 1e-5
    ats = _structures()
    for batch in [[a] for a in ats] + [ats]:
        plain = tm.compute(batch, forces=True, stress=True)
        assert not tm.engine.checkpoint_active
        plain_bytes = tm.engine.memory_report()["node_arena_used"]

        tm.engine.checkpointing = True  # replay the middle layers' internals before their backward
        ck = tm.compute(batch, forces=True, stress=True)
        assert tm.engine.checkpoint_active
        assert tm.engine.memory_report()["node_arena_used"] <= plain_bytes
        for k in ("energy", "forces", "stress"):
            ref = np.asarray(plain[k])
            assert np.allclose(ck[k], ref, rtol=0, atol=tol * max(1.0, np.nanmax(np.abs(ref))), equal_nan=True), k
        tm.engine.checkpointing = False

        tm.engine.auto_checkpoint = 1  # what an untiled call that does not fit does (W1), polar models too now
        auto = tm.compute(batch, forces=True, stress=True)
        assert tm.engine.checkpoint_active
        for k in ("energy", "forces", "stress"):
            assert np.array_equal(auto[k], ck[k], equal_nan=True), k
        tm.engine.auto_checkpoint = 0
        again = tm.compute(batch, forces=True, stress=True)
        assert not tm.engine.checkpoint_active
        for k in ("energy", "forces", "stress"):
            assert np.array_equal(again[k], plain[k], equal_nan=True), k

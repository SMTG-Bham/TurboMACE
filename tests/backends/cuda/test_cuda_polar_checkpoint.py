"""Layer checkpointing (#24) for polar models on CUDA (#427, step 1).

A checkpointed call replays a middle layer's ops before its backward; the polar ops are pure functions of their
inputs and of the call's cached k-space geometry, so forced checkpointing gives the plain results (to the rounding
tests/backends/cuda/test_cuda_memory.py allows for the other models), automatic checkpointing gives the forced
results bit for bit, and the node arena does not grow. Three interaction layers leave two middle layers to replay.
The structures are those of tests/parity/test_polar.py: a crystal (k-space), an open molecule (real space), a slab
(dipole correction), a larger crystal and a cell too small for any k-vector, each with its own charge, spin and
field, alone and as one batch.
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


def test_polar_models_still_reject_tiling(program):
    from turbomace import load

    tm = load(program, radial="exact", device="cuda")
    tm.engine.tile_rows = 4
    with pytest.raises(ValueError, match="without halo or owned rows"):
        tm.compute(_structures()[0], forces=True)

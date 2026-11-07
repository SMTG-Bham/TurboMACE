"""Path-integral runs on CUDA (#58, #59, #60): the same trajectories as the CPU engine, restarts and biases."""

import numpy as np
import pytest
import torch

from turbomace.pimd import PILE, DistanceRestraint, pimd

pytestmark = pytest.mark.cuda
torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="module")
def synthetic():
    pytest.importorskip("mace")
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _walkers():
    from ase.build import molecule

    from turbomace._testing import bulk_structures

    mol = molecule("CH3OH")
    return [bulk_structures(16, 1, (1, 6, 8), seed=2)[0], mol]


def test_cuda_follows_the_cpu_engine(synthetic, tmp_path):
    """fp64 CUDA and CPU runs (periodic crystal and molecule, P = 4, a centroid restraint) agree step by step, and a
    CUDA restart continues the CUDA run."""
    from turbomace import load

    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=50.0), bias=DistanceRestraint(0, 1, 1.5, 2.0))
    cpu = pimd(_walkers(), load(synthetic), **kw)
    gpu = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        scale = max(1.0, float(np.abs(a.log["potential"]).max()))
        np.testing.assert_allclose(b.log["potential"], a.log["potential"], rtol=0, atol=1e-9 * scale)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-7)
    model = load(synthetic, device="cuda")
    pimd(_walkers(), model, checkpoint_dir=tmp_path, **dict(kw, steps=10))
    again = pimd(_walkers(), model, checkpoint_dir=tmp_path, **kw)
    for a, b in zip(gpu, again):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-10)


def test_cuda_fp32_runs_and_stays_close(synthetic):
    from turbomace import load

    kw = dict(beads=8, temperature=300.0, timestep=0.25, steps=20, seed=2, log_interval=10)
    f64 = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    f32 = pimd(_walkers(), load(synthetic, device="cuda", precision="fp32"), **kw)
    for a, b in zip(f64, f32):
        assert np.isfinite(b.beads).all()
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-4)

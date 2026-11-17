"""NpT molecular dynamics (#41): isotropic stochastic cell rescaling (Bernetti and Bussi 2020) in turbomace.md.

The multi-GPU path is compared with this one in tests/domain_decomposition/test_md_relax_domains.py."""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def model():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.model import TurboMACE

    return TurboMACE(export_model(make_model()), device="cuda", precision="fp64")


@pytest.mark.parametrize("anisotropic", [False, True], ids=["isotropic", "anisotropic"])
def test_npt_moves_the_cell_and_does_not_depend_on_batching(model, anisotropic):
    """Isotropic CRescale scales the input cell; the anisotropic one changes its shape without rotating it (the
    deformation C0^-1 C is symmetric to second order in the steps). A structure ends with the same cell alone and in a
    batch (hash noise)."""
    from support.helpers import sample_structures
    from turbomace.md import NPT, Bussi, CRescale, MD

    a, b = sample_structures()[0] * (2, 2, 2), sample_structures()[0] * (3, 2, 2)
    kw = dict(ensemble=NPT(Bussi(), CRescale(pressure=1.0, compressibility=0.05, tau=50.0, anisotropic=anisotropic)),
              temperature=500.0, steps=40, timestep=1.0, seed=7, noise="hash", log_interval=10)
    alone = MD._run_with_options([a], model, **kw)[0]
    both = MD._run_with_options([a, b], model, **kw)
    assert not alone.failed
    np.testing.assert_allclose(alone.atoms.cell.array, both[0].atoms.cell.array, rtol=0, atol=1e-10)
    if anisotropic:
        f = np.linalg.solve(a.cell.array, alone.atoms.cell.array)
        assert np.abs(f - f.T).max() < 1e-6, f
        iso = f / np.cbrt(np.linalg.det(f))
        assert np.abs(iso - np.eye(3)).max() > 1e-5  # not just a uniform scaling
    else:
        assert not both[0].failed
        assert abs(alone.log["volume"][-1] / alone.log["volume"][0] - 1) > 1e-4  # the cell moved
        assert np.abs(alone.atoms.positions - both[0].atoms.positions).max() < 1e-10
        assert np.allclose(alone.atoms.cell.array, a.cell.array * (alone.log["volume"][-1] / a.get_volume()) ** (1 / 3))


@pytest.mark.slow
@pytest.mark.parametrize("barostat", ["isotropic", "anisotropic"])
def test_npt_mean_pressure_on_a_real_model(barostat):
    """MACE-OMAT-0 medium on SrTiO3 (TM_OMAT_TMACE): the mean pressure over independent seeds is the target."""
    path = os.environ.get("TM_OMAT_TMACE", "")
    if not os.path.isfile(path):
        pytest.skip("set TM_OMAT_TMACE to the MACE-OMAT-0 medium .tmace")
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bench"))
    from memory_breakdown import perovskite
    from turbomace import load
    from turbomace.md import NPT, Bussi, CRescale, MD

    tm = load(path, device="cuda", precision="fp64")
    at = perovskite(1) * (3, 3, 3)
    means = []
    for seed in range(4):
        ens = NPT(Bussi(), CRescale(pressure=2.0, compressibility=0.006, tau=300.0,
                                    anisotropic=barostat == "anisotropic"))
        r = MD(tm, ensemble=ens, timestep=2.0, log_interval=5, seed=40 + seed, noise="hash").run(at, temperature=300, steps=6000)
        means.append(r.log["pressure"][len(r.log) // 5:].mean())
    m = np.array(means)
    err = m.std(ddof=1) / np.sqrt(len(m))
    assert abs(m.mean() - 2.0) < 4 * err + 0.1, (m, err)

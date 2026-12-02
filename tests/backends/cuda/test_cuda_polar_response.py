"""Field response of polar models on CUDA (#545): Born effective charges, polarisability and polarisation from
``compute(..., response=True)`` and the ASE ``FieldContributionCalculator`` follow the CPU engine. The CPU path is
checked against mace-torch's autograd in ``tests/parity/test_polar_response.py``; both engines take the same central
differences in the field, so in fp64 they agree to the rounding of the differenced energies and forces."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.polar_cases import oracle_skip, structures, with_inputs

pytestmark = [pytest.mark.cuda, requires_cuda]
_SKIP = oracle_skip()


@pytest.fixture(scope="module")
def engines():
    if _SKIP:
        pytest.skip(_SKIP)
    import torch

    from turbomace import load
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    prog = export_model(make_polar_model())
    return load(prog, radial="exact"), load(prog, radial="exact", device="cuda")


def _cases():
    s = with_inputs(structures(), index=2)  # neutral, with a field
    return [s[0], s[1], s[3]]  # a crystal, an open molecule and a larger crystal


@pytest.mark.parametrize("batched", [False, True])
def test_cuda_response_follows_the_cpu_engine(engines, batched):
    from turbomace.response import compute_with_response

    cpu, gpu = engines
    cases = _cases()
    groups = [cases] if batched else [[a] for a in cases]
    for group in groups:
        for step in (None, 2e-5):  # the default step and the small one of the mace-torch comparison
            if step is None:
                ref, out = cpu.compute(group, response=True), gpu.compute(group, response=True)
            else:
                ref = compute_with_response(cpu, group, len(group) == 1, step=step)
                out = compute_with_response(gpu, group, len(group) == 1, step=step)
            # a central difference divides the force rounding by 2 * step: scale the tolerance with it
            h = step or 1e-3
            for key in ("becs", "polarizability"):
                scale = max(1.0, np.abs(ref[key]).max())
                assert np.abs(out[key] - ref[key]).max() <= 1e-9 / h * scale, key
            pol = np.asarray(ref["polarization"])
            assert np.array_equal(np.isnan(pol), np.isnan(np.asarray(out["polarization"])))
            np.testing.assert_allclose(np.asarray(out["polarization"])[~np.isnan(pol)], pol[~np.isnan(pol)],
                                       rtol=1e-10, atol=1e-12)
            for key in ("energy", "forces", "dipole"):
                np.testing.assert_allclose(out[key], ref[key], rtol=1e-10, atol=1e-10)


def test_cuda_field_contribution_follows_the_cpu_engine(engines):
    from turbomace.ase import FieldContributionCalculator

    cpu, gpu = engines
    at = _cases()[0]
    results = []
    for tm in (cpu, gpu):
        a = at.copy()
        a.info.update(at.info)
        a.calc = FieldContributionCalculator(tm)
        results.append((a.get_potential_energy(), a.get_forces(), a.get_stress()))
    for x, y in zip(*results):
        np.testing.assert_allclose(y, x, rtol=1e-10, atol=1e-10)

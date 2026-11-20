"""The sum seen by each driver equals separate evaluations at its final geometry."""

import numpy as np
import pytest

from support.helpers import sample_structures
from turbomace import SumModel, load
from turbomace.md import MD, NVE
from turbomace.relax import FIRE, ExpCell, Relaxation


def _check_drivers(device, program):
    first, second = (load(program, device=device, radial=radial) for radial in ("exact", "spline"))
    model = SumModel(first, second, first)
    structures = sample_structures()[:2]
    got = model.compute(iter(structures), node_energy=True)
    a, b = (term.compute(structures, node_energy=True) for term in (first, second))
    for key in ("energy", "forces", "stress", "node_energy"):
        np.testing.assert_allclose(got[key], 2*a[key] + b[key], atol=1e-10)
    for run in (MD(model, ensemble=NVE(), timestep=0.2, skin=0.4).run(structures, steps=12),
                Relaxation(model, optimizer=FIRE(), cell=ExpCell()).run(structures, steps=3, fmax=1e-12)):
        for result in run:
            assert not result.failed
            ref = model.compute(result.atoms)
            np.testing.assert_allclose(result.energy, ref["energy"], atol=1e-8)
            np.testing.assert_allclose(result.atoms.get_forces(), ref["forces"], atol=1e-8)
    with pytest.raises(NotImplementedError, match="domains="):
        MD(model, domains="auto")
    from turbomace.domain_decomposition import DomainSystem
    with pytest.raises(NotImplementedError, match="domain decomposition"):
        DomainSystem(model, None, None)


def test_sum_cpu(variant_cases):
    _check_drivers("cpu", variant_cases()[0][0])


@pytest.mark.cuda
def test_sum_cuda(variant_cases, cuda_device):
    _check_drivers("cuda:0", variant_cases()[0][0])

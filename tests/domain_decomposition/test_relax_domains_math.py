"""Distributed log-strain operations against the driver's original single-system equations."""

import math

import numpy as np
import pytest
import torch

from turbomace.relax import ExpCell, FrechetCell
from turbomace.relax.cell import MAX_LOG_STRAIN, VOLUME_RANGE, cell_gradient, expm


@pytest.mark.parametrize("filt", [
    ExpCell(mask=[True, False, True, True, False, True]), ExpCell(constant_volume=True),
    FrechetCell(pressure=-0.01, cell_factor=0.75), FrechetCell(cell_factor=5.0, hydrostatic_strain=True),
])
def test_distributed_filter_operations_preserve_single_system_equations(filt):
    rng = np.random.default_rng(19)
    tensor = lambda x: torch.tensor(x, dtype=torch.float64)
    counts = tensor([12.0])
    scale = float(filt.row_scale(counts)[0])
    x = filt.project(tensor(rng.normal(scale=0.1, size=(3, 3)))) * scale
    log_f = x / scale
    deformation = expm(log_f[None])[0]
    torch.testing.assert_close(filt.deformation(x[None], counts)[0], deformation, rtol=0, atol=0)
    cell = tensor([[5.0, 0.3, 0.0], [0.0, 6.0, 0.2], [0.0, 0.0, 7.0]]) @ deformation.T
    # The distributed path deliberately keeps its host NumPy determinant, including its rounding.
    volume = abs(float(np.linalg.det(cell.numpy())))
    stress = tensor(rng.normal(scale=0.002, size=(3, 3)))
    virial = stress * volume
    expected = filt.project(-cell_gradient(log_f[None], deformation[None], virial[None],
                                           tensor([volume]), filt.pressure)[0] / scale)
    got, f_def = filt._cell_forces(x[None], counts, virial[None], tensor([volume]))
    torch.testing.assert_close(got[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(f_def[0], deformation, rtol=0, atol=0)
    dx = tensor(rng.normal(scale=3.0, size=(3, 3))) * scale
    old_step = x + filt.project(dx)
    limit = MAX_LOG_STRAIN * scale
    old_step = filt.project(torch.maximum(torch.minimum(old_step, torch.full_like(old_step, limit)),
                                         torch.full_like(old_step, -limit)))
    new_step = filt._project_step(x[None], dx[None], filt.row_scale(counts).view(-1, 1, 1))[0]
    torch.testing.assert_close(new_step, old_step, rtol=0, atol=0)


def test_distributed_column_sums_are_reduced_over_the_ranks():
    from turbomace.domain_decomposition.relax import DistLayout

    class TwoEqualRanks:
        def allreduce(self, x, op="sum"):
            assert x.is_contiguous()  # the transports take one block of memory
            x.mul_(2)

    index = torch.zeros(7, dtype=torch.int64)
    lay = DistLayout(index, 1, torch.arange(7), 7, comm=TwoEqualRanks())
    values = torch.tensor(np.random.default_rng(5).normal(size=(3, 7)))
    torch.testing.assert_close(lay.scols(values), 2 * values.sum(1, keepdim=True), rtol=0, atol=1e-15)


@pytest.mark.parametrize("boundary", VOLUME_RANGE)
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_distributed_volume_boundary_decision_is_unchanged(boundary, direction):
    filt = FrechetCell(cell_factor=0.75)
    counts = torch.tensor([12.0], dtype=torch.float64)
    scale = float(filt.row_scale(counts)[0])
    trace = math.log(boundary)
    if direction:
        trace = np.nextafter(trace, math.inf if direction > 0 else -math.inf)
    x = torch.zeros((3, 3), dtype=torch.float64)
    dx = x.clone()
    dx[0, 0] = trace * scale
    old = x + filt.project(dx)
    lim = MAX_LOG_STRAIN * scale
    old = filt.project(old.clamp(-lim, lim))
    got = filt._project_step(x[None], dx[None], filt.row_scale(counts).view(-1, 1, 1))[0]
    old_ratio = math.exp(float(torch.diagonal(old / scale).sum()))
    ratio = math.exp(float(torch.diagonal(got / scale).sum()))
    assert ratio == old_ratio
    assert (VOLUME_RANGE[0] <= ratio <= VOLUME_RANGE[1]) == (VOLUME_RANGE[0] <= old_ratio <= VOLUME_RANGE[1])

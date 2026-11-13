import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.torch_op import energy


class _QuadraticModel:
    """Analytic engine stand-in: E_s = sum_{i in s} |r_i|^2 / 2."""

    def compute_torch(self, positions, species, system, sender, receiver, shifts,
                      n_systems, version, *, forces, virial):
        assert forces and not virial
        energies = positions.new_zeros(n_systems).index_add(
            0, system.long(), positions.square().sum(dim=-1) / 2)
        return {"energy": energies, "forces": -positions}


def _quadratic_energy(positions):
    indices = torch.empty(0, dtype=torch.int32)
    return energy(
        _QuadraticModel(), positions, torch.zeros(3, dtype=torch.int32),
        torch.tensor([0, 1, 0], dtype=torch.int32), indices, indices,
        torch.empty((0, 3), dtype=torch.float64), 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_energy_op_first_order_vjp(dtype, nonlinear):
    positions = torch.tensor([[0.2, -0.4, 0.7], [1.1, 0.3, -0.2], [-0.6, 0.8, 0.5]],
                             dtype=dtype, requires_grad=True)
    energies = _quadratic_energy(positions)
    node_energy = positions.detach().square().sum(dim=-1) / 2
    expected_energy = torch.stack((node_energy[0] + node_energy[2], node_energy[1]))
    torch.testing.assert_close(energies, expected_energy)
    if nonlinear:
        loss = energies.square().sum()
        weights = 2 * expected_energy
    else:
        weights = torch.tensor([2.0, -0.5], dtype=dtype)
        loss = (energies * weights).sum()
    gradient, = torch.autograd.grad(loss, positions)
    torch.testing.assert_close(gradient, positions.detach() * weights[[0, 1, 0], None])
    assert gradient.dtype == dtype


@pytest.mark.parametrize("api", ["grad", "backward", "hessian", "jacobian", "hvp"])
def test_energy_op_rejects_higher_derivatives(api):
    positions = torch.tensor([[0.2, -0.4, 0.7], [1.1, 0.3, -0.2], [-0.6, 0.8, 0.5]],
                             dtype=torch.float64, requires_grad=True)
    # This function has identity Hessian. In particular, hessian(strict=False)
    # must not silently return zeros when the engine's forces are disconnected.
    def total_energy(p):
        return _quadratic_energy(p).sum()

    with pytest.raises(RuntimeError, match="only first-order derivatives"):
        if api == "grad":
            torch.autograd.grad(total_energy(positions), positions, create_graph=True)
        elif api == "backward":
            total_energy(positions).backward(create_graph=True)
        elif api == "hessian":
            torch.autograd.functional.hessian(total_energy, positions, strict=False)
        elif api == "jacobian":
            torch.autograd.functional.jacobian(total_energy, positions, create_graph=True)
        else:
            torch.autograd.functional.hvp(total_energy, positions, torch.ones_like(positions))


def test_energy_op_gradcheck():
    tm = load(export_model(make_model()), radial="exact")
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    assert torch.autograd.gradcheck(lambda p: energy(tm, p, *args), (pos,), eps=1e-6, atol=1e-6)


@pytest.fixture(scope="module")
def validation_model():
    return load(export_model(make_model()), radial="exact")


@pytest.mark.parametrize("count,error", [
    (1.5, TypeError), (True, ValueError), (torch.tensor(1), TypeError),
])
def test_energy_op_preserves_system_count_validation(validation_model, count, error):
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    with pytest.raises(error, match="n_systems"):
        energy(validation_model, torch.zeros((1, 3), dtype=torch.float64), indices, indices,
               edges, edges, torch.empty((0, 3), dtype=torch.float64), count)


@pytest.mark.parametrize("name", ["shifts", "cells", "total_charges"])
def test_fixed_input_gradients_fail_before_evaluation(name):
    class Trap:
        def compute_torch(self, *args, **kwargs):
            pytest.fail("unsupported gradient reached engine evaluation")
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    shifts = torch.empty((0, 3), dtype=torch.float64, requires_grad=name == "shifts")
    metadata = {} if name == "shifts" else {name: torch.ones(1, dtype=torch.float64, requires_grad=True)}
    with pytest.raises(ValueError, match=name):
        energy(Trap(), torch.zeros((1, 3), dtype=torch.float64, requires_grad=True),
               indices, indices, edges, edges, shifts, 1, **metadata)


@pytest.mark.parametrize("version", [True, 1.5, torch.tensor(1)])
def test_energy_preserves_resident_version_validation(version):
    class Checked(_QuadraticModel):
        def compute_torch(self, *args, **kwargs):
            from turbomace._hip_torch import integer
            integer(args[7], "version", nonnegative=False)
            return super().compute_torch(*args, **kwargs)
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    with pytest.raises(TypeError, match="version"):
        energy(Checked(), torch.zeros((1, 3), dtype=torch.float64), indices, indices,
               edges, edges, torch.empty((0, 3), dtype=torch.float64), 1, version)


def test_engine_weights_are_not_autograd_inputs():
    class FixedWeight(_QuadraticModel):
        weight = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        def compute_torch(self, *args, **kwargs):
            return {key: value*self.weight for key, value in super().compute_torch(*args, **kwargs).items()}
    model = FixedWeight()
    positions = torch.ones((1, 3), dtype=torch.float64, requires_grad=True)
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    loss = energy(model, positions, indices, indices, edges, edges,
                  torch.empty((0, 3), dtype=torch.float64), 1).sum()
    # Exported model weights are fixed, not Tensor arguments of _Energy.apply.
    # Asking Torch to differentiate an engine-only weight must not return a
    # fabricated zero gradient or silently train the loaded model.
    with pytest.raises(RuntimeError, match="not.*used"):
        torch.autograd.grad(loss, model.weight)

import types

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


@pytest.mark.parametrize("dtype,nonlinear", [(torch.float32, True), (torch.float64, False)],
                         ids=["float32-nonlinear", "float64-linear"])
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


@pytest.mark.parametrize("api", ["grad", "hessian"])
def test_energy_op_rejects_higher_derivatives(api):
    positions = torch.tensor([[0.2, -0.4, 0.7], [1.1, 0.3, -0.2], [-0.6, 0.8, 0.5]],
                             dtype=torch.float64, requires_grad=True)
    # This function has identity Hessian. In particular, hessian(strict=False)
    # must not silently return zeros when the engine's forces are disconnected.
    def total_energy(p):
        return _quadratic_energy(p).sum()

    with pytest.raises(RuntimeError, match="only first-order derivatives.*training.TrainableProgram"):
        if api == "grad":
            torch.autograd.grad(total_energy(positions), positions, create_graph=True)
        else:
            torch.autograd.functional.hessian(total_energy, positions, strict=False)


@pytest.fixture(scope="module")
def exact_model():
    return load(export_model(make_model()), radial="exact")


def test_energy_op_gradcheck(exact_model):
    tm = exact_model
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    assert torch.autograd.gradcheck(lambda p: energy(tm, p, *args), (pos,), eps=1e-6, atol=1e-6)


def _op_args(tm, structures):
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    return g, t(g.positions, torch.float64), (t(g.species, torch.int32), t(g.system, torch.int32),
                                              t(g.sender, torch.int32), t(g.receiver, torch.int32),
                                              t(g.shifts, torch.float64), g.n_systems)


def test_energy_op_second_derivatives_come_from_the_training_path(exact_model):
    """``create_graph=True`` on a CPU float64 ``radial="exact"`` model: the first derivative is still the engine's
    forces, and the second derivatives (Hessian-vector products of a weighted energy, gradgradcheck, an outer loss on
    the forces) are those of ``TrainableProgram`` and of central differences of the engine's forces."""
    from turbomace.training import TrainableProgram

    tm = exact_model
    g, pos0, args = _op_args(tm, sample_structures())
    gen = torch.Generator().manual_seed(4)
    w = torch.randn(g.n_systems, generator=gen, dtype=torch.float64)
    v = torch.randn(pos0.shape, generator=gen, dtype=torch.float64)

    pos = pos0.clone().requires_grad_(True)
    grad, = torch.autograd.grad((w * energy(tm, pos, *args)).sum(), pos, create_graph=True)
    assert grad.requires_grad
    forces = tm.compute_graph(g)["forces"]
    sys_idx = torch.as_tensor(g.system).long()
    np.testing.assert_allclose(grad.detach().numpy(), -forces * w[sys_idx].unsqueeze(-1).numpy(), rtol=0, atol=1e-9)
    hv, = torch.autograd.grad((grad * v).sum(), pos)

    net = TrainableProgram(tm.program)
    pos_t = pos0.clone().requires_grad_(True)
    grad_t, = torch.autograd.grad((w * net(pos_t, args[0], args[1], args[2], args[3], args[4], args[5])).sum(),
                                  pos_t, create_graph=True)
    hv_t, = torch.autograd.grad((grad_t * v).sum(), pos_t)
    assert float((hv - hv_t).abs().max()) < 1e-9 * max(1.0, float(hv_t.abs().max()))

    h = 1e-5  # central difference of the engine's own first derivative

    def engine_grad(p):
        p = p.clone().requires_grad_(True)
        return torch.autograd.grad((w * energy(tm, p, *args)).sum(), p)[0]

    fd = (engine_grad(pos0 + h * v) - engine_grad(pos0 - h * v)) / (2 * h)
    assert float((hv - fd).abs().max()) < 1e-6 * max(1.0, float(fd.abs().max()))

    # an outer loss on the first derivative reaches the positions; the op's own weights get no graph
    pos = pos0.clone().requires_grad_(True)
    g1, = torch.autograd.grad(energy(tm, pos, *args).sum(), pos, create_graph=True)
    (g1 ** 2).sum().backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all() and float(pos.grad.abs().max()) > 0
    assert not any(p.requires_grad for p in tm._trainable_program.parameters())

    small = sample_structures()[:1]
    g1_, p1, a1 = _op_args(tm, small)
    assert torch.autograd.functional.hessian(lambda p: energy(tm, p, *a1).sum(), p1, strict=True).shape == (
        *p1.shape, *p1.shape)


def test_energy_op_second_derivatives_hessian_matches_finite_differences(exact_model):
    tm = exact_model
    _, p1, a1 = _op_args(tm, sample_structures()[:1])
    e = lambda p: energy(tm, p, *a1).sum()  # noqa: E731
    hess = torch.autograd.functional.hessian(e, p1).reshape(p1.numel(), p1.numel())
    assert torch.allclose(hess, hess.T, atol=1e-8)
    h = 1e-5
    flat = p1.reshape(-1)
    for k in (0, flat.numel() // 2, flat.numel() - 1):
        d = torch.zeros_like(flat)
        d[k] = h
        pp = (flat + d).reshape(p1.shape).clone().requires_grad_(True)
        pm = (flat - d).reshape(p1.shape).clone().requires_grad_(True)
        fd = (torch.autograd.grad(e(pp), pp)[0] - torch.autograd.grad(e(pm), pm)[0]).reshape(-1) / (2 * h)
        assert float((hess[k] - fd).abs().max()) < 1e-6 * max(1.0, float(fd.abs().max()))


def test_energy_op_second_derivatives_refused_where_the_training_path_differs(exact_model):
    """The default spline radial keeps the ``RuntimeError`` (its second derivatives would not belong to the engine's
    function); so do float32 models and positions, dispersion models and programs with polar ops (the eligibility
    check, which decides before any evaluation)."""
    from turbomace.torch_op import _second_order_unavailable as unavailable

    program = export_model(make_model())
    spline = load(program)  # default spline radial
    _, pos, args = _op_args(spline, sample_structures()[:1])
    pos = pos.requires_grad_(True)
    with pytest.raises(RuntimeError, match=r"first-order.*radial='exact'.*TrainableProgram"):
        torch.autograd.grad(energy(spline, pos, *args).sum(), pos, create_graph=True)
    assert unavailable(exact_model, pos) == ""
    assert "float64" in unavailable(exact_model, pos.detach().float())
    assert "float64" in unavailable(types.SimpleNamespace(**{**vars(exact_model), "precision": "fp32"}), pos)
    assert "dispersion" in unavailable(types.SimpleNamespace(**{**vars(exact_model), "dispersion": object()}), pos)
    assert "CPU" in unavailable(types.SimpleNamespace(**{**vars(exact_model), "device": "cuda:0"}), pos)
    polar = types.SimpleNamespace(**{**vars(exact_model), "program": types.SimpleNamespace(
        ops=list(exact_model.program.ops) + [types.SimpleNamespace(op="lr_energy")])})
    assert "polar" in unavailable(polar, pos)


def test_energy_op_never_runs_the_training_path(exact_model, monkeypatch):
    """The op's forward and backward are the engine's: the torch reference executor (the training path, #516) is
    not reached."""
    from turbomace.reference.executor import ReferenceExecutor

    def trap(*args, **kwargs):
        pytest.fail("torch_op.energy reached the reference executor")

    monkeypatch.setattr(ReferenceExecutor, "__init__", trap)
    tm = exact_model
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    e = energy(tm, pos, t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
               t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    e.sum().backward()
    np.testing.assert_allclose(-pos.grad.numpy(), tm.compute_graph(g)["forces"], rtol=0, atol=1e-12)


def test_energy_op_preserves_system_count_validation(exact_model):
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    with pytest.raises(TypeError, match="n_systems"):
        energy(exact_model, torch.zeros((1, 3), dtype=torch.float64), indices, indices,
               edges, edges, torch.empty((0, 3), dtype=torch.float64), 1.5)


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


def test_energy_preserves_resident_version_validation():
    class Checked(_QuadraticModel):
        def compute_torch(self, *args, **kwargs):
            from turbomace._hip_torch import integer
            integer(args[7], "version", nonnegative=False)
            return super().compute_torch(*args, **kwargs)
    indices = torch.zeros(1, dtype=torch.int32)
    edges = torch.empty(0, dtype=torch.int32)
    with pytest.raises(TypeError, match="version"):
        energy(Checked(), torch.zeros((1, 3), dtype=torch.float64), indices, indices,
               edges, edges, torch.empty((0, 3), dtype=torch.float64), 1, 1.5)


"""Second derivatives through ``torch_op.energy`` on CUDA (#516): a float64 ``radial="exact"`` CUDA model serves
``create_graph=True`` from the training path on its own device. The first derivative stays the engine's forces; the
Hessian-vector products and Hessians are those of the CPU path; other CUDA models still refuse."""

import numpy as np
import pytest
import torch

from support.devices import requires_cuda
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.torch_op import energy

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module")
def program():
    torch.set_default_dtype(torch.float64)
    return export_model(make_model())


def _op_args(tm, structures, device):
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return g, t(g.positions, torch.float64), (t(g.species, torch.int32), t(g.system, torch.int32),
                                              t(g.sender, torch.int32), t(g.receiver, torch.int32),
                                              t(np.asarray(g.shifts).reshape(-1, 3), torch.float64), g.n_systems)


def test_cuda_second_derivatives_follow_the_cpu_training_path(program):
    cpu = load(program, radial="exact")
    gpu = load(program, radial="exact", device="cuda")
    structures = sample_structures()
    g, pos_c, args_c = _op_args(cpu, structures, "cpu")
    _, pos_g, args_g = _op_args(gpu, structures, "cuda")
    gen = torch.Generator().manual_seed(5)
    w = torch.randn(g.n_systems, generator=gen, dtype=torch.float64)
    v = torch.randn(pos_c.shape, generator=gen, dtype=torch.float64)

    out = {}
    for name, tm, pos0, args in (("cpu", cpu, pos_c, args_c), ("cuda", gpu, pos_g, args_g)):
        pos = pos0.clone().requires_grad_(True)
        grad, = torch.autograd.grad((w.to(pos.device) * energy(tm, pos, *args)).sum(), pos, create_graph=True)
        assert grad.requires_grad and grad.device == pos.device
        hv, = torch.autograd.grad((grad * v.to(pos.device)).sum(), pos)
        out[name] = grad.detach().cpu(), hv.cpu()
    # the first derivative is each engine's own forces; the second derivative is the training path on each device
    forces = torch.as_tensor(gpu.compute_graph(g)["forces"])
    sys_idx = torch.as_tensor(g.system).long()
    np.testing.assert_allclose(out["cuda"][0].numpy(), (-forces * w[sys_idx].unsqueeze(-1)).numpy(), rtol=0, atol=1e-9)
    scale = max(1.0, float(out["cpu"][1].abs().max()))
    assert float((out["cuda"][1] - out["cpu"][1]).abs().max()) < 1e-9 * scale
    assert next(gpu._trainable_program.parameters()).is_cuda
    assert not any(p.requires_grad for p in gpu._trainable_program.parameters())

    _, p1, a1 = _op_args(gpu, structures[:1], "cuda")
    _, q1, b1 = _op_args(cpu, structures[:1], "cpu")
    h_gpu = torch.autograd.functional.hessian(lambda p: energy(gpu, p, *a1).sum(), p1, strict=True)
    h_cpu = torch.autograd.functional.hessian(lambda p: energy(cpu, p, *b1).sum(), q1, strict=True)
    assert h_gpu.is_cuda
    assert float((h_gpu.cpu() - h_cpu).abs().max()) < 1e-9 * max(1.0, float(h_cpu.abs().max()))


@pytest.mark.parametrize("kind", ["spline", "fp32", "cpu-positions"])
def test_cuda_second_derivatives_refused_where_the_training_path_differs(program, kind):
    if kind == "spline":
        tm, device, dtype = load(program, device="cuda"), "cuda", torch.float64
    elif kind == "fp32":
        tm, device, dtype = load(program, radial="exact", device="cuda", precision="fp32"), "cuda", torch.float64
    else:  # positions on another device than the model
        tm, device, dtype = load(program, radial="exact", device="cuda"), "cpu", torch.float64
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    pos = t(g.positions, dtype).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(np.asarray(g.shifts).reshape(-1, 3), dtype), g.n_systems)
    if kind == "cpu-positions":  # the first-order op already refuses positions on another device
        with pytest.raises(ValueError, match="positions must be on cuda"):
            energy(tm, pos, *args)
        return
    e = energy(tm, pos, *args)
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(e.sum(), pos, create_graph=True)

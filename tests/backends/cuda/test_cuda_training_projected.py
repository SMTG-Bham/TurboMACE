"""The projected training contraction on CUDA (#799): energies, forces, weight gradients of a force loss and a
position Hessian-vector product agree with the reference contraction on the CPU in float64 (fp64 to rounding, fp32
to single precision), and the cached plans follow the device and dtype."""

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def _run(net, args):
    pos = args[0].detach().requires_grad_(True)
    e = net(pos, *args[1:])
    g, = torch.autograd.grad(e.sum(), pos, create_graph=True)
    loss = (e ** 2).sum() + (g ** 2).sum()
    gw = torch.autograd.grad(loss, list(net.weights.values()), retain_graph=True, allow_unused=True)
    v = torch.linspace(-1.0, 1.0, pos.numel(), dtype=pos.dtype, device=pos.device).reshape(pos.shape)
    hv, = torch.autograd.grad((g * v).sum(), pos)
    return [e.detach().double().cpu(), g.detach().double().cpu(), hv.double().cpu()] + \
        [x.double().cpu() for x in gw if x is not None]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("variant", ["residual", "corr4", "per_layer_corr", "agnostic"])
def test_cuda_projected_matches_cpu_reference(variant, dtype):
    program = variant_export(variant)
    tm = load(program, radial="exact")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    t = lambda a, dt=None, dev="cpu": torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
    cpu = (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
           t(g.shifts, torch.float64), g.n_systems)
    cuda = (t(g.positions, dtype, "cuda"), t(g.species, None, "cuda"), t(g.system, None, "cuda"),
            t(g.sender, None, "cuda"), t(g.receiver, None, "cuda"), t(g.shifts, dtype, "cuda"), g.n_systems)
    ref = _run(TrainableProgram(program, contraction="reference"), cpu)
    net = TrainableProgram(program).to("cuda", dtype)
    new = _run(net, cuda)
    tol = 1e-10 if dtype == torch.float64 else 3e-3
    assert len(ref) == len(new)
    for a, b in zip(ref, new):
        torch.testing.assert_close(b, a, rtol=tol, atol=tol * max(1.0, float(a.abs().max())))
    keys = [k for k in net._consts if k[1] == dtype]
    assert keys and all(k[0].type == "cuda" for k in keys)
    assert any(name.startswith("__projected_symcon/") for name in net._consts[keys[0]][0])

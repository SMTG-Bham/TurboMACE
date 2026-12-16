"""The training path on CUDA tensors: ``TrainableProgram`` moved with ``.to(device, dtype)`` gives the CPU float64
module's energies, forces, weight gradients through the forces and Hessian-vector products (float64 to rounding,
float32 to single precision), and refuses tensors on another device or dtype than its weights."""

import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]

CASES = {"residual": (dict(), {}), "nonlinear_mixed": (VARIANTS["nonlinear_mixed"], {}),
         "att": (VARIANTS["att"], {}), "density": (VARIANTS["density"], {}),
         "mixed_heads": (VARIANTS["bias_readout_multihead"], dict(heads="all"))}
TOL = {torch.float64: 1e-9, torch.float32: 3e-3}


def _loss(tp, args, features, w_sys, wf):
    pos = args[0].detach().requires_grad_(True)
    e, f = tp.energy_forces(pos, *args[1:], features=features)
    return pos, e, f, (w_sys * e).sum() + (wf * f).sum()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("name", list(CASES))
def test_cuda_training_path_matches_cpu_float64(name, dtype):
    kw, export_kw = CASES[name]
    program = export_model(make_model(**kw), **export_kw)
    tm = load(program, radial="exact")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    cpu_args = (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
                t(g.shifts, torch.float64), g.n_systems)
    features = {"head": ["b", "a", "c"]} if name == "mixed_heads" else None
    gen = torch.Generator().manual_seed(2)
    w_sys = torch.randn(g.n_systems, generator=gen, dtype=torch.float64)
    wf = torch.randn(cpu_args[0].shape, generator=gen, dtype=torch.float64)
    v = torch.randn(cpu_args[0].shape, generator=gen, dtype=torch.float64)

    ref = TrainableProgram(program)
    pos, e_ref, f_ref, loss_ref = _loss(ref, cpu_args, features, w_sys, wf)
    grads_ref = torch.autograd.grad(loss_ref, list(ref.weights.values()), retain_graph=True, allow_unused=True)
    hv_ref, = torch.autograd.grad((f_ref * v).sum(), pos)

    dev = torch.device("cuda")
    net = TrainableProgram(program).to(dev, dtype)
    to = lambda x: x.to(dev, dtype) if x.is_floating_point() else x.to(dev)  # noqa: E731
    args = tuple(to(a) if torch.is_tensor(a) else a for a in cpu_args)
    pos_d, e, f, loss = _loss(net, args, features, to(w_sys), to(wf))
    assert e.device.type == "cuda" and e.dtype == dtype
    tol = TOL[dtype]
    close = lambda a, b: float((a.detach().cpu().double() - b.detach()).abs().max()) <= tol * max(  # noqa: E731
        1.0, float(b.detach().abs().max()))
    assert close(e, e_ref) and close(f, f_ref)
    grads = torch.autograd.grad(loss, list(net.weights.values()), retain_graph=True, allow_unused=True)
    n_checked = 0
    for gd, gr in zip(grads, grads_ref):
        assert (gd is None) == (gr is None)
        if gr is not None:
            assert gd.device.type == "cuda" and close(gd, gr)
            n_checked += 1
    assert n_checked > len(net.weights) // 2
    hv, = torch.autograd.grad((f * to(v)).sum(), pos_d)
    assert close(hv, hv_ref)
    # the trained weights go back to a program from the GPU parameters
    assert set(net.to_program().tensors) == set(program.tensors)


def test_cuda_training_path_refusals():
    program = export_model(make_model())
    tm = load(program, radial="exact")
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    args = (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
            t(g.shifts, torch.float64), g.n_systems)
    net = TrainableProgram(program)
    dev_args = tuple(a.cuda() if torch.is_tensor(a) else a for a in args)
    with pytest.raises(ValueError, match="weights are on cpu"):
        net(*dev_args)
    with pytest.raises(TypeError, match="positions must be float32"):
        TrainableProgram(program).to("cuda", torch.float32)(*dev_args)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
def test_cuda_compact_element_rows_match_the_dense_module(dtype):
    """elements= on CUDA (#801): the energies, forces and the gradients of the selected rows equal the dense module's
    on the same device; an Adam step exports the same program."""
    program = export_model(make_model(**VARIANTS["bias_readout_multihead"]), heads="all")
    tm = load(program, radial="exact")
    g, _, _ = build_graph(sample_structures(zs=(1, 8)), tm.r_max, tm.species_of)
    dev = torch.device("cuda")
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(dev)  # noqa: E731
    args = (t(g.positions, dtype), t(g.species), t(g.system), t(g.sender), t(g.receiver), t(g.shifts, dtype),
            g.n_systems)
    features = {"head": ["b", "a", "c"]}
    out = {}
    for name, kw in (("dense", {}), ("compact", dict(elements=[1, 8]))):
        net = TrainableProgram(program, train_e0=True, **kw).to(dev, dtype)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        e, f = net.energy_forces(*args, features=features)
        ((e ** 2).sum() * 1e-2 + (f ** 2).sum()).backward()
        opt.step()
        out[name] = (e.detach(), f.detach(), net.to_program())
    tol = TOL[dtype]
    for a, b in zip(out["compact"][:2], out["dense"][:2]):
        assert float((a - b).abs().max()) <= tol * max(1.0, float(b.abs().max()))
    for tensor, value in out["compact"][2].tensors.items():
        ref = out["dense"][2].tensors[tensor]
        assert np.abs(value - ref).max() <= tol * max(1.0, np.abs(ref).max()), tensor


def test_cuda_readout_features_match_the_cpu():
    """turbomace.readout_fit's energies, forces and their readout derivatives on CUDA equal the CPU's (fp64)."""
    from support.model_cases import variant_export
    from turbomace.readout_fit import readout_features

    program = variant_export("nonlinear_mixed")
    structures = sample_structures()
    cpu = readout_features(program, structures, batch_size=2)
    gpu = readout_features(program, structures, batch_size=2, device="cuda")
    for name in ("energy", "forces", "phi", "jac"):
        a, b = getattr(cpu, name), getattr(gpu, name)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-11 * max(1.0, np.abs(a).max()), err_msg=name)

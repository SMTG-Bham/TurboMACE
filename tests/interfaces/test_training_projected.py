"""The symmetric contraction projected onto the weight basis for training (turbomace.reference.projected, #799)."""

import copy

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.reference.executor import ReferenceExecutor
from turbomace.reference.projected import ProjectedExecutor, conv_plan_bytes, symcon_plan_bytes
from turbomace.training import TrainableProgram

CASES = ["residual", "corr2_lmax2", "corr4", "hidden_l2", "per_layer_corr", "agnostic", "nonlinear_mixed",
         "density", "three_layers", "scalar_only", "att_mixed", "agnesi_zbl", "plain_first", "one_layer"]


def _args(program, structures):
    tm = load(program, radial="exact")
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    return (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
            t(g.shifts, torch.float64), g.n_systems)


def _step(net, args, features=None):
    e, f = net.energy_forces(*args, features=features)
    loss = (e ** 2).mean() + (f ** 2).mean()
    grads = torch.autograd.grad(loss, list(net.weights.values()))
    return e.detach(), f.detach(), grads


@pytest.mark.parametrize("variant", CASES)
def test_projected_training_equals_the_reference_contraction(variant):
    """Energies, forces and every weight gradient of a force loss agree with the reference contraction to
    rounding, for element-specific and agnostic weights, correlation orders 2-4, higher hidden irreps, per-layer
    correlation (padded monomials) and three layers; the plans are built once per device and dtype."""
    program = variant_export(variant)
    args = _args(program, sample_structures())
    ref = TrainableProgram(program, contraction="reference")
    new = TrainableProgram(program)
    assert new.contraction == "projected"
    e0, f0, g0 = _step(ref, args)
    e1, f1, g1 = _step(new, args)
    np.testing.assert_allclose(e1, e0, rtol=0, atol=1e-11 * max(1.0, float(e0.abs().max())))
    np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-11 * max(1.0, float(f0.abs().max())))
    for a, b in zip(g0, g1):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-10 * max(1.0, float(a.abs().max())))
    consts = new._consts[(torch.device("cpu"), torch.float64)]
    plans = [k for k in consts[0] if k.startswith("__projected_symcon/")]
    assert len(plans) == sum(len(op.attrs["blocks"]) for op in program.ops if op.op == "symcon")
    _step(new, args)
    assert sum(k.startswith("__projected_symcon/") for k in new._consts[(torch.device("cpu"), torch.float64)][0]) \
        == len(plans)
    assert symcon_plan_bytes(program) > 0 and conv_plan_bytes(program) > 0
    assert sum(k.startswith("__projected_conv/") for k in consts[0]) == sum(
        len(op.attrs["instructions"]) for op in program.ops if op.op == "conv")


def test_mixed_heads_and_float32():
    """A batch of two heads, and float32, agree with the reference contraction."""
    program = variant_export("bias_readout_multihead", heads="all")
    args = _args(program, sample_structures())
    feats = {"head": ["a", "b", "c"]}
    ref, new = TrainableProgram(program, contraction="reference"), TrainableProgram(program)
    e0, f0, g0 = _step(ref, args, feats)
    e1, f1, g1 = _step(new, args, feats)
    np.testing.assert_allclose(e1, e0, atol=1e-11 * float(e0.abs().max()))
    np.testing.assert_allclose(f1, f0, atol=1e-10 * max(1.0, float(f0.abs().max())))
    ref32 = TrainableProgram(variant_export("residual"), contraction="reference").float()
    new32 = TrainableProgram(variant_export("residual")).float()
    a32 = _args(variant_export("residual"), sample_structures())
    a32 = tuple(x.float() if torch.is_tensor(x) and x.is_floating_point() else x for x in a32)
    e0, f0, _ = _step(ref32, a32)
    e1, f1, _ = _step(new32, a32)
    np.testing.assert_allclose(e1, e0, rtol=2e-5, atol=1e-5)
    np.testing.assert_allclose(f1, f0, rtol=0, atol=2e-5 * max(1.0, float(f0.abs().max())))


def test_op_level_zeros_repeats_and_empty_inputs():
    """Directly on the op: inputs with exact zeros (their derivatives too), couplings split into repeated triples
    (summed in the plan), and zero atoms give the reference op's outputs and gradients."""
    program = copy.deepcopy(variant_export("corr2_lmax2"))
    op = next(o for o in program.ops if o.op == "symcon")
    # split every coupling into two equal halves: repeated (o, m, k) triples
    for b in range(len(op.attrs["blocks"])):
        ui, uv = op.params[f"uidx{b}"], op.params[f"uval{b}"]
        program.tensors[ui] = np.concatenate([program.tensors[ui]] * 2)
        program.tensors[uv] = np.concatenate([program.tensors[uv] * 0.5] * 2)
    n_comp = op.attrs["n_comp"] if "n_comp" in op.attrs else None
    blocks = op.attrs["irreps_in"]
    for N in (5, 0):
        torch.manual_seed(0)
        xs = [torch.randn(N, 2 * l + 1, mul, dtype=torch.float64) for mul, l, _ in blocks]
        if N:
            xs[0][1, 0, 2] = 0.0
            xs[-1][3] = 0.0
        for x in xs:
            x.requires_grad_(True)
        species = torch.arange(N) % 2
        res = []
        for cls in (ReferenceExecutor, ProjectedExecutor):
            ex = cls(program, dtype=torch.float64)
            outs = ex.op_symcon(op, {op.inputs[0]: xs}, species)
            total = sum((o * (k + 1)).sum() for k, o in enumerate(outs))
            gx = torch.autograd.grad(total, xs, allow_unused=True) if N else [None]
            res.append(([o.detach() for o in outs], gx))
        for a, b in zip(res[0][0], res[1][0]):
            assert a.shape == b.shape
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)
        for a, b in zip(res[0][1], res[1][1]):
            if a is not None:
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)
    assert n_comp is None or n_comp > 0
    with pytest.raises(ValueError, match="contraction"):
        TrainableProgram(program, contraction="dense")


@pytest.mark.parametrize("variant", ["hidden_l2", "corr2_lmax2"])
def test_conv_op_level_duplicates_zeros_and_no_edges(variant):
    """Directly on the convolution op: Clebsch-Gordan entries split into duplicates (summed in the packed table),
    sender features with exact zeros, and a graph without edges give the reference op's outputs and the gradients
    with respect to features, harmonics and radial weights."""
    program = copy.deepcopy(variant_export(variant))
    for op in program.ops:
        if op.op != "conv":
            continue
        for k in range(len(op.attrs["instructions"])):
            ci, cv = op.params[f"cg_idx{k}"], op.params[f"cg_val{k}"]
            program.tensors[ci] = np.concatenate([program.tensors[ci]] * 2)
            program.tensors[cv] = np.concatenate([program.tensors[cv] * 0.25, program.tensors[cv] * 0.75])
        torch.manual_seed(1)
        N = 6
        for E in (14, 0):
            H = [torch.randn(N, 2 * l + 1, mul, dtype=torch.float64, requires_grad=True)
                 for mul, l, _ in op.attrs["irreps_in"]]
            with torch.no_grad():
                H[0][2] = 0.0
            sh = op.attrs["sh_lmax"]
            Y = torch.randn(E, (sh + 1) ** 2, dtype=torch.float64, requires_grad=True)
            width = max(i["w_off"] + op.attrs["irreps_in"][i["in_block"]][0] for i in op.attrs["instructions"])
            R = torch.randn(E, width, dtype=torch.float64, requires_grad=True)
            snd = torch.randint(0, N, (E,))
            rcv = torch.randint(0, N, (E,))
            res = []
            for cls in (ReferenceExecutor, ProjectedExecutor):
                ex = cls(program, dtype=torch.float64)
                outs = ex.op_conv(op, {op.inputs[0]: H, op.inputs[1]: Y, op.inputs[2]: R}, snd=snd, rcv=rcv, N=N)
                total = sum((o * (k + 1)).sum() for k, o in enumerate(outs))
                grads = torch.autograd.grad(total, H + [Y, R], allow_unused=True)
                res.append(([o.detach() for o in outs], grads))
            for a, b in zip(res[0][0], res[1][0]):
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)
            for a, b in zip(res[0][1], res[1][1]):
                if a is not None:
                    np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)
        break

def _strained(net, args, eps, features=None):
    pos, species, system, snd, rcv, shifts, n = args
    F = torch.eye(3, dtype=pos.dtype) + eps
    pos = (pos @ F).detach().requires_grad_(True) if not eps.requires_grad else pos @ F
    return net(pos, species, system, snd, rcv, shifts @ F, n, features=features)


@pytest.mark.parametrize("variant", ["residual", "corr4", "agnostic", "nonlinear_mixed"])
def test_stress_losses_and_hessian_products_equal_the_reference(variant):
    """A strain derivative (virial), the weight gradient of a loss on it, and a position Hessian-vector product agree
    with the reference contraction (fp64, and fp32 to single precision)."""
    program = variant_export(variant)
    args = _args(program, sample_structures())
    out = {}
    for dtype in (torch.float64, torch.float32):
        a = tuple(x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x for x in args)
        for way in ("reference", "projected"):
            net = TrainableProgram(program, contraction=way).to(dtype=dtype)
            eps = torch.zeros(3, 3, dtype=dtype, requires_grad=True)
            e = _strained(net, a, eps)
            vir, = torch.autograd.grad(e.sum(), eps, create_graph=True)
            gw = torch.autograd.grad((vir ** 2).sum(), list(net.weights.values()), allow_unused=True)
            pos = a[0].detach().requires_grad_(True)
            e2 = net(pos, *a[1:])
            g, = torch.autograd.grad(e2.sum(), pos, create_graph=True)
            v = torch.linspace(-1.0, 1.0, pos.numel(), dtype=dtype).reshape(pos.shape)
            hv, = torch.autograd.grad((g * v).sum(), pos)
            out[(dtype, way)] = (vir.detach(), [x for x in gw if x is not None], hv)
        tol = 1e-10 if dtype == torch.float64 else 2e-4
        (v0, g0, h0), (v1, g1, h1) = out[(dtype, "reference")], out[(dtype, "projected")]
        torch.testing.assert_close(v1, v0, rtol=tol, atol=tol * max(1.0, float(v0.abs().max())))
        torch.testing.assert_close(h1, h0, rtol=tol, atol=tol * max(1.0, float(h0.abs().max())))
        assert len(g0) == len(g1)
        for x, y in zip(g0, g1):
            torch.testing.assert_close(y, x, rtol=tol, atol=tol * max(1.0, float(x.abs().max())))


@pytest.mark.parametrize("variant", ["hidden_l2", "corr4", "nonlinear_mixed"])
def test_projected_derivatives_match_finite_differences(variant):
    """#798 box 1 against the function itself rather than the reference contraction: the projected path's forces,
    virial, a position Hessian-vector product and the weight gradient of a force loss along a random direction
    agree with central differences of its own energy, forces and loss (fp64, step 1e-5)."""
    program = variant_export(variant)
    args = _args(program, sample_structures()[:2])
    pos, rest = args[0], args[1:]
    net = TrainableProgram(program)
    gen = torch.Generator().manual_seed(798)
    h = 1e-5

    def energy(p, eps=None):
        if eps is None:
            return net(p, *rest).sum()
        F = torch.eye(3, dtype=p.dtype) + eps
        return net(p @ F, *rest[:4], rest[4] @ F, rest[5]).sum()

    x = pos.detach().requires_grad_(True)
    g, = torch.autograd.grad(energy(x), x, create_graph=True)
    v = torch.randn(pos.shape, generator=gen, dtype=pos.dtype)
    hv, = torch.autograd.grad((g * v).sum(), x)
    with torch.no_grad():
        for k in torch.randperm(pos.numel(), generator=gen)[:4].tolist():
            d = torch.zeros_like(pos).reshape(-1)
            d[k] = h
            d = d.reshape(pos.shape)
            fd = (energy(pos + d) - energy(pos - d)) / (2 * h)
            assert float(g.reshape(-1)[k]) == pytest.approx(float(fd), rel=1e-6, abs=1e-8)
    xp = (pos + h * v).requires_grad_(True)
    xm = (pos - h * v).requires_grad_(True)
    gp, = torch.autograd.grad(energy(xp), xp)
    gm, = torch.autograd.grad(energy(xm), xm)
    torch.testing.assert_close(hv, (gp - gm) / (2 * h), rtol=1e-5, atol=1e-6 * float(hv.abs().max()))

    eps = torch.zeros(3, 3, dtype=pos.dtype, requires_grad=True)
    vir, = torch.autograd.grad(energy(pos, eps), eps)
    with torch.no_grad():
        for i, j in ((0, 0), (1, 2), (2, 1)):
            d = torch.zeros(3, 3, dtype=pos.dtype)
            d[i, j] = h
            fd = (energy(pos, d) - energy(pos, -d)) / (2 * h)
            assert float(vir[i, j]) == pytest.approx(float(fd), rel=1e-6, abs=1e-8)

    weights = [w for w in net.weights.values() if w.requires_grad]
    direction = [torch.randn(w.shape, generator=gen, dtype=w.dtype) for w in weights]

    def force_loss():
        e, f = net.energy_forces(*args)
        return (e ** 2).mean() + (f ** 2).mean()

    grads = torch.autograd.grad(force_loss(), weights)
    analytic = sum(float((a * d).sum()) for a, d in zip(grads, direction))
    with torch.no_grad():
        for w, d in zip(weights, direction):
            w.add_(h * d)
    up = float(force_loss())
    with torch.no_grad():
        for w, d in zip(weights, direction):
            w.sub_(2 * h * d)
    down = float(force_loss())
    with torch.no_grad():
        for w, d in zip(weights, direction):
            w.add_(h * d)
    assert analytic == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_tied_blocks_share_weights_and_never_a_stale_plan():
    """Tied blocks (#799): two contraction blocks of different layers reading one weight tensor train it as one
    parameter, and blocks or convolution instructions that share their coupling index table but not its values
    get their own plans (a plan cached by the index table alone gave wrong energies), against the reference
    contraction."""
    base = variant_export("three_layers")
    args = _args(base, sample_structures())
    sym = [i for i, op in enumerate(base.ops) if op.op == "symcon"]
    conv = [i for i, op in enumerate(base.ops) if op.op == "conv"]

    tied = copy.deepcopy(base)
    a, b = tied.ops[sym[1]], tied.ops[sym[2]]
    assert tied.tensors[a.params["w0"]].shape == tied.tensors[b.params["w0"]].shape
    b.params["w0"] = a.params["w0"]

    shared = copy.deepcopy(base)
    a, b = shared.ops[sym[1]], shared.ops[sym[2]]
    assert np.array_equal(shared.tensors[a.params["uidx0"]], shared.tensors[b.params["uidx0"]])
    b.params["uidx0"], b.params["mono0"] = a.params["uidx0"], a.params["mono0"]
    shared.tensors[b.params["uval0"]] = 1.7 * shared.tensors[b.params["uval0"]]
    a, b = shared.ops[conv[1]], shared.ops[conv[2]]
    assert np.array_equal(shared.tensors[a.params["cg_idx0"]], shared.tensors[b.params["cg_idx0"]])
    b.params["cg_idx0"] = a.params["cg_idx0"]
    shared.tensors[b.params["cg_val0"]] = 0.6 * shared.tensors[b.params["cg_val0"]]

    for program, n_weights in ((tied, len(TrainableProgram(base).weights) - 1), (shared, None)):
        ref = TrainableProgram(program, contraction="reference")
        new = TrainableProgram(program)
        assert n_weights is None or len(new.weights) == len(ref.weights) == n_weights
        e0, f0, g0 = _step(ref, args)
        e1, f1, g1 = _step(new, args)
        np.testing.assert_allclose(e1, e0, rtol=0, atol=1e-11 * max(1.0, float(e0.abs().max())))
        np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-11 * max(1.0, float(f0.abs().max())))
        for x, y in zip(g0, g1):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-10 * max(1.0, float(x.abs().max())))

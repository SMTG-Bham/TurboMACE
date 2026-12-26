"""Muon on channel matrices and Adam on the rest (turbomace.optim, #806)."""

import copy
import math

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.optim import ChannelMuon, hybrid_optimizer, parameter_roles
from turbomace.training import TrainableProgram


def _reference_step(W, M, G, rows, lr, mu=0.95, eps=1e-7, scale=0.2, steps=5):
    """One Muon step, written per matrix and unbatched: the oracle of the batched optimiser."""
    mats = [(None, W)] if rows is None else [(r, W[r]) for r in rows]
    for i, (r, w) in enumerate(mats):
        g = G if r is None else G[r]
        m = M if r is None else M[i]
        if not torch.isfinite(g).all():
            continue
        m.mul_(mu).add_(g)
        d = g + mu * m
        x = d / max(float(torch.linalg.norm(d)), eps)
        flip = x.shape[0] > x.shape[1]
        if flip:
            x = x.T
        for _ in range(steps):
            a = x @ x.T
            x = 3.4445 * x + (-4.775 * a + 2.0315 * a @ a) @ x
        if flip:
            x = x.T
        w.sub_(lr * scale * math.sqrt(max(w.shape)) * x)


def test_batched_steps_equal_independent_per_matrix_updates():
    """Square, wide and tall matrices and an element map (two active rows of five) take the steps of the
    per-matrix oracle, through a zero gradient, an absent element (zero rows), a non-finite matrix (skipped, its
    momentum kept) and a parameter without a gradient; inactive rows never move."""
    torch.manual_seed(0)
    shapes = [(8, 8), (6, 10), (10, 6), (8, 8), (5, 8, 8)]
    params = [torch.nn.Parameter(torch.randn(s, dtype=torch.float64)) for s in shapes]
    rows = [0, 3]
    opt = ChannelMuon([{"params": params[:4]}, {"params": [params[4]], "rows": rows}], lr=0.01)
    ref = [p.detach().clone() for p in params]
    bufs = [torch.zeros(s, dtype=torch.float64) for s in shapes[:4]] + [torch.zeros(2, 8, 8, dtype=torch.float64)]
    for step in range(5):
        grads = [torch.randn(s, dtype=torch.float64) for s in shapes]
        if step == 1:
            grads[0].zero_()  # a zero gradient
            grads[4][3].zero_()  # an element absent from this batch
        if step == 2:
            grads[1][2, 3] = float("nan")  # a non-finite matrix: skipped
        for p, g in zip(params, grads):
            p.grad = g.clone()
        if step == 3:
            params[2].grad = None  # no gradient: skipped
        opt.step()
        for k, (w, m, g) in enumerate(zip(ref, bufs, grads)):
            if step == 3 and k == 2:
                continue
            _reference_step(w, m, g, rows if k == 4 else None, 0.01)
        for p, w in zip(params, ref):
            np.testing.assert_allclose(p.detach().numpy(), w.numpy(), rtol=0, atol=1e-12)
    assert opt.nonfinite == 1
    for k, m in enumerate(bufs):
        np.testing.assert_allclose(opt.state[params[k]]["momentum_buffer"].numpy(), m.numpy(), atol=1e-12)
    untouched = [1, 2, 4]
    torch.manual_seed(0)
    start = [torch.randn(s, dtype=torch.float64) for s in shapes]
    np.testing.assert_array_equal(params[4].detach()[untouched].numpy(), start[4][untouched].numpy())


def test_resume_is_bitwise_on_fixed_gradients():
    """Three steps, the optimiser state saved and loaded into a new optimiser, and two more steps give the
    parameters and state of five uninterrupted steps, bit for bit (Muon and Adam together)."""
    from turbomace.optim import HybridOptimizer

    torch.manual_seed(2)
    grads = [[torch.randn(s, dtype=torch.float64) for s in ((6, 9), (3, 6, 6), (7,))] for _ in range(5)]

    def make():
        torch.manual_seed(3)
        ps = [torch.nn.Parameter(torch.randn(s, dtype=torch.float64)) for s in ((6, 9), (3, 6, 6), (7,))]
        opt = HybridOptimizer([ChannelMuon([{"params": [ps[0]]}, {"params": [ps[1]], "rows": [0, 2]}], lr=0.02),
                               torch.optim.Adam([ps[2]], lr=0.01)])
        return ps, opt

    def steps(ps, opt, gs):
        for g in gs:
            for p, x in zip(ps, g):
                p.grad = x.clone()
            opt.step()

    ps, opt = make()
    steps(ps, opt, grads)
    qs, opt2 = make()
    steps(qs, opt2, grads[:3])
    saved = copy.deepcopy(opt2.state_dict())
    rs, opt3 = make()
    with torch.no_grad():
        for r, q in zip(rs, qs):
            r.copy_(q)
    opt3.load_state_dict(saved)
    steps(rs, opt3, grads[3:])
    for p, r in zip(ps, rs):
        assert torch.equal(p, r)
    assert torch.equal(opt.optimizers[0].state[ps[1]]["momentum_buffer"],
                       opt3.optimizers[0].state[rs[1]]["momentum_buffer"])


def test_orthogonalised_direction_and_refusals():
    """Newton-Schulz leaves singular values near one; vectors and bad settings are refused."""
    torch.manual_seed(1)
    p = torch.nn.Parameter(torch.zeros(16, 24, dtype=torch.float64))
    opt = ChannelMuon([p], lr=1.0, momentum=0.0, scale=1.0)
    p.grad = torch.randn(16, 24, dtype=torch.float64)
    opt.step()
    sv = torch.linalg.svdvals(-p.detach() / math.sqrt(24))
    assert 0.6 < float(sv.min()) and float(sv.max()) < 1.3
    with pytest.raises(ValueError, match="matrices"):
        ChannelMuon([torch.nn.Parameter(torch.zeros(4))])
    with pytest.raises(ValueError):
        ChannelMuon([p], momentum=1.0)


def _setup(variant="residual"):
    program = variant_export(variant)
    tm = load(program, radial="exact")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    args = (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
            t(g.shifts, torch.float64), g.n_systems)
    return program, args


def _loss(net, args):
    e, f = net.energy_forces(*args)
    return (e ** 2).mean() + (f ** 2).mean()


@pytest.mark.parametrize("variant", ["residual", "nonlinear_mixed"])
def test_hybrid_steps_resume_and_freeze(variant):
    """Roles: every linear map is a channel matrix or part of the readout; element maps update only the active
    rows. Training steps lower the loss; three steps, saving and reloading the optimiser and two more equal five
    uninterrupted steps; a frozen layer is left out and never changes."""
    program, args = _setup(variant)
    net = TrainableProgram(program)
    roles = parameter_roles(net)
    assert {"channel", "readout", "radial"} <= set(roles.values())
    assert "contraction" in roles.values() or "element_channel" in roles.values()
    frozen = next(k for k, r in roles.items() if r == "channel")
    net.weights[frozen].requires_grad_(False)
    before = {k: v.detach().clone() for k, v in net.weights.items()}
    elements = [1, 8]
    numbers = [int(z) for z in program.meta["atomic_numbers"]]
    inactive = [numbers.index(z) for z in numbers if z not in elements]
    twin = copy.deepcopy(net)

    def run(module, steps, opt=None):
        opt = opt or hybrid_optimizer(module, lr=1e-3, elements=elements)
        losses = []
        for _ in range(steps):
            opt.zero_grad()
            loss = _loss(module, args)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        return opt, losses

    opt, losses = run(net, 3)
    state = copy.deepcopy(opt.state_dict())
    resumed = copy.deepcopy(net)
    _, more = run(net, 2, opt)
    opt2 = hybrid_optimizer(resumed, lr=1e-3, elements=elements)
    opt2.load_state_dict(state)
    run(resumed, 2, opt2)
    _, straight = run(twin, 5)
    for k in net.weights:  # the training backward itself varies at 1e-15 between identical runs
        np.testing.assert_allclose(resumed.weights[k].detach(), net.weights[k].detach(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(twin.weights[k].detach(), net.weights[k].detach(), rtol=0, atol=1e-12)
    assert straight[-1] < straight[0]
    assert torch.equal(net.weights[frozen], before[frozen])
    for k, r in roles.items():
        if r == "element_channel" and inactive:
            assert torch.equal(net.weights[k][inactive], before[k][inactive]), k
        elif net.weights[k].requires_grad:
            assert not torch.equal(net.weights[k], before[k]), (k, r)
    adam_only = hybrid_optimizer(TrainableProgram(program), muon_roles=())
    assert len(adam_only.optimizers) == 1 and isinstance(adam_only.optimizers[0], torch.optim.Adam)


def test_groups_of_one_shape_keep_their_own_rates():
    """Matrices of one shape in groups with different learning rates and momenta are stacked into one batch but
    take their own group's step."""
    torch.manual_seed(4)
    ps = [torch.nn.Parameter(torch.randn(7, 7, dtype=torch.float64)) for _ in range(3)]
    ref = [p.detach().clone() for p in ps]
    bufs = [torch.zeros(7, 7, dtype=torch.float64) for _ in ps]
    opt = ChannelMuon([{"params": ps[:2], "lr": 0.03}, {"params": ps[2:], "lr": 0.005, "momentum": 0.9}])
    for _ in range(3):
        grads = [torch.randn(7, 7, dtype=torch.float64) for _ in ps]
        for p, g in zip(ps, grads):
            p.grad = g.clone()
        opt.step()
        for k, (w, m, g) in enumerate(zip(ref, bufs, grads)):
            _reference_step(w, m, g, None, 0.03 if k < 2 else 0.005, mu=0.95 if k < 2 else 0.9)
    for p, w in zip(ps, ref):
        np.testing.assert_allclose(p.detach().numpy(), w.numpy(), rtol=0, atol=1e-12)


def test_hybrid_uses_compact_element_indices_and_routes_every_trainable_parameter():
    module = TrainableProgram(variant_export("residual"), elements=[1, 8])
    roles = parameter_roles(module)
    element = next(p for k, p in module.weights.items() if roles[k] == "element_channel")
    before = element.detach().clone()
    element.grad = torch.ones_like(element)
    opt = hybrid_optimizer(module, elements=[8, 8])
    opt.step()
    assert torch.equal(element[0], before[0]) and not torch.equal(element[1], before[1])
    assert opt.optimizers[0].state[element]["momentum_buffer"].shape[0] == 1
    for invalid in ([], [6], [8, 92]):
        with pytest.raises(ValueError, match="active elements"):
            hybrid_optimizer(module, elements=invalid)
    with pytest.raises(ValueError, match="max_matrix_dim"):
        hybrid_optimizer(module, max_matrix_dim=0)

    module = TrainableProgram(variant_export("nonlinear_mixed"), train_density_norm=True)
    opt = hybrid_optimizer(module, muon_roles=("radial", "channel", "other"), max_matrix_dim=32)
    all_params = [p for group in opt.param_groups for p in group["params"]]
    assert len(all_params) == len(set(all_params)) == len(module.weights)
    assert set(all_params) == set(module.parameters())
    matrices, other = opt.optimizers
    assert isinstance(matrices, ChannelMuon) and isinstance(other, torch.optim.Adam)
    assert all(p.ndim == 2 and max(p.shape) <= 32 for g in matrices.param_groups for p in g["params"])
    assert any(p.ndim < 2 for g in other.param_groups for p in g["params"])


def test_channel_rows_refresh_when_loading_a_different_selection():
    p = torch.nn.Parameter(torch.zeros(3, 2, 2))
    opt = ChannelMuon([{"params": [p], "rows": [0]}])
    p.grad = torch.ones_like(p)
    opt.step()
    other = ChannelMuon([{"params": [p], "rows": [2]}])
    opt.load_state_dict(other.state_dict())
    before = p.detach().clone()
    opt.step()
    assert torch.equal(p[:2], before[:2]) and not torch.equal(p[2], before[2])

"""The training path: ``TrainableProgram`` evaluates a program in torch with its weights as parameters.

Weight gradients of energy and force losses are checked against mace-torch's own through the exporter (directional
derivatives: the mace parameters move along V, the program tensors along the exporter's derivative), position
Hessian-vector products against mace-torch, the second derivatives of the other op kinds by central differences
(positions and a weight direction), and the trained weights round-trip into the exact-radial engine."""

import functools
import types

import numpy as np
import pytest
import torch

from support.helpers import FEATURES, mace_batch, make_model, sample_structures
from support.model_cases import VARIANTS, variant_export, variant_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.program import Op, Program
from turbomace.training import (CompositionOffsets, OneShift, TrainableProgram, centred_energy_mse,
                                composition_counts)


def _graph(program, structures):
    tm = load(program, radial="exact")
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    args = (t(g.positions, torch.float64), t(g.species), t(g.system), t(g.sender), t(g.receiver),
            t(g.shifts, torch.float64), g.n_systems)
    return tm, g, args


def _close(ref_e, ref_f, e, f, n_atoms):
    e = e.detach().numpy() if torch.is_tensor(e) else e
    f = f.detach().numpy() if torch.is_tensor(f) else f
    de = np.abs((e - ref_e) / n_atoms).max()
    df = np.abs(f - ref_f).max()
    assert de < 1e-10 * max(1.0, np.abs(ref_e / n_atoms).max()), de
    assert df < 1e-9 * max(1.0, np.abs(ref_f).max()), df


# the module's own plumbing: plain graph, weights kept as op attributes (node_div), joint-embedding rows, heads per
# structure
# (variant, export keywords, features)
PARITY = {
    "residual": ("residual", {}, None),
    "nonlinear_mixed": ("nonlinear_mixed", {}, None),
    "embedding": ("embedding", {}, {k: np.asarray(v) for k, v in FEATURES.items()}),
    "mixed_heads": ("bias_readout_multihead", dict(heads="all"), {"head": ["b", "a", "c"]}),
}


@pytest.mark.parametrize("name", list(PARITY))
def test_matches_exact_engine_and_trained_weights_round_trip(name):
    """Energies and forces equal the exact-radial engine's; after an optimiser step on an energy + force loss, the
    weights written back by to_program give the engine the module's new energies and forces."""
    variant, export_kw, features = PARITY[name]
    program = variant_export(variant, **export_kw)
    before = {k: v.copy() for k, v in program.tensors.items()}
    tm, g, args = _graph(program, sample_structures())
    n_atoms = np.bincount(g.system)
    ref = tm.compute_graph(g, features=features)
    tp = TrainableProgram(program)
    e, f = tp.energy_forces(*args, features=features)
    _close(ref["energy"], ref["forces"], e, f, n_atoms)
    # strain derivatives through differentiable positions and shifts (the docs' stress recipe)
    pos, species, system, sender, receiver, shifts, n_systems = args
    eps = torch.zeros(n_systems, 3, 3, dtype=torch.float64, requires_grad=True)
    batch = system.long()
    strained = (pos + torch.einsum("ni,nij->nj", pos, eps[batch]), species, system, sender, receiver,
                shifts + torch.einsum("ei,eij->ej", shifts, eps[batch[sender.long()]]), n_systems)
    de_deps, = torch.autograd.grad(tp(*strained, features=features).sum(), eps)
    scale = max(1.0, np.abs(ref["dE_dstrain"]).max())
    assert np.abs(de_deps.numpy() - ref["dE_dstrain"]).max() < 1e-9 * scale

    opt = torch.optim.Adam(tp.parameters(), lr=1e-3)
    loss = 1e-2 * (e ** 2).sum() + (f ** 2).sum()
    loss.backward()
    moving = {tp.tensor_names[k] for k, p in tp.weights.items()
              if k in tp.tensor_names and p.grad is not None and p.grad.abs().max() > 0}
    assert len(moving) > len(tp.tensor_names) // 2
    assert all(torch.isfinite(p.grad).all() for p in tp.parameters() if p.grad is not None)
    opt.step()
    e2, f2 = tp.energy_forces(*args, features=features, create_graph=False)
    assert np.abs((e2 - e).detach().numpy()).max() > 1e-4  # the step changed the model
    trained = tp.to_program()
    new = load(trained, radial="exact").compute_graph(g, features=features)
    _close(new["energy"], new["forces"], e2, f2, n_atoms)
    # the module's program is not changed; to_program changes the trained tensors only
    assert all(np.array_equal(before[k], v) for k, v in tp.program.tensors.items())
    changed = {k for k in before if not np.array_equal(before[k], trained.tensors[k])}
    assert changed == moving
    for key, (index, attr) in tp.attr_names.items():  # weights kept as op attributes are written back too
        assert trained.ops[index].attrs[attr] == float(tp.weights[key]) != program.ops[index].attrs[attr]


@pytest.mark.parametrize("name", ["residual", "mixed_heads"])
def test_energy_forces_strain_is_the_engines_and_trains(name):
    """energy_forces_strain gives the exact engine's energies, forces and strain derivatives (stress times volume
    for the periodic systems, ASE's sign); the strain derivative reaches the weights, so a stress loss trains."""
    variant, export_kw, features = PARITY[name]
    program = variant_export(variant, **export_kw)
    structures = sample_structures()
    tm, g, args = _graph(program, structures)
    ref = tm.compute_graph(g, features=features)
    tp = TrainableProgram(program)
    e, f, de_deps = tp.energy_forces_strain(*args, features=features)
    _close(ref["energy"], ref["forces"], e, f, np.bincount(g.system))
    scale = max(1.0, np.abs(ref["dE_dstrain"]).max())
    assert np.abs(de_deps.detach().numpy() - ref["dE_dstrain"]).max() < 1e-9 * scale
    e0, f0 = tp.energy_forces(*args, features=features)
    assert torch.equal(e0, e) and torch.allclose(f0, f, rtol=1e-12, atol=1e-12 * float(f.abs().max()))
    periodic = [i for i, a in enumerate(structures) if a.pbc.all()]
    assert periodic
    if features is None:  # stress in ASE's sign: the calculator's
        from turbomace.ase import TurboMACECalculator

        calc = TurboMACECalculator(tm)
    for i in periodic if features is None else []:
        a = structures[i].copy()
        a.calc = calc
        stress = (de_deps[i] / a.get_volume()).detach().numpy()
        voigt = stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        np.testing.assert_allclose(voigt, a.get_stress(), rtol=1e-9, atol=1e-9 * max(1.0, np.abs(voigt).max()))
    (de_deps ** 2).sum().backward()
    assert sum(float(p.grad.abs().max()) for p in tp.parameters() if p.grad is not None) > 0


def test_training_after_first_forward_in_inference_mode():
    program = export_model(make_model(hidden="3x0e+3x1o", max_ell=1, correlation=2, radial_MLP=(4,)))
    _, _, args = _graph(program, sample_structures()[2:])
    cached = TrainableProgram(program)
    fresh = TrainableProgram(program)
    with torch.inference_mode():
        predicted = cached(*args)

    def energy_forces_and_gradients(module):
        energy, forces = module.energy_forces(*args)
        (energy.sum() + forces.square().sum()).backward()
        return energy, forces, [p.grad for p in module.parameters()]

    energy, forces, gradients = energy_forces_and_gradients(cached)
    expected_energy, expected_forces, expected_gradients = energy_forces_and_gradients(fresh)
    torch.testing.assert_close(predicted, expected_energy)
    torch.testing.assert_close(energy, expected_energy)
    torch.testing.assert_close(forces, expected_forces)
    for grad, expected in zip(gradients, expected_gradients):
        assert grad is not None
        torch.testing.assert_close(grad, expected)


def test_every_exported_weight_a_mace_parameter_moves_is_a_parameter():
    """For every architecture variant (and a program with several heads), moving all mace-torch parameters moves only
    program tensors and op attributes that are parameters of the module, apart from the joint embedding's weights
    (fixed by design: evaluated in NumPy). Guards the "trained" list against exporter changes. The unmoved program
    and the model that is moved come from the per-process caches (``variant_export``, ``variant_model``) that the
    test below and the parity cases share."""
    problems = []
    cases = [(name, name, {}) for name in VARIANTS]
    cases.append(("mixed_heads", "bias_readout_multihead", dict(heads="all")))
    for name, variant, export_kw in cases:
        kw = VARIANTS[variant]
        m = variant_model(variant)  # a copy of the cached model
        assert any(p.requires_grad for p in m.parameters()), name
        gen = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for p in m.parameters():
                if p.requires_grad:
                    p.add_(1e-3 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        moved = [variant_export(variant, **export_kw), export_model(m, **export_kw)]
        tp = TrainableProgram(moved[0])
        attrs = set(tp.attr_names.values())
        for i, (a, b) in enumerate(zip(moved[0].ops, moved[1].ops)):
            for k in a.attrs:
                if (i, k) not in attrs and a.attrs[k] != b.attrs[k]:
                    problems.append(f"{name}: attribute {k} of {a.op} op {i}")
        names = set(tp.tensor_names.values())
        assert any(not np.array_equal(moved[0].tensors[k], moved[1].tensors[k]) for k in names), name  # it moved
        for k, v in moved[0].tensors.items():
            if k not in names and not k.startswith("emb_") and not np.array_equal(v, moved[1].tensors[k]):
                problems.append(f"{name}: tensor {k}")
        assert moved[0].meta == moved[1].meta or kw.get("embedding"), name
    assert not problems, problems


def _has_node_div(kw):
    """Density and non-linear interaction blocks are the ones that export ``node_div`` ops."""
    return any(s in kw.get(k, "") for k in ("block", "first_block") for s in ("Density", "NonLinear"))


def test_density_blocks_norm_frozen_unless_train_density_norm():
    """Over the variants with density or non-linear blocks (the others have no node_div): by default only the
    non-linear blocks' node_div a, b (mace-torch's beta, alpha, which the screen above shows move with the mace
    parameters) are parameters; the density blocks' constants a = b = 1 are not, and are written back unchanged.
    train_density_norm=True adds them, and they are written back when changed."""
    n_density = n_nonlinear = 0
    names = [name for name, kw in VARIANTS.items() if _has_node_div(kw)]
    assert len(names) == 5, names
    for name in names:
        program = variant_export(name)
        divs = [i for i, op in enumerate(program.ops) if op.op == "node_div"]
        assert divs, name
        density = [i for i in divs if program.ops[i].attrs == {"a": 1.0, "b": 1.0}]
        frozen = TrainableProgram(program)
        on = TrainableProgram(program, train_density_norm=True)
        assert {i for i, _ in frozen.attr_names.values()} == set(divs) - set(density), name
        assert {i for i, _ in on.attr_names.values()} == set(divs), name
        assert frozen.train_density_norm is False and on.train_density_norm is True
        assert len(on.attr_names) == len(frozen.attr_names) + 2 * len(density), name
        assert all(p.requires_grad for p in on.weights.values())
        n_density += len(density)
        n_nonlinear += len(frozen.attr_names) // 2
        for i in density:
            assert not any(k.startswith(f"node_div_{i}_") for k in frozen.weights), name
            assert frozen.to_program().ops[i].attrs == {"a": 1.0, "b": 1.0}
        for key, (i, attr) in on.attr_names.items():
            if i in density:
                with torch.no_grad():
                    on.weights[key].add_(0.25)
        trained = on.to_program()
        for i in density:
            assert trained.ops[i].attrs == {"a": 1.25, "b": 1.25}, name
    assert n_density and n_nonlinear  # both kinds occur among the variants


def _mace_graph(model, structures):
    d = mace_batch(model, structures).to_dict()
    snd, rcv = d["edge_index"]
    args = (d["positions"].detach().clone().requires_grad_(True), d["node_attrs"].argmax(-1), d["batch"], snd, rcv,
            d["shifts"].detach().clone(), len(structures))
    return d, args


@pytest.mark.parametrize("name", ["residual", "nonlinear_mixed", "att_mixed"])
def test_weight_and_position_second_derivatives_match_mace_torch(name):
    """Energy loss and force loss weight gradients, and position Hessian-vector products, equal mace-torch's.

    The program tensors are a reparametrisation of the mace parameters, so the weight gradients are compared along
    a random direction V of the mace parameters: mace-torch gives <dL/dtheta, V>, the training path
    <dL/dT, dT/dtheta V> with dT/dtheta V from central differences of the exporter (exact for the exporter's
    linear and bilinear maps up to rounding)."""
    structures = sample_structures()
    model = variant_model(name)
    params = [p for p in model.parameters() if p.requires_grad]
    assert params
    rng = np.random.default_rng(5)
    V = [torch.as_tensor(rng.normal(size=tuple(p.shape))) for p in params]
    we = torch.as_tensor(rng.normal(size=len(structures)))
    d, args = _mace_graph(model, structures)
    wf = torch.as_tensor(rng.normal(size=tuple(args[0].shape)))
    v = torch.as_tensor(rng.normal(size=tuple(args[0].shape)))

    out = model(d, compute_force=True, training=True)
    mace = {}
    for kind, loss in (("energy", (we * out["energy"]).sum()), ("forces", (wf * out["forces"]).sum())):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        mace[kind] = sum(float((gr * vv).sum()) for gr, vv in zip(grads, V) if gr is not None)
    hv_mace, = torch.autograd.grad((out["forces"] * v).sum(), d["positions"])

    h = 1e-5
    moved = []
    for sign in (1.0, -1.0):
        m = variant_model(name)
        with torch.no_grad():
            for p, vv in zip([p for p in m.parameters() if p.requires_grad], V):
                p.add_(sign * h * vv)
        moved.append(export_model(m))
    program = export_model(model)
    tp = TrainableProgram(program)
    assert set(moved[0].tensors) == set(moved[1].tensors) == set(program.tensors)
    # every program tensor and op attribute the mace parameters move is a parameter of the module
    def fixed_ops(prog):
        ops = [o.to_json() for o in prog.ops]
        for index, attr in tp.attr_names.values():
            ops[index]["attrs"] = {k: v for k, v in ops[index]["attrs"].items() if k != attr}
        return ops

    assert fixed_ops(moved[0]) == fixed_ops(moved[1])
    names = set(tp.tensor_names.values())
    for k in program.tensors:
        if k not in names:
            assert np.array_equal(moved[0].tensors[k], moved[1].tensors[k]), k
    dT = {key: torch.as_tensor((moved[0].tensors[n] - moved[1].tensors[n]) / (2 * h))
          for key, n in tp.tensor_names.items()}
    dT.update({key: torch.as_tensor((moved[0].ops[i].attrs[a] - moved[1].ops[i].attrs[a]) / (2 * h))
               for key, (i, a) in tp.attr_names.items()})

    e, f = tp.energy_forces(*args)
    keys = list(tp.weights.keys())
    for kind, loss in (("energy", (we * e).sum()), ("forces", (wf * f).sum())):
        grads = torch.autograd.grad(loss, [tp.weights[k] for k in keys], retain_graph=True, allow_unused=True)
        ours = sum(float((gr * dT[k]).sum()) for gr, k in zip(grads, keys) if gr is not None)
        assert abs(mace[kind]) > 1e-3, (kind, mace[kind])
        assert abs(ours - mace[kind]) < 1e-7 * abs(mace[kind]), (kind, ours, mace[kind])
    hv, = torch.autograd.grad((f * v).sum(), args[0])
    assert (hv - hv_mace).abs().max() < 1e-9 * max(1.0, float(hv_mace.abs().max()))


# op kinds and branches beyond the mace-torch cases: ZBL and Agnesi, density normalisation, the attention edge MLP
# with the envelope folded in, the soft transform, Chebyshev (no mace-torch autograd) and Gaussian bases,
# correlation 4 and l = 2 gates, and a program with several heads
SWEEP = {
    "agnesi_zbl": (VARIANTS["agnesi_zbl"], {}, None),
    "density": (VARIANTS["density"], {}, None),
    "att": (VARIANTS["att"], {}, None),
    "soft_transform": (VARIANTS["soft_transform"], {}, None),
    "chebyshev_basis": (VARIANTS["chebyshev_basis"], {}, None),
    "gaussian_basis": (VARIANTS["gaussian_basis"], {}, None),
    "corr4": (VARIANTS["corr4"], {}, None),
    "hidden_l2": (VARIANTS["hidden_l2"], {}, None),
    "mixed_heads": (VARIANTS["bias_readout_multihead"], dict(heads="all"), {"head": ["c", "a"]}),
}


@pytest.mark.parametrize("name", list(SWEEP))
def test_second_derivatives_by_finite_differences(name):
    """Second derivatives of the energies in the positions and in a random direction of all weights (the pure and
    mixed blocks together, along a random direction) against central differences of the first derivatives, and those
    against central differences of the energies, on a periodic cell with self-images and a molecule with an isolated
    atom. Tolerances are relative to the largest value: the synthetic Chebyshev model's second derivatives reach
    1e26, beyond the absolute tolerances of gradgradcheck."""
    kw, export_kw, features = SWEEP[name]
    program = export_model(make_model(**kw), **export_kw)
    _, _, args = _graph(program, sample_structures()[1:])
    tp = TrainableProgram(program)
    gen = torch.Generator().manual_seed(3)
    direction = {k: 0.1 * torch.randn(p.shape, generator=gen, dtype=torch.float64) for k, p in tp.weights.items()}
    base = {k: p.detach() for k, p in tp.weights.items()}
    w_sys = torch.randn(args[-1], generator=gen, dtype=torch.float64)

    def gradient(pos, t, create_graph):
        """d(w . E)/d(positions, t), the analytic first derivatives."""
        pos = pos.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)
        w = {f"weights.{k}": base[k] + t * direction[k] for k in base}
        e = torch.func.functional_call(tp, w, (pos,) + args[1:], {"features": features})
        g = torch.autograd.grad((w_sys * e).sum(), (pos, t), create_graph=create_graph)
        return pos, t, e, g

    pos0, t0 = args[0], torch.zeros((), dtype=torch.float64)
    u_pos = torch.randn(pos0.shape, generator=gen, dtype=torch.float64)
    u_t = torch.randn((), generator=gen, dtype=torch.float64)
    pos, t, _, (g_pos, g_t) = gradient(pos0, t0, True)
    # analytic second derivatives along u (positions and the weight direction together), against central differences
    # of the analytic first derivatives; and those against central differences of the energies
    h_pos, h_t = torch.autograd.grad((g_pos * u_pos).sum() + g_t * u_t, (pos, t))
    h = 1e-5
    (_, _, e_p, (gp_p, gt_p)), (_, _, e_m, (gp_m, gt_m)) = (gradient(pos0 + s * h * u_pos, t0 + s * h * u_t, False)
                                                             for s in (1.0, -1.0))
    for analytic, numeric in ((h_pos, (gp_p - gp_m) / (2 * h)), (h_t, (gt_p - gt_m) / (2 * h)),
                              ((g_pos * u_pos).sum() + g_t * u_t, (w_sys * (e_p - e_m)).sum() / (2 * h))):
        scale = max(float(analytic.abs().max()), 1e-300)
        assert float((analytic - numeric).abs().max()) < 1e-6 * scale, (analytic, numeric)


def test_parameters_and_refusals():
    """Coupling constants are not parameters, e0 only with train_e0; polar ops, dispersion models and non-CPU or
    non-float64 inputs are refused."""
    program = export_model(make_model())
    roles = {}
    for op in program.ops:
        for role, name in op.params.items():
            roles.setdefault(name, set()).add((op.op, role.rstrip("0123456789")))
    names = set(TrainableProgram(program).tensor_names.values())
    fixed = {("conv", "cg_idx"), ("conv", "cg_val"), ("symcon", "mono"), ("symcon", "uidx"), ("symcon", "uval"),
             ("energy", "e")}
    assert names == {n for n, r in roles.items() if not r & fixed}
    assert {("energy", "e")} <= set().union(*(roles[n] for n in TrainableProgram(program, train_e0=True)
                                              .tensor_names.values()))
    with pytest.raises(NotImplementedError, match="lr_energy"):
        TrainableProgram(Program(dict(program.meta), list(program.ops) + [Op("lr_energy", ["x"], "y")],
                                 dict(program.tensors)))
    with pytest.raises(ValueError, match="dispersion"):
        TrainableProgram(types.SimpleNamespace(program=program, dispersion=object()))
    _, _, args = _graph(program, sample_structures()[2:])
    tp = TrainableProgram(load(program, radial="exact"))  # a model's program
    with pytest.raises(TypeError, match="positions must be float64"):
        tp(args[0].float(), *args[1:])
    with pytest.raises(TypeError, match="n_systems"):
        tp(*args[:-1], 1.0)


# ------------------------------------------------------------------- backward restricted to the parameters (#800)

def _loss(net, args, features=None, positions=None, seed=724):
    """The guide's energy + force MSE against seeded targets offset from the current predictions."""
    gen = torch.Generator().manual_seed(seed)
    pos = args[0] if positions is None else positions
    e, f = net.energy_forces(pos, *args[1:], features=features)
    e_ref = e.detach() + 0.03 * torch.randn(e.shape, generator=gen, dtype=e.dtype)
    f_ref = f.detach() + 0.1 * torch.randn(f.shape, generator=gen, dtype=f.dtype)
    return (e - e_ref).square().mean() + (f - f_ref).square().mean()


def _same_gradient(a, b, name):
    """Equal to 1e-12 of the largest entry: the unrestricted backward's own run-to-run differences reach 5e-16 of it
    (the order of its sums is not fixed)."""
    scale = float(b.abs().max())
    err = float((a - b).abs().max())
    assert err <= 1e-12 * max(scale, 1e-300), (name, err, scale)


def _grads(net):
    return {k: (None if p.grad is None else p.grad.clone()) for k, p in net.weights.items()}


@pytest.mark.parametrize("name, kw", [("residual", {}), ("nonlinear_mixed", {}),
                                      ("density", dict(train_density_norm=True)), ("embedding", {}),
                                      ("bias_readout_multihead", {})])
def test_backward_restricted_to_the_parameters_gives_the_same_weight_gradients(name, kw):
    """``loss.backward(inputs=trainable)`` (the guide's faster step when nothing else needs gradients) gives every
    trainable weight the gradient of ``loss.backward()``: with ``train_e0``, density norms, frozen weights (which get
    none either way) and over gradient accumulation. Only the inputs go without: a caller's position leaf, and edge
    shifts that require gradients unless they are named in ``inputs`` too."""
    export_kw = dict(heads="all") if name == "bias_readout_multihead" else {}
    program = variant_export(name, **export_kw)
    features = {"head": ["b", "a", "c"]} if name == "bias_readout_multihead" else (
        {k: np.asarray(v) for k, v in FEATURES.items()} if name == "embedding" else None)
    net = TrainableProgram(program, train_e0=True, **kw)
    frozen = list(net.weights)[:2]
    for k in frozen:
        net.weights[k].requires_grad_(False)
    trainable = tuple(p for p in net.parameters() if p.requires_grad)
    assert len(trainable) == len(net.weights) - 2
    _, _, args = _graph(program, sample_structures())
    halves = [sample_structures()[:2], sample_structures()[2:]]

    def leaves():  # a caller's position leaf, and edge shifts that require gradients (how strain enters)
        shifts = args[5].clone().requires_grad_(True)
        return args[0].clone().requires_grad_(True), args[:5] + (shifts,) + args[6:], shifts

    pos, a, shifts = leaves()
    _loss(net, a, features, positions=pos).backward()
    full, pos_grad, shift_grad = _grads(net), pos.grad, shifts.grad
    assert pos_grad is not None and torch.isfinite(pos_grad).all() and pos_grad.abs().max() > 0
    assert shift_grad is not None and shift_grad.abs().max() > 0
    net.zero_grad(set_to_none=True)
    pos, a, shifts = leaves()
    _loss(net, a, features, positions=pos).backward(inputs=trainable)
    restricted = _grads(net)
    assert pos.grad is None and shifts.grad is None  # restricted: nothing accumulates into the inputs
    net.zero_grad(set_to_none=True)
    pos, a, shifts = leaves()
    _loss(net, a, features, positions=pos).backward(inputs=trainable + (shifts,))  # strain kept by naming it
    _same_gradient(shifts.grad, shift_grad, "shifts")
    assert pos.grad is None
    for k in net.weights:
        if k in frozen:
            assert full[k] is None and restricted[k] is None, k
        else:
            _same_gradient(restricted[k], full[k], k)

    accumulated = {}
    for restrict in (False, True):  # two batches accumulated before one step
        net.zero_grad(set_to_none=True)
        for part in halves:
            _, _, a = _graph(program, part)
            feats = features
            if name == "bias_readout_multihead":
                feats = {"head": ["b", "a", "c"][:2] if part is halves[0] else ["c"]}
            elif name == "embedding":
                feats = {k: v[:2] if part is halves[0] else v[2:] for k, v in features.items()}
            loss = _loss(net, a, feats)
            loss.backward(inputs=trainable) if restrict else loss.backward()
        accumulated[restrict] = _grads(net)
    for k in net.weights:
        if k not in frozen:
            _same_gradient(accumulated[True][k], accumulated[False][k], k)


def _penalised(net, trainable, args, restrict):
    """The loss's weight gradient and the gradient of a penalty on it (a caller that differentiates the weight
    gradient again: ``backward(create_graph=True)``, then a second derivative)."""
    net.zero_grad(set_to_none=True)
    loss = _loss(net, args)
    if restrict:
        loss.backward(inputs=trainable, create_graph=True)
    else:
        loss.backward(create_graph=True)
    grads = [p.grad for p in trainable]
    second = torch.autograd.grad(sum(g.square().sum() for g in grads), trainable)
    return [g.detach() for g in grads], list(second)


@pytest.mark.filterwarnings("ignore:Using backward\\(\\) with create_graph=True:UserWarning")
def test_backward_restricted_to_the_parameters_keeps_higher_order_gradients():
    """``loss.backward(inputs=trainable, create_graph=True)`` builds the same differentiable weight gradient as the
    unrestricted call: a gradient penalty differentiated again gives the same second derivatives (#800)."""
    program = variant_export("residual")
    net = TrainableProgram(program, train_e0=True)
    net.weights[next(iter(net.weights))].requires_grad_(False)
    trainable = tuple(p for p in net.parameters() if p.requires_grad)
    _, _, args = _graph(program, sample_structures()[:2])
    full, restricted = _penalised(net, trainable, args, False), _penalised(net, trainable, args, True)
    for i, (a, b) in enumerate(zip(restricted[0] + restricted[1], full[0] + full[1])):
        _same_gradient(a, b, i)


def _ddp_losses(module, args, rank, step):
    """The guide's loss with the energies taken through ``module`` (the DDP wrapper) and the forces by autograd."""
    pos = args[0].clone().requires_grad_(True)
    e = module(pos, *args[1:])
    f = -torch.autograd.grad(e.sum(), pos, create_graph=True)[0]
    gen = torch.Generator().manual_seed(100 * step + rank)
    return (e - e.detach() - 0.03 * torch.randn(e.shape, generator=gen, dtype=e.dtype)).square().mean() + \
        (f - f.detach() - 0.1 * torch.randn(f.shape, generator=gen, dtype=f.dtype)).square().mean()


def _ddp_setup(path):
    program = Program.load(path)
    net = TrainableProgram(program, train_e0=True)
    net.weights[next(iter(net.weights))].requires_grad_(False)
    s = sample_structures()
    return net, [_graph(program, s[:2])[2], _graph(program, s[2:])[2]]


def _shifted_steps(wrapped, net, args, rank):
    """The weight gradients of two steps of ``OneShift`` on one rank's half."""
    e, f = (t.detach() for t in net.energy_forces(*args, create_graph=False))
    shift = OneShift(wrapped, generator=torch.Generator().manual_seed(rank))
    out = []
    for step in range(2):
        net.zero_grad(set_to_none=True)
        shift.backward(lambda energy, forces: (energy - e - 0.1).square().mean()
                       + (forces - (0.9 - 0.2 * step) * f).square().mean(), *args)
        out.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad]))
    return out


def _ddp_worker(rank, size, port, path, out):
    import os

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=size)
    try:
        net, halves = _ddp_setup(path)
        ddp = torch.nn.parallel.DistributedDataParallel(net)
        trainable = tuple(p for p in net.parameters() if p.requires_grad)
        got = {}
        for restrict in (False, True):
            for step in range(2):
                net.zero_grad(set_to_none=True)
                loss = _ddp_losses(ddp, halves[rank], rank, step)
                loss.backward(inputs=trainable) if restrict else loss.backward()
                got[f"{int(restrict)}_{step}"] = torch.cat([p.grad.flatten() for p in trainable]).numpy()
        got.update((f"shift_{i}", g.numpy()) for i, g in enumerate(_shifted_steps(ddp, net, halves[rank], rank)))
        np.savez(f"{out}/rank{rank}.npz", **got)
    finally:
        dist.destroy_process_group()


def test_backward_restricted_to_the_parameters_under_distributed_data_parallel(tmp_path):
    """Under ``DistributedDataParallel`` (two gloo ranks, one half of the batch each, energies through the wrapper and
    forces by ``torch.autograd.grad``), ``loss.backward(inputs=trainable)`` triggers the same gradient all-reduce as
    ``loss.backward()``: on both ranks and over two steps every weight gradient is the mean of the two halves'
    single-process gradients (#800). So it is for both passes of ``OneShift`` with the wrapper (#1073)."""
    import socket

    import torch.multiprocessing as mp

    path = str(tmp_path / "residual.tmace")
    variant_export("residual").save(path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.start_processes(_ddp_worker, args=(2, port, path, str(tmp_path)), nprocs=2, start_method="spawn")
    net, halves = _ddp_setup(path)
    trainable = tuple(p for p in net.parameters() if p.requires_grad)
    ranks = [np.load(tmp_path / f"rank{r}.npz") for r in range(2)]
    for step in range(2):
        alone = []
        for rank in range(2):
            net.zero_grad(set_to_none=True)
            _ddp_losses(lambda *a: net(*a), halves[rank], rank, step).backward()
            alone.append(torch.cat([p.grad.flatten() for p in trainable]))
        mean = (alone[0] + alone[1]) / 2
        for rank in range(2):
            for restrict in (0, 1):
                _same_gradient(torch.from_numpy(ranks[rank][f"{restrict}_{step}"]), mean, (rank, restrict, step))
    alone = [_shifted_steps(net, net, halves[rank], rank) for rank in range(2)]
    for step in range(2):
        mean = (alone[0][step] + alone[1][step]) / 2
        for rank in range(2):
            _same_gradient(torch.from_numpy(ranks[rank][f"shift_{step}"]), mean, (rank, "shift", step))


# ------------------------------------------------------------- the gradient from two first-order passes (#1073)

SHIFTED = {  # variant, keywords of the module, features
    "residual": ("residual", {}, None),
    "density": ("density", dict(train_density_norm=True, train_e0=True), None),
    "embedding": ("embedding", {}, {k: np.asarray(v) for k, v in FEATURES.items()}),
}


def _targets(net, args, features=None):
    """An energy, force and stress loss with errors of 0.05 eV, 0.1 eV/A and 1 eV, on three systems."""
    gen = torch.Generator().manual_seed(8)
    refs = [t.detach() + scale * torch.randn(t.shape, generator=gen, dtype=t.dtype) for t, scale in
            zip(net.energy_forces_strain(*args, features=features, create_graph=False), (0.05, 0.1, 1.0))]
    return lambda *found: sum(w * (a - b).square().mean() for a, b, w in zip(found, refs, (1.0, 10.0, 0.01)))


def _flat(net):
    return torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad and p.grad is not None])


@pytest.mark.parametrize("name", list(SHIFTED))
def test_one_shift_averages_to_the_central_difference(name):
    """The mean of the estimates with all signs swapped is the central difference of the weight gradient, evaluated
    here term by term, in float64: ``a [G(+h) + G(-h)] / 2 + [G(+h) - G(-h)] / (2 h)`` for each system, with ``G(h)`` at
    the positions moved by ``h v`` and strained by ``h u``. Its distance from the exact gradient falls as ``h^2``, that
    of one estimate as ``h``, and the loss is the exact one."""
    variant, options, features = SHIFTED[name]
    program = variant_export(variant)
    _, _, args = _graph(program, sample_structures())
    net = TrainableProgram(program, **options)
    net.weights[next(iter(net.weights))].requires_grad_(False)
    trainable = [p for p in net.parameters() if p.requires_grad]
    loss_fn = _targets(net, args, features)
    pos, species, system, sender, receiver, shifts, n = args
    found = net.energy_forces_strain(*args, features=features)
    loss = loss_fn(*found)
    a, minus_v, u = torch.autograd.grad(loss, found, retain_graph=True)
    net.zero_grad(set_to_none=True)
    loss.backward(inputs=trainable)
    exact = _flat(net)
    largest = max(float(minus_v[system == i].norm(dim=1).max()) + program.meta["r_max"] * float(u[i].norm())
                  for i in range(n))
    signs = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
    errors = []
    for step in (0.01, 0.005):
        estimates = []
        for flip in (1.0, -1.0):
            shift = OneShift(net, step=step, strain=True)
            shift._signs = lambda n, like, flip=flip: flip * signs
            net.zero_grad(set_to_none=True)
            got = shift.backward(loss_fn, *args, features=features)
            assert not got.requires_grad and float(got) == pytest.approx(float(loss), rel=1e-12)
            estimates.append(_flat(net))
        h = step / largest
        central = 0.0
        for sign in (1.0, -1.0):
            moved, strain = pos - sign * h * minus_v, sign * h * u[system.long()]
            energy = net(moved + torch.einsum("ni,nij->nj", moved, strain), species, system, sender, receiver,
                         shifts + torch.einsum("ei,eij->ej", shifts, strain[sender.long()]), n, features=features)
            net.zero_grad(set_to_none=True)
            (energy * (a / 2 + sign / (2 * h))).sum().backward(inputs=trainable)
            central = central + _flat(net)
        mean = (estimates[0] + estimates[1]) / 2
        assert (mean - central).norm() < 1e-9 * exact.norm()
        errors.append([float((g - exact).norm() / exact.norm()) for g in (mean, estimates[0])])
    (both, one), (both_half, one_half) = errors
    assert both < 1e-3 and one < 0.1
    assert both / both_half == pytest.approx(4.0, rel=0.05) and one / one_half == pytest.approx(2.0, rel=0.05)


def test_one_shift_state_addresses_are_stable_and_checkpoints_are_independent():
    program = variant_export("residual")
    net = TrainableProgram(program)
    args = _graph(program, sample_structures())[2]
    rng = torch.Generator().manual_seed(5)
    before = rng.get_state()
    shift = OneShift(net, generator=rng)

    def loss(e, f):
        return e.square().mean() + f.square().mean()

    shift._backward(loss, *args, prime=True)
    assert torch.equal(before, rng.get_state())
    assert all(p.grad is None for p in net.parameters())
    addresses = shift._size.data_ptr(), shift._limited.data_ptr()
    saved = shift.state_dict()
    original = saved["size"].clone()
    shift.backward(lambda e, f: 20 * loss(e, f), *args)
    assert (shift._size.data_ptr(), shift._limited.data_ptr()) == addresses
    assert shift.limited > 0 and shift._size > original
    assert torch.equal(saved["size"], original) and saved["limited"] == 0
    shift.load_state_dict(saved)
    shift.backward(lambda e, f: 10 * loss(e, f), *args)
    assert torch.equal(saved["size"], original) and saved["limited"] == 0


def test_one_shift_adds_to_the_gradients_like_backward():
    """A loss of the energies alone moves nothing and gives the exact gradient, also of ``e0``. Gradients add up over
    batches; a penalty on the weights enters once and exactly; the inputs of the batch get no gradient; and losses of
    the forces or the strain derivatives alone work, in float32 too."""
    program = variant_export("residual")
    net = TrainableProgram(program, train_e0=True)
    parts = [_graph(program, s)[2] for s in (sample_structures()[:2], sample_structures()[2:])]
    shift = OneShift(net, strain=True)
    for args in parts:
        (3.0 * net(*args).square().mean() + 0.1 * sum(w.square().sum() for w in net.parameters())).backward()
    exact = _flat(net)
    net.zero_grad(set_to_none=True)
    for args in parts:
        pos, shifts = args[0].clone().requires_grad_(True), args[5].clone().requires_grad_(True)
        shift.backward(lambda e, f, g: 3.0 * e.square().mean() + 0.1 * sum(w.square().sum() for w in net.parameters()),
                       pos, *args[1:5], shifts, args[6], inputs=net.prepare_inputs(args[2], args[6]))
        assert pos.grad is None and shifts.grad is None
    _same_gradient(_flat(net), exact, "energy")
    assert shift.limited == 0
    for dtype in (torch.float64, torch.float32):
        net = TrainableProgram(program).to(dtype=dtype)
        args = [a.to(dtype) if torch.is_tensor(a) and a.is_floating_point() else a for a in parts[0]]
        for loss_fn in (lambda e, f, g: f.square().sum(), lambda e, f, g: g.square().sum()):
            net.zero_grad(set_to_none=True)
            loss_fn(*net.energy_forces_strain(*args)).backward()
            exact = _flat(net)
            mean = 0.0
            for sign in (1.0, -1.0):
                shift = OneShift(net, step=0.003, strain=True)
                shift._signs = lambda n, like, sign=sign: sign * torch.ones(n, dtype=like.dtype)
                net.zero_grad(set_to_none=True)
                shift.backward(loss_fn, *args)
                mean = mean + _flat(net) / 2
            assert mean.dtype == dtype and (mean - exact).norm() < 1e-3 * exact.norm()


class _Wrapper:
    """A wrapper with the module as ``module``, like ``DistributedDataParallel``, that keeps the last positions."""

    def __init__(self, net):
        self.module = net

    def __call__(self, positions, *args, **kw):
        self.positions = positions.detach()
        return self.module(positions, *args, **kw)


def test_one_shift_moves_the_atoms_by_the_step_and_holds_outliers_back():
    """The step belongs to the largest force error of the earlier batches: a batch like them moves an atom by ``step``
    at most, one with three times the error by three steps, and the expected error falls by a tenth per call. A system
    that would move further than ``limit`` steps moves that far, its gradient shrinks in proportion and ``limited``
    counts it."""
    program = variant_export("residual")
    net = TrainableProgram(program)
    _, _, args = _graph(program, sample_structures())
    system = args[2].long()
    f = net.energy_forces(*args, create_graph=False)[1]
    noise = torch.randn(f.shape, generator=torch.Generator().manual_seed(1), dtype=f.dtype)
    noise /= torch.stack([noise[system == i].norm(dim=1).max() for i in range(3)])[system][:, None]
    wrapped, step = _Wrapper(net), 1e-3
    shift = OneShift(wrapped, step=step, limit=4.0)

    def moves(*errors):  # the largest force error in each system
        error = torch.tensor(errors, dtype=f.dtype)[system][:, None] * noise
        net.zero_grad(set_to_none=True)
        shift.backward(lambda _, forces: (forces - f + error).square().sum() / 2, *args)
        moved = (wrapped.positions - args[0]).norm(dim=1)
        return [float(moved[system == i].max()) / step for i in range(3)]

    assert moves(1.0, 0.5, 0.25) == pytest.approx([1.0, 0.5, 0.25], rel=1e-9)
    assert moves(3.0, 0.5, 0.25) == pytest.approx([3.0, 0.5, 0.25], rel=1e-9)
    assert moves(0.3, 0.3, 0.3) == pytest.approx([0.1, 0.1, 0.1], rel=1e-9)
    assert moves(2.7, 2.7, 2.7) == pytest.approx([1.0, 1.0, 1.0], rel=1e-9) and shift.limited == 0
    saved, mean = shift.state_dict(), 0.0
    for sign in (1.0, -1.0):
        shift.load_state_dict(saved)
        shift._signs = lambda n, like, sign=sign: sign * torch.ones(n, dtype=like.dtype)
        assert moves(2.7, 2.7, 270.0) == pytest.approx([1.0, 1.0, 4.0], rel=1e-9) and shift.limited == 1
        mean = mean + _flat(net) / 2
    assert moves(270.0, 0.0, 0.0) == pytest.approx([1.0, 0.0, 0.0], rel=1e-9)
    net.zero_grad(set_to_none=True)
    share = torch.tensor([2.7, 2.7, 270.0 * 4 / 100], dtype=f.dtype)[system][:, None]
    (net.energy_forces(*args)[1] * share * noise).sum().backward()
    assert (mean - _flat(net)).norm() < 1e-3 * _flat(net).norm()


def test_one_shift_resumes_and_refuses(tmp_path):
    """A run resumed from ``state_dict`` gives the gradients of an unbroken one, and the first batch's loss is evaluated
    twice. A loss that is not finite leaves the expected size alone. Float32 with TF32 matrix products and bad options
    are refused."""
    program = variant_export("residual")
    _, _, args = _graph(program, sample_structures())
    net = TrainableProgram(program)
    calls = []

    def loss_fn(e, f, scale=1.0):
        calls.append(scale)
        return scale * (e.square().mean() + f.square().mean())

    def gradient(shift, scale=1.0):
        net.zero_grad(set_to_none=True)
        shift.generator = torch.Generator().manual_seed(3)
        shift.backward(lambda e, f: loss_fn(e, f, scale), *args)
        return _flat(net)

    whole, first = OneShift(net), OneShift(net)
    gradient(whole), gradient(first)
    assert len(calls) == 4
    torch.save(first.state_dict(), tmp_path / "shift.pt")
    second = OneShift(net)
    second.load_state_dict(torch.load(tmp_path / "shift.pt", weights_only=True))
    _same_gradient(gradient(second, 0.5), gradient(whole, 0.5), "resumed")
    assert len(calls) == 6
    assert not torch.isfinite(gradient(whole, float("nan"))).all()
    assert torch.isfinite(gradient(whole)).all() and whole.limited == 0

    single = TrainableProgram(program).float()
    small = [a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args]
    matmul = torch.backends.cuda.matmul
    switches = [(torch.set_float32_matmul_precision, "high", "highest"),
                (functools.partial(setattr, matmul, "allow_tf32"), True, False)]
    if hasattr(matmul, "fp32_precision"):  # PyTorch 2.9
        switches.append((functools.partial(setattr, matmul, "fp32_precision"), "tf32", "none"))
    for switch, on, off in switches:
        switch(on)
        try:
            with pytest.raises(ValueError, match="TF32"):
                OneShift(single).backward(loss_fn, *small)
            gradient(OneShift(net))
        finally:
            switch(off)
        OneShift(single).backward(loss_fn, *small)
    with pytest.raises(ValueError, match="not both"):
        OneShift(net).backward(loss_fn, *args, features={}, inputs={})
    for bad in (dict(step=0.0), dict(step=float("nan")), dict(limit=0.5)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            OneShift(net, **bad)


def test_training_with_one_shift_ends_like_training_with_exact_gradients():
    """Sixty Adam steps towards another model's energies and forces lower the loss a hundredfold, to within 20% of where
    exact gradients take it."""
    program = variant_export("residual")
    teacher, gen = TrainableProgram(program), torch.Generator().manual_seed(4)
    with torch.no_grad():
        for w in teacher.parameters():
            w.mul_(1 + 0.1 * torch.randn(w.shape, generator=gen, dtype=w.dtype))
    batches = []
    for i in range(6):
        structures = [a.copy() for a in sample_structures()[1:]]
        for a in structures:
            a.rattle(0.05, seed=10 + i)
        args = _graph(program, structures)[2]
        batches.append((args, [t.detach() for t in teacher.energy_forces(*args, create_graph=False)]))

    def train(estimate):
        net = TrainableProgram(program)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        shift = OneShift(net, generator=torch.Generator().manual_seed(0))
        losses = []
        for args, (e_ref, f_ref) in batches * 11:  # the last round only evaluates the losses
            def loss_fn(e, f, e_ref=e_ref, f_ref=f_ref):
                return (e - e_ref).square().mean() + 10 * (f - f_ref).square().mean()

            opt.zero_grad(set_to_none=True)
            if len(losses) >= 60 or not estimate:
                loss = loss_fn(*net.energy_forces(*args))
                loss.backward()
            else:
                loss = shift.backward(loss_fn, *args)
            if len(losses) < 60:
                opt.step()
            losses.append(float(loss))
        return losses[0], np.mean(losses[60:])

    (start, exact), (_, estimated) = train(False), train(True)
    assert exact < start / 100 and estimated < 1.2 * exact


def test_one_shift_signs():
    """Half of the signs are positive, or one more or less of an odd number, and each system's sign is fair."""
    shift = OneShift(None, generator=torch.Generator().manual_seed(0))
    for n in (1, 2, 5, 8):
        signs = torch.stack([shift._signs(n, torch.zeros((), dtype=torch.float64)) for _ in range(2000)])
        assert set(signs.unique().tolist()) == {-1.0, 1.0} and signs.sum(1).abs().max() == n % 2
        assert signs.mean(0).abs().max() < 4 / 2000 ** 0.5


def _conformers(m, seed=0):
    """``m`` rattled copies of one structure from the sample set: one composition."""
    base = sample_structures()[0]
    out = []
    for i in range(m):
        at = base.copy()
        at.rattle(0.05, seed=seed + i)
        out.append(at)
    return out


def test_centred_energy_mse_is_unbiased_for_the_training_set_variance():
    """Averaged over every batch of b distinct structures out of M, the loss is the training set's residual
    variance, which is the energy MSE at the best intercept; the whole set as one batch gives it exactly; a
    constant added to the references changes nothing; without ``population`` the factor is b / (b - 1) (#805)."""
    import itertools

    gen = torch.Generator().manual_seed(805)
    m, b = 7, 3
    e = torch.randn(m, generator=gen, dtype=torch.float64)
    ref = e + 0.2 * torch.randn(m, generator=gen, dtype=torch.float64) - 1234.5
    r = e - ref
    variance = (r - r.mean()).square().mean()
    best = min((r - c).square().mean() for c in torch.linspace(float(r.mean()) - 1e-3, float(r.mean()) + 1e-3, 201))
    assert float(variance) == pytest.approx(float(best), rel=1e-6, abs=0)
    batches = [list(c) for c in itertools.combinations(range(m), b)]
    mean = sum(centred_energy_mse(e[i], ref[i], population=m) for i in batches) / len(batches)
    assert float(mean) == pytest.approx(float(variance), rel=1e-13)
    assert float(centred_energy_mse(e, ref, population=m)) == pytest.approx(float(variance), rel=1e-13)
    i = batches[5]
    shifted = centred_energy_mse(e[i], ref[i] + 1e4, population=m)
    assert float(shifted) == pytest.approx(float(centred_energy_mse(e[i], ref[i], population=m)), rel=1e-9)
    rb = r[i] - r[i].mean()
    assert float(centred_energy_mse(e[i], ref[i])) == pytest.approx(float(rb.square().mean()) * b / (b - 1),
                                                                     rel=1e-13)


def test_centred_energy_mse_with_unequal_sampling_probabilities():
    """Batches drawn with replacement with unequal probabilities p (#805, box 2). With importance weights 1 / p the
    exact expectation over every batch approaches the training set's variance as b grows (the bias is of order
    1 / b); without them it is the sampler-weighted variance at every b. Uniform weights give the unweighted loss,
    the weights' scale and a constant added to the references change nothing, and on one batch the gradient is that
    of the weighted energy MSE at its best intercept, times the correction."""
    import itertools

    gen = torch.Generator().manual_seed(805)
    m = 5
    e = torch.randn(m, generator=gen, dtype=torch.float64)
    ref = e + 0.2 * torch.randn(m, generator=gen, dtype=torch.float64) - 1234.5
    r = e - ref
    variance = float((r - r.mean()).square().mean())
    p = torch.tensor([0.4, 0.3, 0.15, 0.1, 0.05], dtype=torch.float64)
    sampler_variance = float((p * (r - (p * r).sum()).square()).sum())
    bias = []
    for b in (3, 6):
        weighted = unweighted = 0.0
        for t in itertools.product(range(m), repeat=b):
            i = list(t)
            prob = float(p[i].prod())
            weighted += prob * float(centred_energy_mse(e[i], ref[i], weights=1 / p[i]))
            unweighted += prob * float(centred_energy_mse(e[i], ref[i]))
        assert unweighted == pytest.approx(sampler_variance, rel=1e-12)
        bias.append(abs(weighted / variance - 1))
    assert abs(sampler_variance / variance - 1) > 0.2  # the case is one where the weights matter
    assert bias[1] < 0.6 * bias[0] and bias[1] < 0.07
    i = [0, 0, 1, 3, 4, 2, 1]
    w = 1 / p[i]
    loss = centred_energy_mse(e[i], ref[i], weights=w)
    assert float(centred_energy_mse(e[i], ref[i], weights=torch.ones(7, dtype=torch.float64))) == pytest.approx(
        float(centred_energy_mse(e[i], ref[i])), rel=1e-13)
    assert float(centred_energy_mse(e[i], ref[i], weights=37.0 * w)) == pytest.approx(float(loss), rel=1e-13)
    assert float(centred_energy_mse(e[i], ref[i] + 1e4, weights=w)) == pytest.approx(float(loss), rel=1e-9)
    x = e[i].clone().requires_grad_(True)
    centred_energy_mse(x, ref[i], weights=w).backward()
    y = e[i].clone().requires_grad_(True)
    wn = w / w.sum()
    c = (wn * (ref[i] - y)).sum().detach()  # the intercept minimising the weighted MSE, held fixed
    ((wn * (y + c - ref[i]).square()).sum() / (1 - wn.square().sum())).backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-9, atol=1e-12)


def test_centred_energy_mse_gives_the_weight_gradient_of_the_best_intercept_objective():
    """Through a model, on conformers of one structure: the whole training set as one batch gives the weight
    gradient of the energy MSE with the intercept minimised explicitly (and held at its optimum), and shifting the
    references by a large constant, or casting them to float32 after subtracting their training mean, changes
    neither (#805)."""
    program = variant_export("residual")
    net = TrainableProgram(program)
    params = tuple(p for p in net.parameters() if p.requires_grad)
    _, _, args = _graph(program, _conformers(5))
    with torch.no_grad():
        e0 = net(*args)
    gen = torch.Generator().manual_seed(5)
    ref = e0 + 0.05 * torch.randn(e0.shape, generator=gen, dtype=e0.dtype) - 5000.0

    def grads(loss_of):
        net.zero_grad(set_to_none=True)
        loss_of(net(*args)).backward(inputs=params)
        return [p.grad.clone() for p in params]

    def explicit(e):
        c = (ref - e).mean().detach()  # the intercept that minimises the MSE, held fixed
        return (e + c - ref).square().mean()

    want = grads(explicit)
    got = grads(lambda e: centred_energy_mse(e, ref, population=5))
    shifted = grads(lambda e: centred_energy_mse(e, ref + 1e6, population=5))
    for i, (a, b, c) in enumerate(zip(got, want, shifted)):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)  # rounding of the -5000 eV offset
        torch.testing.assert_close(c, b, rtol=1e-6, atol=1e-8)
    net32 = TrainableProgram(program).to(torch.float32)
    args32 = (args[0].float(), *args[1:5], args[5].float(), args[6])
    ref32 = (ref - ref.mean()).float()  # the training mean subtracted in float64, then cast
    loss32 = centred_energy_mse(net32(*args32), ref32, population=5)
    assert float(loss32) == pytest.approx(float(explicit(net(*args))), rel=1e-3)


def test_centred_energy_mse_refusals():
    """One structure, a population smaller than the batch, mismatched shapes, bad weights or weights with a
    population, and mixed compositions are refused; species and system of one composition pass (#805)."""
    e = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="at least two structures"):
        centred_energy_mse(e[:1], e[:1])
    with pytest.raises(ValueError, match="one shape"):
        centred_energy_mse(e, e[:2])
    with pytest.raises(ValueError, match="one shape"):
        centred_energy_mse(e[None], e[None])
    for population in (2, 3.0, True, None):
        if population is None:
            centred_energy_mse(e, e, population=population)
            continue
        with pytest.raises(ValueError, match="population must be an integer"):
            centred_energy_mse(e, e, population=population)
    species = torch.tensor([0, 1, 1, 0, 1, 1, 1, 0, 1])
    system = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    centred_energy_mse(e, e, population=3, species=species, system=system)
    with pytest.raises(ValueError, match="differ in composition"):
        centred_energy_mse(e, e, species=torch.tensor([0, 1, 1, 0, 1, 1, 1, 1, 1]), system=system)
    with pytest.raises(ValueError, match="together"):
        centred_energy_mse(e, e, species=species)
    w = torch.ones(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="not both"):
        centred_energy_mse(e, e, population=3, weights=w)
    for bad in (torch.ones(2), torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, -1.0, 1.0]),
                torch.tensor([1.0, float("nan"), 1.0]), torch.tensor([1.0, float("inf"), 1.0])):
        with pytest.raises(ValueError, match="positive finite importance weights"):
            centred_energy_mse(e, e, weights=bad)
    with pytest.raises(ValueError, match="at least two structures"):
        centred_energy_mse(e[:1], e[:1], weights=w[:1])  # a singleton is never fitted silently, weighted or not
    with pytest.raises(ValueError, match="system indices below 2"):
        centred_energy_mse(e[:2], e[:2], species=species, system=system)
    _, g, args = _graph(variant_export("residual"), _conformers(3))
    centred_energy_mse(e, e, species=args[1], system=args[2])
    _, g, args = _graph(variant_export("residual"), sample_structures()[:3])
    if len({tuple(sorted(a.numbers)) for a in sample_structures()[:3]}) > 1:
        with pytest.raises(ValueError, match="differ in composition"):
            centred_energy_mse(e, e, species=args[1], system=args[2])



# elements= (#801): the variants span H, C and O; the data below has H and O only
COMPACT = {"residual": ({}, None), "nonlinear_mixed": ({}, None), "agnesi_zbl": ({}, None),
           "att_mixed": ({}, None), "agnostic": ({}, None), "soft_transform": ({}, None), "embedding": ({}, "features"),
           "bias_readout_multihead": (dict(heads="all"), "heads")}


def _compact_case(name):
    export_kw, extra = COMPACT[name]
    program = variant_export(name, **export_kw)
    structures = sample_structures(zs=(1, 8))
    features = None
    if extra == "features":
        features = {k: np.asarray(v)[: len(structures)] for k, v in FEATURES.items()}
    elif extra == "heads":
        features = {"head": ["b", "a", "c"][: len(structures)]}
    return program, structures, features


def _adam_steps(net, batches, steps=3):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(steps):
        args, features = batches[step % len(batches)]
        opt.zero_grad(set_to_none=True)
        _loss(net, args, features, seed=step).backward()
        opt.step()
    return net


@pytest.mark.parametrize("name", list(COMPACT))
def test_compact_element_rows_train_like_the_dense_module(name):
    """With ``elements=`` only the rows of the data's elements are parameters: energies, forces and every weight
    gradient equal the dense module's (whose gradient on the other rows is zero), Adam steps give the same exported
    program, the other rows come back bit for bit and the engine reloads it."""
    program, structures, features = _compact_case(name)
    dense = TrainableProgram(program, train_e0=True)
    compact = TrainableProgram(program, train_e0=True, elements=[8, 1, 8])
    assert compact.active_numbers == [1, 8] and compact.element_rows.tolist() == [0, 2]
    assert sum(p.numel() for p in compact.parameters()) < sum(p.numel() for p in dense.parameters())
    assert compact.element_shapes, name
    _, _, args = _graph(program, structures)
    e_d, f_d = dense.energy_forces(*args, features=features)
    e_c, f_c = compact.energy_forces(*args, features=features)
    torch.testing.assert_close(e_c, e_d, rtol=1e-13, atol=1e-12)
    torch.testing.assert_close(f_c, f_d, rtol=1e-13, atol=1e-12)
    _loss(dense, args, features).backward()
    _loss(compact, args, features).backward()
    e0 = {op.params["e0"] for op in program.ops if op.op == "energy"}

    def by_element(key, a):  # the module's view: (heads, element, rest) for e0, (1, element, rest) otherwise
        return a.reshape(-1, 3, 1) if compact.tensor_names[key] in e0 else a.reshape(1, 3, -1)
    for key, p in compact.weights.items():
        g = dense.weights[key].grad
        if key in compact.element_shapes:
            g = by_element(key, g)
            assert float(g[:, 1].abs().max()) == 0.0, key  # carbon rows: no gradient from H/O data
            g = g[:, [0, 2]]
        _same_gradient(p.grad, g.reshape(p.shape), key)
    # a selected element absent from some steps keeps its Adam moments, as in the dense module
    _, _, only_h = _graph(program, [structures[0][[a.number == 1 for a in structures[0]]] or structures[0]])
    hf = None if features is None else {k: v[:1] for k, v in features.items()}
    batches = [(args, features), (only_h, hf)]
    out_d = _adam_steps(TrainableProgram(program, train_e0=True), batches).to_program()
    out_c = _adam_steps(TrainableProgram(program, train_e0=True, elements=[1, 8]), batches).to_program()
    for tensor, value in out_c.tensors.items():
        np.testing.assert_allclose(value, out_d.tensors[tensor], rtol=0, atol=1e-13, err_msg=tensor)
    for key in compact.element_shapes:  # the carbon rows are the program's, bit for bit
        tensor = compact.tensor_names[key]
        np.testing.assert_array_equal(by_element(key, np.asarray(out_c.tensors[tensor]))[:, 1],
                                      by_element(key, np.asarray(program.tensors[tensor]))[:, 1])
    tm, g, _ = _graph(out_c, structures)
    ref = tm.compute_graph(g, features=features)
    e, f = TrainableProgram(out_c).energy_forces(*args, features=features)
    _close(ref["energy"], ref["forces"], e, f, np.bincount(g.system))


def test_compact_element_rows_policy():
    """A graph with an element outside ``elements`` is refused, as are elements the model lacks; the selection is in
    the state dict and a state trained on other elements is refused; float32 works."""
    program, structures, _ = _compact_case("residual")
    net = TrainableProgram(program, elements=[1, 8])
    _, _, mixed = _graph(program, sample_structures())  # has carbon
    with pytest.raises(ValueError, match="trains only"):
        net(*mixed)
    for bad in ([2], []):
        with pytest.raises(ValueError, match="elements"):
            TrainableProgram(program, elements=bad)
    state = net.state_dict()
    assert state["element_rows"].tolist() == [0, 2] and not any(k.startswith("_template") for k in state)
    again = TrainableProgram(program, elements=[8, 1])
    again.load_state_dict(state)
    with pytest.raises(ValueError, match="trained on the elements"):
        TrainableProgram(program, elements=[1, 6]).load_state_dict(state)
    with pytest.raises(RuntimeError):
        TrainableProgram(program).load_state_dict(state)
    _, _, args = _graph(program, structures)
    def to32(a):
        return tuple(x.to(torch.float32) if torch.is_tensor(x) and x.is_floating_point() else x for x in a)
    e32 = net.to(torch.float32)(*to32(args))
    ref32 = TrainableProgram(program).to(torch.float32)(*to32(args))
    torch.testing.assert_close(e32, ref32, rtol=1e-6, atol=1e-5)


# Train-only, rank-aware per-element energy offsets (CompositionOffsets, #805)


def test_one_composition_is_the_mean_residual():
    """One composition: rank 1, and the offset of every structure is the mean training residual."""
    rng = np.random.default_rng(0)
    N = np.tile([2.0, 6.0, 1.0], (20, 1))
    r = 3.7 + 0.01 * rng.normal(size=20)
    fit = CompositionOffsets(N, r)
    assert fit.rank == 1
    np.testing.assert_allclose(fit(N[:3]), r.mean(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fit.rms, r.std(), rtol=1e-12)
    with pytest.raises(ValueError, match="outside the span"):
        fit([[2.0, 6.0, 2.0]])  # another composition: its offset is not identified by one composition


def test_mixed_compositions_recover_element_offsets_and_keep_reaction_energies():
    """Full-rank compositions recover the per-element offsets exactly; a rank-deficient set (every structure AB2
    multiples plus C) fits its identified directions, leaves the rest at zero (least norm) and refuses compositions
    outside its span; atom-conserving energy differences are unchanged by the correction."""
    rng = np.random.default_rng(1)
    w = np.array([-1.5, 0.25, 3.0])
    N = rng.integers(1, 9, size=(40, 3)).astype(float)
    r = N @ w + 1e-3 * rng.normal(size=40)
    fit = CompositionOffsets(N, r)
    assert fit.rank == 3
    np.testing.assert_allclose(fit.weights, w, atol=1e-3)
    # rank 2: A and B always in ratio 1:2
    k = rng.integers(1, 5, size=30).astype(float)
    c = rng.integers(0, 4, size=30).astype(float)
    N2 = np.stack([k, 2 * k, c], axis=1)
    r2 = N2 @ w
    fit2 = CompositionOffsets(N2, r2)
    assert fit2.rank == 2
    np.testing.assert_allclose(fit2(N2), r2, atol=1e-10)
    np.testing.assert_allclose(fit2.weights @ np.array([2.0, -1.0, 0.0]), 0.0, atol=1e-12)  # least norm
    np.testing.assert_allclose(fit2([[3.0, 6.0, 5.0]]), [[3.0, 6.0, 5.0]] @ w, atol=1e-10)
    with pytest.raises(ValueError, match="outside the span"):
        fit2([[1.0, 1.0, 0.0]])
    # a reaction A + 2 B -> AB2 conserves atoms: its energy is unchanged by the per-element correction
    reactants, product = np.array([[1.0, 0, 0], [0, 2.0, 0]]), np.array([[1.0, 2.0, 0]])
    e_react, e_prod = np.array([-3.0, -5.0]), np.array([-9.0])
    fit3 = CompositionOffsets(np.vstack([reactants, product, N]), rng.normal(size=43))
    before = e_prod.sum() - e_react.sum()
    after = (e_prod + fit3(product)).sum() - (e_react + fit3(reactants)).sum()
    np.testing.assert_allclose(after, before, atol=1e-12)


def test_counts_from_a_batch_graph_and_refusals():
    species = torch.tensor([0, 1, 1, 2, 0, 0, 1])
    system = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(composition_counts(species, system, 2, 4), [[1, 2, 1, 0], [2, 1, 0, 0]])
    with pytest.raises(ValueError, match="expected counts"):
        CompositionOffsets(np.ones((3, 2)), np.ones(2))
    fit = CompositionOffsets(np.ones((3, 2)), np.ones(3))
    with pytest.raises(ValueError, match="columns"):
        fit(np.ones((1, 3)))
    zero = CompositionOffsets(np.zeros((2, 2)), np.ones(2))
    assert zero.rank == 0 and not zero.weights.any()

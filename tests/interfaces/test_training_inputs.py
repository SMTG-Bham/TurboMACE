"""Prepared inputs and padded edges for replayed training steps (turbomace.training.prepare_inputs,
turbomace.training_graph.pad_edges, #802)."""

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram
from turbomace.training_graph import GraphedStep, pad_edges


def _batch(program, structures):
    tm = load(program, radial="exact")
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    return dict(positions=t(g.positions, torch.float64), species=t(g.species), system=t(g.system),
                sender=t(g.sender), receiver=t(g.receiver), shifts=t(g.shifts, torch.float64)), g.n_systems, tm.r_max


def _ef(net, b, n, **kw):
    e, f = net.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"], b["shifts"], n,
                             **kw)
    grads = torch.autograd.grad((e ** 2).sum() + (f ** 2).sum(), list(net.weights.values()), allow_unused=True)
    return e.detach(), f.detach(), grads


@pytest.mark.parametrize("variant,features", [("residual", None), ("embedding", None),
                                              ("bias_readout_multihead", {"head": ["b", "a", "c"]})])
def test_prepared_inputs_give_the_features_path(variant, features):
    """``forward(..., inputs=prepare_inputs(...))`` is the ``features`` path exactly (joint embedding, heads), and
    giving both is refused."""
    program = variant_export(variant, heads="all" if features else None)
    b, n, _ = _batch(program, sample_structures())
    net = TrainableProgram(program)
    e0, f0, g0 = _ef(net, b, n, features=features)
    inputs = net.prepare_inputs(b["system"], n, features)
    assert all(v is None or v.device == torch.device("cpu") for v in inputs.values())
    e1, f1, g1 = _ef(net, b, n, inputs=inputs)
    torch.testing.assert_close(e1, e0, rtol=1e-13, atol=1e-13)  # CPU reductions vary at 1e-15 between calls
    torch.testing.assert_close(f1, f0, rtol=1e-12, atol=1e-13)
    for a, c in zip(g0, g1):
        assert (a is None) == (c is None)
        if a is not None:
            torch.testing.assert_close(c, a, rtol=1e-11, atol=1e-12)
    with pytest.raises(ValueError, match="not both"):
        _ef(net, b, n, inputs=inputs, features=features or {})


@pytest.mark.parametrize("variant", ["residual", "agnesi_zbl", "no_apply_cutoff", "density", "att_mixed",
                                     "soft_transform", "gaussian_basis", "embedding"])
def test_padded_edges_change_nothing(variant):
    """Edges added by ``pad_edges`` (atom 0 to itself, shift 2 r_max) leave energies, forces and every weight gradient
    of a force loss unchanged, for every radial transform and basis, ZBL, attention, density normalisation and
    models without the cutoff on the radial MLP; a batch with too many edges is refused."""
    program = variant_export(variant)
    b, n, r_max = _batch(program, sample_structures())
    net = TrainableProgram(program)
    e0, f0, g0 = _ef(net, b, n)
    p = pad_edges(b, b["sender"].shape[0] + 37, r_max)
    assert p["sender"].shape[0] == b["sender"].shape[0] + 37
    e1, f1, g1 = _ef(net, p, n)
    np.testing.assert_allclose(e1, e0, rtol=0, atol=1e-12 * max(1.0, float(e0.abs().max())))
    np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-12 * max(1.0, float(f0.abs().max())))
    for a, c in zip(g0, g1):
        if a is not None:
            np.testing.assert_allclose(c, a, rtol=0, atol=1e-11 * max(1.0, float(a.abs().max())))
    with pytest.raises(ValueError, match="more than"):
        pad_edges(b, b["sender"].shape[0] - 1, r_max)


def test_graphed_step_refuses_cpu_weights_and_non_capturable_optimisers():
    program = variant_export("residual")
    b, n, _ = _batch(program, sample_structures())
    net = TrainableProgram(program)
    with pytest.raises(ValueError, match="CUDA"):
        GraphedStep(net, torch.optim.Adam(net.parameters(), capturable=True), lambda e, f, s: e.sum(), b)
    if torch.cuda.is_available():
        net = net.to("cuda")
        with pytest.raises(ValueError, match="capturable"):
            GraphedStep(net, torch.optim.Adam(net.parameters()), lambda e, f, s: e.sum(),
                        {k: v.cuda() for k, v in b.items()})

"""A replayed CUDA-graph training step (turbomace.training_graph.GraphedStep, #802) trains as the eager step does:
same losses, energies, forces and weights after several batches of different geometry and edge count."""

import copy

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram
from turbomace.training_graph import GraphedStep, pad_edges

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def _batches(program, dtype, k=4):
    tm = load(program, radial="exact")
    out = []
    for seed in range(k):
        structures = sample_structures(seed=seed)
        g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device="cuda")  # noqa: E731
        rng = np.random.default_rng(seed)
        out.append(dict(positions=t(g.positions, dtype), species=t(g.species), system=t(g.system),
                        sender=t(g.sender), receiver=t(g.receiver), shifts=t(g.shifts, dtype),
                        energy=t(rng.normal(size=g.n_systems), dtype),
                        forces=t(rng.normal(size=(len(g.positions), 3)), dtype)))
    sizes = {b["positions"].shape for b in out}
    assert len(sizes) == 1, "the seeds must give batches of one atom count"
    e = max(b["sender"].shape[0] for b in out)
    return [pad_edges(b, e, tm.r_max) for b in out], g.n_systems


def _loss(e, f, b):
    return ((e - b["energy"]) ** 2).mean() + 10.0 * ((f - b["forces"]) ** 2).mean()


def _close(a, b, tol, msg=None):
    """Within ``tol`` of the larger magnitude: CUDA's atomic sums differ in order between the two runs, and the
    random structures give forces up to 1e9 eV/Angstrom (ZBL)."""
    torch.testing.assert_close(a, b, rtol=tol, atol=tol * max(1.0, float(b.abs().max())), msg=msg)


def _eager(net, opt, b, n, features):
    opt.zero_grad(set_to_none=True)
    e, f = net.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"], b["shifts"], n,
                             features=features)
    loss = _loss(e, f, b)
    loss.backward()
    opt.step()
    return loss.detach(), e.detach(), f.detach()


@pytest.mark.parametrize("variant,features", [("residual", None), ("agnesi_zbl", None), ("att", None),
                                              ("bias_readout_multihead", {"head": ["b", "a", "c"]})])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
def test_replayed_steps_train_as_the_eager_steps(variant, features, dtype):
    if variant == "att" and dtype == torch.float32:
        pytest.skip("the random attention model's force loss overflows float32 (NaN in the eager step too)")
    program = variant_export(variant, heads="all" if features else None)
    batches, n = _batches(program, dtype)
    assert len({b["sender"].shape[0] for b in batches}) == 1
    net_e = TrainableProgram(program).to("cuda", dtype)
    net_g = copy.deepcopy(net_e)
    opt_e = torch.optim.Adam(net_e.parameters(), lr=1e-3, capturable=True)
    opt_g = torch.optim.Adam(net_g.parameters(), lr=1e-3, capturable=True)
    tol = 1e-10 if dtype == torch.float64 else 1e-3
    step = GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, features=features, warmup=2)
    for _ in range(2):
        _eager(net_e, opt_e, batches[0], n, features)
    replays = batches[1:] + batches[:2]
    for b in replays:
        le, ee, fe = _eager(net_e, opt_e, b, n, features)
        lg = step(b)
        _close(lg, le, tol)
        _close(step.energy, ee, tol)
        _close(step.forces, fe, tol)
    for (k, a), c in zip(net_e.weights.items(), net_g.weights.values()):
        _close(c, a, tol, msg=k)
    assert float(opt_g.state[next(iter(net_g.parameters()))]["step"]) == 2 + len(replays)
    with pytest.raises(ValueError, match="shape"):
        step({**batches[0], "sender": batches[0]["sender"][:-1]})


def test_learning_rate_tensor_is_live_and_a_changed_float_rate_is_refused():
    """A tensor learning rate changed in place (by hand or by a scheduler) reaches the replayed step; a float rate is
    a constant of the recording, so changing it raises instead of training at the old rate; a non-capturable
    optimiser is refused."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64, k=2)
    net = TrainableProgram(program).to("cuda", torch.float64)
    lr = torch.tensor(1e-3, device="cuda", dtype=torch.float64)
    opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=True)
    step = GraphedStep(net, opt, _loss, batches[0], n_systems=n, warmup=1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    sched.step()
    assert opt.param_groups[0]["lr"] is lr and float(lr) == pytest.approx(5e-4)
    lr.fill_(0.0)
    before = [w.detach().clone() for w in net.weights.values()]
    step(batches[1])
    assert all(torch.equal(a, w) for a, w in zip(before, net.weights.values()))
    lr.fill_(1e-3)
    step(batches[1])
    assert any(not torch.equal(a, w) for a, w in zip(before, net.weights.values()))

    net2 = TrainableProgram(program).to("cuda", torch.float64)
    opt2 = torch.optim.Adam(net2.parameters(), lr=1e-3, capturable=True)
    step2 = GraphedStep(net2, opt2, _loss, batches[0], n_systems=n, warmup=1)
    step2(batches[1])
    opt2.param_groups[0]["lr"] = 1e-4
    with pytest.raises(ValueError, match="learning rate"):
        step2(batches[1])
    with pytest.raises(ValueError, match="capturable"):
        GraphedStep(net2, torch.optim.Adam(net2.parameters()), _loss, batches[0], n_systems=n)


def test_heads_can_change_per_replay_through_batch_inputs():
    """Batches carrying their own prepared inputs (here each structure's head) replay with those heads: the replayed
    steps match eager steps given the same heads as features; a batch without inputs, or with inputs of other names
    or shapes, is refused."""
    program = variant_export("bias_readout_multihead", heads="all")
    batches, n = _batches(program, torch.float64)
    heads = [["b", "a", "c"], ["a", "c", "b"], ["c", "c", "a"], ["a", "b", "b"]]
    net_e = TrainableProgram(program).to("cuda", torch.float64)
    net_g = copy.deepcopy(net_e)
    for b, h in zip(batches, heads):
        b["inputs"] = net_g.prepare_inputs(b["system"], n, {"head": h})
    opt_e = torch.optim.Adam(net_e.parameters(), lr=1e-3, capturable=True)
    opt_g = torch.optim.Adam(net_g.parameters(), lr=1e-3, capturable=True)
    step = GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, warmup=1)
    _eager(net_e, opt_e, batches[0], n, {"head": heads[0]})
    for b, h in zip(batches[1:], heads[1:]):
        le, ee, fe = _eager(net_e, opt_e, b, n, {"head": h})
        step(b)
        _close(step.energy, ee, 1e-10)
        _close(step.forces, fe, 1e-10)
    for a, c in zip(net_e.weights.values(), net_g.weights.values()):
        _close(c, a, 1e-10)
    with pytest.raises(ValueError, match="per-batch inputs"):
        step({k: v for k, v in batches[1].items() if k != "inputs"})
    with pytest.raises(ValueError, match="recorded inputs"):
        step({**batches[1], "inputs": {}})
    with pytest.raises(ValueError, match="not both"):
        GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, features={"head": heads[0]})


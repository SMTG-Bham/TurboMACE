"""A replayed CUDA-graph training step (turbomace.training_graph.GraphedStep, #802) trains as the eager step does:
same losses, energies, forces and weights after several batches of different geometry and edge count; and through a
training run's events (validation, schedules, checkpoints, a second shape, accumulation, skipped steps), with changes
the recording cannot follow refused."""

import copy

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram
from turbomace.training_graph import GraphedStep, GraphedSteps, pad_edges

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def _batches(program, dtype, k=4, pick=slice(None), zs=(1, 6, 8)):
    tm = load(program, radial="exact")
    out = []
    for seed in range(k):
        structures = sample_structures(zs=zs, seed=seed)[pick]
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



def _pair(program, dtype=torch.float64, tensor_lr=False):
    """Two equal modules with their own capturable Adam: one trained eagerly, one by replay."""
    net_e = TrainableProgram(program).to("cuda", dtype)
    net_g = copy.deepcopy(net_e)

    def adam(net):
        lr = torch.tensor(1e-3, device="cuda", dtype=dtype) if tensor_lr else 1e-3
        return torch.optim.Adam(net.parameters(), lr=lr, capturable=True)
    return net_e, adam(net_e), net_g, adam(net_g)


def _same_training(net_e, opt_e, net_g, opt_g, tol=1e-10):
    """The same weights and the same Adam state (step count, both moments)."""
    for (k, a), c in zip(net_e.weights.items(), net_g.weights.values()):
        _close(c, a, tol, msg=k)
    for (k, p), q in zip(net_e.weights.items(), net_g.weights.values()):
        se, sg = opt_e.state[p], opt_g.state[q]
        assert se.keys() == sg.keys() == {"step", "exp_avg", "exp_avg_sq"}, k
        assert float(se["step"]) == float(sg["step"]), k
        for m in ("exp_avg", "exp_avg_sq"):
            _close(sg[m], se[m], tol, msg=f"{k} {m}")


@pytest.mark.parametrize("change", ["dtype", "parameter", "data", "requires_grad", "optimizer_state", "param_group",
                                    "betas"])
def test_a_change_the_recording_holds_is_refused(change, tmp_path):
    """The recorded graph holds the weights' and the optimiser state's storage, the trainable set and the
    optimiser's options: after any of them changes, a call raises instead of training the old ones."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64, k=2)
    net = TrainableProgram(program).to("cuda", torch.float64)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, capturable=True)
    step = GraphedStep(net, opt, _loss, batches[0], n_systems=n, warmup=1)
    step(batches[1])
    key = next(iter(net.weights))
    match = {"dtype": "dtype", "parameter": "storage", "data": "storage", "requires_grad": "trainable set",
             "optimizer_state": "state tensors", "param_group": "parameter groups", "betas": "options"}[change]
    if change == "dtype":
        net.to(torch.float32)
    elif change == "parameter":
        net.weights[key] = torch.nn.Parameter(net.weights[key].detach().clone())
    elif change == "data":
        net.weights[key].data = net.weights[key].detach().clone()
    elif change == "requires_grad":
        net.weights[key].requires_grad_(False)
    elif change == "optimizer_state":  # a checkpoint loaded into the recorded optimiser
        torch.save(opt.state_dict(), tmp_path / "opt.pt")
        opt.load_state_dict(torch.load(tmp_path / "opt.pt"))
    elif change == "param_group":
        opt.add_param_group({"params": [torch.nn.Parameter(torch.zeros(3, device="cuda", dtype=torch.float64))]})
    else:
        opt.param_groups[0]["betas"] = (0.8, 0.99)
    with pytest.raises(ValueError, match=match):
        step(batches[1])


def test_validation_and_schedules_between_replays():
    """Eager evaluations between calls (validation forces with gradients of the positions, energies under
    inference_mode) leave the recording alone, and a tensor learning rate a scheduler changes every step reaches it:
    weights and Adam state as in the same eager run."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    net_e, opt_e, net_g, opt_g = _pair(program, tensor_lr=True)
    step = GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, warmup=2)
    for _ in range(2):
        _eager(net_e, opt_e, batches[0], n, None)
    sched_e = torch.optim.lr_scheduler.LambdaLR(opt_e, lambda i: 0.7 ** i)
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lambda i: 0.7 ** i)
    val = batches[3]
    for i, b in enumerate(batches[1:] * 2):
        _eager(net_e, opt_e, b, n, None)
        step(b)
        sched_e.step()
        sched_g.step()
        if i % 2:
            outs = []
            for net in (net_e, net_g):
                e, f = net.energy_forces(*(val[k] for k in ("positions", "species", "system", "sender", "receiver",
                                                            "shifts")), n, create_graph=False)
                with torch.inference_mode():
                    e2 = net(*(val[k] for k in ("positions", "species", "system", "sender", "receiver", "shifts")),
                             n)
                outs.append((e.detach(), f, e2.clone()))
            for a, c in zip(*outs):
                _close(c, a, 1e-10)
    assert float(opt_g.param_groups[0]["lr"]) == pytest.approx(1e-3 * 0.7 ** 6)
    _same_training(net_e, opt_e, net_g, opt_g)


def test_two_shapes_share_the_weights_and_the_optimiser():
    """A second recording for batches of another shape trains the same weights and Adam state: alternating the
    two matches the eager run step for step, and with train_warmup=False making either trains nothing."""
    program = variant_export("residual")
    big, n_big = _batches(program, torch.float64, k=3)
    small, n_small = _batches(program, torch.float64, k=3, pick=slice(0, 2))
    assert big[0]["positions"].shape != small[0]["positions"].shape
    net_e, opt_e, net_g, opt_g = _pair(program)
    _eager(net_e, opt_e, big[0], n_big, None)
    _eager(net_g, opt_g, big[0], n_big, None)
    before = [w.detach().clone() for w in net_g.weights.values()]
    a = GraphedStep(net_g, opt_g, _loss, big[0], n_systems=n_big, warmup=2, train_warmup=False)
    c = GraphedStep(net_g, opt_g, _loss, small[0], n_systems=n_small, warmup=2, train_warmup=False)
    assert all(torch.equal(x, w) for x, w in zip(before, net_g.weights.values()))
    assert float(opt_g.state[next(iter(net_g.weights.values()))]["step"]) == 1
    for i in range(3):
        for b, n, step in ((big[i], n_big, a), (small[i], n_small, c)):
            _eager(net_e, opt_e, b, n, None)
            step(b)
    _same_training(net_e, opt_e, net_g, opt_g)


def test_checkpoint_resume_trains_as_an_eager_resume(tmp_path):
    """Save the weights and the optimiser state, load them into a new module and optimiser and record with
    train_warmup=False: recording trains nothing, and the replays train as an eager run resumed from the same file
    (the reference is resumed too: PyTorch's load_state_dict stores a capturable Adam's step count as float32, so a
    reloaded run is not bit for bit the unbroken one when the default dtype is float64). A plain load_state_dict of
    the weights into a recorded module keeps the recording valid."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    net_e, opt_e, net_g, opt_g = _pair(program)
    step = GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, warmup=1)
    _eager(net_e, opt_e, batches[0], n, None)
    for b in batches[1:3]:
        _eager(net_e, opt_e, b, n, None)
        step(b)
    torch.save({"net": net_g.state_dict(), "opt": opt_g.state_dict()}, tmp_path / "ckpt.pt")

    def resume():
        saved = torch.load(tmp_path / "ckpt.pt")
        net = TrainableProgram(program).to("cuda", torch.float64)
        net.load_state_dict(saved["net"])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, capturable=True)
        opt.load_state_dict(saved["opt"])
        return net, opt, torch.load(tmp_path / "ckpt.pt")
    net_x, opt_x, _ = resume()
    net_r, opt_r, saved = resume()
    resumed = GraphedStep(net_r, opt_r, _loss, batches[0], n_systems=n, warmup=2, train_warmup=False)
    for (k, w), v in zip(net_r.weights.items(), saved["net"].values()):
        assert torch.equal(w, v), k  # recording trained nothing
    for p, st in zip(net_r.weights.values(), saved["opt"]["state"].values()):
        assert all(torch.equal(opt_r.state[p][m].cpu(), st[m].cpu().to(opt_r.state[p][m].dtype)) for m in st)
    for b in (batches[3], batches[0], batches[1]):
        le, ee, fe = _eager(net_x, opt_x, b, n, None)
        _close(resumed(b), le, 1e-10)
        _close(resumed.forces, fe, 1e-10)
    _same_training(net_x, opt_x, net_r, opt_r)

    net_g.load_state_dict(saved["net"])  # in place: the recording stays valid and trains the loaded weights
    net_e.load_state_dict(saved["net"])
    le, _, _ = _eager(net_e, opt_e, batches[1], n, None)
    _close(step(batches[1]), le, 1e-10)
    for (k, a), c in zip(net_e.weights.items(), net_g.weights.values()):
        _close(c, a, 1e-10, msg=k)


def test_accumulated_steps_train_as_eager_accumulation():
    """accumulate=k: k batches back-propagate loss / k into the same gradients and the optimiser steps once, as
    eager accumulation does; the reported loss is the batches' mean."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    net_e, opt_e, net_g, opt_g = _pair(program)
    step = GraphedStep(net_g, opt_g, _loss, batches[:2], n_systems=n, warmup=1, train_warmup=False, accumulate=2)
    for pair in (batches[:2], batches[2:], batches[1:3]):
        opt_e.zero_grad(set_to_none=True)
        losses = []
        for b in pair:
            e, f = net_e.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                       b["shifts"], n)
            loss = _loss(e, f, b)
            (loss / 2).backward()
            losses.append(loss.detach())
        opt_e.step()
        _close(step(pair), torch.stack(losses).mean(), 1e-10)
        assert len(step.energy) == len(step.forces) == 2
    _same_training(net_e, opt_e, net_g, opt_g)
    with pytest.raises(ValueError, match="sequence of 2"):
        step(batches[0])


def test_nonfinite_steps_are_skipped_on_the_device():
    """skip_nonfinite: a batch whose loss is not finite (a NaN label) leaves the weights and the Adam state
    (moments, step count) as they were, without a host synchronisation; training then goes on as the eager run that
    never saw that batch. Without it the NaN reaches the weights."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    bad = {**batches[2], "energy": batches[2]["energy"].clone()}
    bad["energy"][0] = float("nan")
    net_e, opt_e, net_g, opt_g = _pair(program)
    step = GraphedStep(net_g, opt_g, _loss, batches[0], n_systems=n, warmup=1, train_warmup=False,
                       skip_nonfinite=True)
    for b in (batches[1], bad, batches[3], bad, batches[0]):
        loss = step(b)
        if b is bad:
            assert bool(step.skipped) and not bool(torch.isfinite(loss))
        else:
            _eager(net_e, opt_e, b, n, None)
            assert not bool(step.skipped)
    assert int(step.skips) == 2
    _same_training(net_e, opt_e, net_g, opt_g)

    plain = GraphedStep(net_e, opt_e, _loss, batches[0], n_systems=n, warmup=1, train_warmup=False)
    plain(bad)
    assert not all(bool(torch.isfinite(w).all()) for w in net_e.weights.values())


def test_a_finite_loss_with_a_nonfinite_gradient_is_skipped_and_so_is_an_accumulated_step():
    """skip_nonfinite also checks the gradients: sqrt(s E + c) with s = 0 and c = 0 is a finite loss with a NaN
    gradient (0 x inf). With accumulate=2 one such batch skips the whole accumulated step."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    zero, one = (torch.tensor(v, device="cuda", dtype=torch.float64) for v in (0.0, 1.0))

    def kinked(e, f, b):
        return _loss(e, f, b) + torch.sqrt(b["s"] * e.sum() + b["c"])
    good = [{**b, "s": zero, "c": one} for b in batches]
    bad = {**batches[2], "s": zero, "c": zero.clone()}
    net_e, opt_e, net_g, opt_g = _pair(program)
    step = GraphedStep(net_g, opt_g, kinked, good[0], n_systems=n, warmup=1, train_warmup=False,
                       skip_nonfinite=True)
    loss = step(bad)
    assert bool(step.skipped) and bool(torch.isfinite(loss))
    pair = GraphedStep(net_g, opt_g, kinked, good[:2], n_systems=n, warmup=1, train_warmup=False, accumulate=2,
                       skip_nonfinite=True)
    pair([good[1], bad])
    assert bool(pair.skipped)
    for w, v in zip(net_e.weights.values(), net_g.weights.values()):
        assert torch.equal(w, v)
    assert all(float(st["step"]) == 0 for st in opt_g.state.values())
    for b in good[1:3]:
        opt_e.zero_grad(set_to_none=True)
        e, f = net_e.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                   b["shifts"], n)
        kinked(e, f, b).backward()
        opt_e.step()
        step(b)
        assert not bool(step.skipped)
    _same_training(net_e, opt_e, net_g, opt_g)


def test_a_module_training_some_elements_records_and_poisons_other_elements():
    """TrainableProgram(elements=...) records (its element check reads the host, which capture forbids) and trains as
    the eager steps; a replayed batch holding another element gives NaN energies, so the loss is NaN and with
    skip_nonfinite the step is skipped."""
    program = variant_export("residual")
    hc, n = _batches(program, torch.float64, zs=(1, 6))
    hco, n2 = _batches(program, torch.float64, zs=(1, 6, 8))
    assert n == n2 and hc[0]["positions"].shape == hco[0]["positions"].shape
    e_max = max(b["sender"].shape[0] for b in hc + hco)
    r_max = load(program, radial="exact").r_max
    hc, hco = [pad_edges(b, e_max, r_max) for b in hc], [pad_edges(b, e_max, r_max) for b in hco]
    net_e = TrainableProgram(program, elements=[1, 6]).to("cuda", torch.float64)
    net_g = copy.deepcopy(net_e)
    opt_e = torch.optim.Adam(net_e.parameters(), lr=1e-3, capturable=True)
    opt_g = torch.optim.Adam(net_g.parameters(), lr=1e-3, capturable=True)
    with pytest.raises(ValueError, match="trains only"):
        GraphedStep(net_g, opt_g, _loss, hco[0], n_systems=n, warmup=1, train_warmup=False)
    step = GraphedStep(net_g, opt_g, _loss, hc[0], n_systems=n, warmup=1, train_warmup=False, skip_nonfinite=True)
    for b in hc[1:]:
        le, _, fe = _eager(net_e, opt_e, b, n, None)
        _close(step(b), le, 1e-10)
        _close(step.forces, fe, 1e-10)
    loss = step(hco[1])
    assert bool(step.skipped) and not bool(torch.isfinite(loss))
    assert not bool(torch.isfinite(step.energy).all())
    _same_training(net_e, opt_e, net_g, opt_g)


def test_batches_cannot_carry_stale_or_unread_entries():
    """A label the recording did not read, a missing label, or a non-tensor entry other than the recorded one is
    refused: the replay would train on the recorded values instead."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64, k=2)
    net = TrainableProgram(program).to("cuda", torch.float64)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, capturable=True)

    def weighted(e, f, b):
        return b["w"] * _loss(e, f, b)
    step = GraphedStep(net, opt, weighted, {**batches[0], "w": 2.0}, n_systems=n, warmup=1, train_warmup=False)
    step({**batches[1], "w": 2.0})
    with pytest.raises(ValueError, match="constant of the recorded step"):
        step({**batches[1], "w": 3.0})
    with pytest.raises(ValueError, match="constant of the recorded step"):
        step(batches[1])
    with pytest.raises(ValueError, match="does not read"):
        step({**batches[1], "w": 2.0, "stress": torch.zeros(n, 3, 3, device="cuda", dtype=torch.float64)})
    with pytest.raises(ValueError, match="forces"):
        step({k: v for k, v in batches[1].items() if k != "forces"} | {"w": 2.0})


@pytest.mark.parametrize("variant,features", [
    ("bias_readout_multihead", {"head": ["b", "a", "c"]}),
    ("embedding", {"total_charge": [1, -1, 0], "total_spin": [2.0, 1.0, 3.0]})])
def test_fixed_features_follow_each_batchs_systems(variant, features):
    """Fixed per-system features (heads, total charge and spin) belong to the system index. Batches whose atoms
    split between the systems differently (the same structures in another order) take their own systems' rows, and
    the replay matches eager steps given the same features. Before, every batch reused the example's per-atom rows,
    so atoms trained with another system's head or embedding."""
    program = variant_export(variant, heads="all" if variant == "bias_readout_multihead" else None)
    fwd, n = _batches(program, torch.float64, k=2)
    rev, n2 = _batches(program, torch.float64, k=2, pick=slice(None, None, -1))
    assert n == n2 and fwd[0]["positions"].shape == rev[0]["positions"].shape
    assert not torch.equal(fwd[0]["system"], rev[0]["system"])
    e_max = max(b["sender"].shape[0] for b in fwd + rev)
    r_max = load(program, radial="exact").r_max
    fwd, rev = [pad_edges(b, e_max, r_max) for b in fwd], [pad_edges(b, e_max, r_max) for b in rev]
    net_e, opt_e, net_g, opt_g = _pair(program)
    step = GraphedStep(net_g, opt_g, _loss, fwd[0], n_systems=n, features=features, warmup=1, train_warmup=False)
    for b in (rev[0], fwd[1], rev[1], fwd[0]):
        le, ee, fe = _eager(net_e, opt_e, b, n, features)
        _close(step(b), le, 1e-10)
        _close(step.energy, ee, 1e-10)
        _close(step.forces, fe, 1e-10)
    _same_training(net_e, opt_e, net_g, opt_g)
    with pytest.raises(ValueError, match="recorded with features"):
        step({**fwd[1], "inputs": net_g.prepare_inputs(fwd[1]["system"], n, features)})


def _raw_batches(program, dtype, seeds, pick):
    """Unpadded batches (each its own edge count), for GraphedSteps to pad."""
    tm = load(program, radial="exact")
    out = []
    for seed in seeds:
        structures = sample_structures(seed=seed)[pick]
        g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device="cuda")  # noqa: E731
        rng = np.random.default_rng(seed)
        out.append((dict(positions=t(g.positions, dtype), species=t(g.species), system=t(g.system),
                         sender=t(g.sender), receiver=t(g.receiver), shifts=t(g.shifts, dtype),
                         energy=t(rng.normal(size=g.n_systems), dtype),
                         forces=t(rng.normal(size=(len(g.positions), 3)), dtype)), g.n_systems))
    return out, tm.r_max


@pytest.mark.parametrize("max_graphs,share_pool", [(8, False), (1, False), (8, True), (2, True), (1, True)])
def test_bucketed_steps_train_as_eager_steps_across_shapes(max_graphs, share_pool):
    """GraphedSteps over batches of two atom counts and changing edge counts trains as the eager steps on the
    unpadded batches, step for step: one recording per (atom count, edge bucket), replayed on hits; with
    max_graphs=1 every change of shape evicts and records again, and training is unchanged; so it is with one memory
    pool shared by all recordings (share_pool), with or without evictions."""
    program = variant_export("residual")
    big, r_max = _raw_batches(program, torch.float64, range(4), slice(None))
    small, _ = _raw_batches(program, torch.float64, range(4), slice(0, 2))
    batches = [x for pair in zip(big, small) for x in pair] + big[:2]
    edges = {int(b["sender"].shape[0]) for b, _ in batches}
    assert len(edges) > 2 and len({b["positions"].shape for b, _ in batches}) == 2
    net_e, opt_e, net_g, opt_g = _pair(program)
    steps = GraphedSteps(net_g, opt_g, _loss, r_max=r_max, edge_bucket=64, max_graphs=max_graphs, warmup=1,
                         share_pool=share_pool)
    for b, n in batches:
        _eager(net_e, opt_e, b, n, None)
        loss = steps(b)
        torch.testing.assert_close(loss, steps.last.loss)
        assert int(steps.last.static["sender"].shape[0]) % 64 == 0
    _same_training(net_e, opt_e, net_g, opt_g)
    st = steps.stats
    keys = {(int(b["positions"].shape[0]), -(-int(b["sender"].shape[0]) // 64)) for b, _ in batches}
    if share_pool:  # one pool for all: the second shape's recording reuses the first's working memory
        pools = {s.graph.pool() for s in steps._held.values()}
        assert len(pools) == 1 and len(steps._pool) == 1
    assert st["calls"] == len(batches) and st["hits"] + st["recordings"] == st["calls"]
    assert st["graphs"] == min(max_graphs, len(keys)) and st["evictions"] == st["recordings"] - st["graphs"]
    assert st["padded_edges"] > 0 and st["edges"] == sum(int(b["sender"].shape[0]) for b, _ in batches)
    assert st["record_seconds"] > 0 and st["pool_bytes"] > 0
    if max_graphs == 1:
        assert st["recordings"] == len(batches) and steps.hit_rate == 0.0  # the shape changes every call
    elif max_graphs >= len(keys):
        assert st["recordings"] == len(keys) < len(batches) and steps.hit_rate > 0
    else:  # too few slots: shapes are recorded again after their eviction
        assert len(keys) < st["recordings"] < len(batches) and st["evictions"] > 0


def test_bucketed_steps_refusals_and_system_counts():
    """Options GraphedSteps sets itself are refused, a bucket needs r_max, and a batch without a per-system entry
    needs n_systems= (else two batches of one shape and another system count could share a recording)."""
    program = variant_export("residual")
    (b, n), = _raw_batches(program, torch.float64, [0], slice(None))[0]
    net_e, opt_e, net_g, opt_g = _pair(program)
    for bad in (dict(example=b), dict(train_warmup=True), dict(accumulate=2), dict(pool=None)):
        with pytest.raises(TypeError, match="not an option"):
            GraphedSteps(net_g, opt_g, _loss, r_max=5.0, **bad)
    with pytest.raises(ValueError, match="r_max"):
        GraphedSteps(net_g, opt_g, _loss)
    with pytest.raises(ValueError, match="max_graphs"):
        GraphedSteps(net_g, opt_g, _loss, edge_bucket=None, max_graphs=0)

    def forces_only(e, f, batch):
        return ((f - batch["forces"]) ** 2).mean()

    no_energy = {k: v for k, v in b.items() if k != "energy"}
    with pytest.raises(ValueError, match="per-system tensor"):
        GraphedSteps(net_g, opt_g, forces_only, edge_bucket=None)(no_energy)
    steps = GraphedSteps(net_g, opt_g, forces_only, edge_bucket=None, n_systems=lambda batch: n, warmup=1)
    steps(no_energy)
    assert steps.stats["recordings"] == 1 and steps.last.n_systems == n


def _stress_loss(e, f, b, de_dstrain):
    return _loss(e, f, b) + ((de_dstrain - b["virial"]) ** 2).mean()


def test_stress_loss_replays_as_the_eager_step():
    """With strain=True the loss also gets each system's strain derivative (the virial; stress times volume): the
    replayed steps on batches of changing geometry, shifts and edges (padded) train as eager steps on
    energy_forces_strain, alone and through GraphedSteps over two atom counts."""
    program = variant_export("residual")
    batches, n = _batches(program, torch.float64)
    rng = np.random.default_rng(5)
    for b in batches:
        b["virial"] = torch.as_tensor(rng.normal(size=(n, 3, 3)), device="cuda")
    assert len({b["shifts"].abs().sum().item() for b in batches}) == len(batches)  # the shifts change too
    net_e, opt_e, net_g, opt_g = _pair(program)

    def eager(b, n):
        opt_e.zero_grad(set_to_none=True)
        e, f, d = net_e.energy_forces_strain(b["positions"], b["species"], b["system"], b["sender"],
                                             b["receiver"], b["shifts"], n)
        loss = _stress_loss(e, f, b, d)
        loss.backward()
        opt_e.step()
        return loss.detach(), d.detach()

    step = GraphedStep(net_g, opt_g, _stress_loss, batches[0], n_systems=n, warmup=1, strain=True,
                       train_warmup=False)
    for b in batches:
        le, de = eager(b, n)
        _close(step(b), le, 1e-10)
        _close(step.de_dstrain, de, 1e-10)
    _same_training(net_e, opt_e, net_g, opt_g)

    small, r_max = _raw_batches(program, torch.float64, range(2), slice(0, 2))
    steps = GraphedSteps(net_g, opt_g, _stress_loss, r_max=r_max, edge_bucket=64, warmup=1, strain=True)
    for (b, m), seed in zip(small + small, range(4)):
        b = {**b, "virial": torch.as_tensor(np.random.default_rng(seed).normal(size=(m, 3, 3)), device="cuda")}
        le, de = eager(b, m)
        _close(steps(b), le, 1e-10)
        _close(steps.last.de_dstrain, de, 1e-10)
    _same_training(net_e, opt_e, net_g, opt_g)
    assert steps.stats["recordings"] < steps.stats["calls"]


@pytest.mark.parametrize("strain", [False, True])
def test_one_shift_replay_shares_estimate_across_shapes_and_restores_warmup(strain):
    """Draw the same signs as eager calls with a separate generator. Two graphs read
    the same mutable shift scale, even after training-free warm-up on a second shape.
    """
    from turbomace.training import OneShift

    program = variant_export("residual")
    batches, n = _batches(program, torch.float64, k=3)
    small, ns = _batches(program, torch.float64, k=3, pick=slice(0, 2))
    net_e, opt_e, net_g, opt_g = _pair(program)
    generator = None
    if strain and hasattr(torch.cuda.CUDAGraph, "register_generator_state"):
        generator = torch.Generator(device="cuda").manual_seed(9)
    stream = generator or torch.cuda.default_generators[torch.cuda.current_device()]
    other = torch.Generator(device="cuda")
    other.set_state(stream.get_state())
    eager = OneShift(net_e, strain=strain, generator=other)
    replay = OneShift(net_g, strain=strain, generator=generator)

    def loss(e, f, batch, *d):
        return _loss(e, f, batch) + (.01 * d[0].square().mean() if strain else 0.)

    def record(batch, count):
        before = stream.get_state()
        step = GraphedStep(net_g, opt_g, loss, batch, n_systems=count, warmup=2, train_warmup=False,
                           one_shift=replay, strain=strain, skip_nonfinite=True)
        assert torch.equal(before, stream.get_state())
        return step

    big = record(batches[0], n)
    for i, (b, size) in enumerate([(batches[0], n), (small[0], ns), (batches[1], n), (small[1], ns)]):
        if i == 1:
            little = record(b, size)
        step = big if size == n else little
        opt_e.zero_grad(set_to_none=True)
        args = tuple(b[k] for k in ("positions", "species", "system", "sender", "receiver", "shifts"))
        ref = eager.backward(lambda e, f, *d: loss(e, f, b, *d), *args, size)
        opt_e.step()
        _close(step(b), ref, 1.e-8)
        assert not step.skipped
        assert replay.limited == eager.limited
        _close(replay.state_dict()["size"], eager.state_dict()["size"], 1.e-8)
    _same_training(net_e, opt_e, net_g, opt_g, tol=1.e-7)

    saved = replay.state_dict()
    bad = {**batches[-1], "forces": torch.full_like(batches[-1]["forces"], float("nan"))}
    big(bad)
    assert big.skipped
    torch.testing.assert_close(saved, replay.state_dict(), rtol=0, atol=0)
    _same_training(net_e, opt_e, net_g, opt_g, tol=1.e-7)
    replay.load_state_dict(saved)
    with pytest.raises(ValueError, match="OneShift"):
        big(batches[0])


def test_matched_force_training_benchmark(monkeypatch, tmp_path):
    import json

    from bench import training_replay
    from turbomace import Program

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda _: program)
    path = tmp_path / "replay.json"
    training_replay.main(["case", "--cases", "ethanol", "--steps", "3", "--dtype", "float64", "--json", str(path)])
    rows = json.loads(path.read_text())["rows"][0]["runs"]
    assert [(r["gradient"], r["mode"]) for r in rows] == [
        (g, mode) for g in ("exact", "one-shift") for mode in ("eager", "replay")]
    for row in rows:
        assert row["status"] == "ok" and row["peak_allocated_bytes"] > 0
        assert len(row["loss"]) == 5 and row["median_ms"] > 0.
        if row["mode"] == "replay":
            assert row["record_s"] > 0. and row["same_limited"]
            assert row["weight_max_abs"] < 1.e-8 and row["loss_max_abs"] < 1.e-8

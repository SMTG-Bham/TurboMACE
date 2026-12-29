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
from turbomace import training_graph
from turbomace.training_graph import GraphedStep, GraphedSteps, pad_edges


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


def test_graphed_step_refuses_cpu_weights():
    program = variant_export("residual")
    b, n, _ = _batch(program, sample_structures())
    net = TrainableProgram(program)
    with pytest.raises(ValueError, match="CUDA"):
        GraphedStep(net, torch.optim.Adam(net.parameters(), capturable=True), lambda e, f, s: e.sum(), b)


def test_one_shift_matches_an_unindexed_generator_only_to_the_current_cuda_device(monkeypatch):
    matches = training_graph._generator_matches_device
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert matches(torch.device("cuda"), torch.device("cuda:1"))
    assert not matches(torch.device("cuda"), torch.device("cuda:0"))
    assert matches(torch.device("cuda:0"), torch.device("cuda:0"))
    assert not matches(torch.device("cuda:0"), torch.device("cuda:1"))
    assert not matches(torch.device("cpu"), torch.device("cuda:1"))


class _Recording:
    """Stands in for a GraphedStep (which needs a CUDA device): notes what it was made from and what it replays."""

    def __init__(self, net, optimizer, loss_fn, example, *, n_systems, train_warmup, pool, **kwargs):
        assert not train_warmup
        self.example, self.n_systems, self.pool, self.kwargs = example, n_systems, pool, kwargs

    def __call__(self, batch):
        def shapes(data):
            return {k: shapes(v) if isinstance(v, dict) else v.shape for k, v in data.items()}

        assert shapes(batch) == shapes(self.example)
        self.loss = batch["energy"].sum()
        return self.loss


@pytest.fixture
def recordings(monkeypatch):
    """GraphedSteps on the CPU: its cache, padding and counters with stand-in recordings."""
    monkeypatch.setattr(training_graph, "GraphedStep", _Recording)
    for name, value in dict(synchronize=None, empty_cache=None, memory_reserved=0, graph_pool_handle="pool").items():
        monkeypatch.setattr(torch.cuda, name, lambda *a, value=value: value)


def _sized(atoms, edges, systems=1):
    return dict(positions=torch.zeros(atoms, 3), species=torch.zeros(atoms, dtype=torch.int32),
                system=torch.arange(atoms) * systems // atoms, sender=torch.zeros(edges, dtype=torch.int32),
                receiver=torch.zeros(edges, dtype=torch.int32), shifts=torch.zeros(edges, 3),
                energy=torch.arange(1.0, systems + 1))


def test_graphed_steps_keep_one_recording_per_padded_shape(recordings):
    steps = GraphedSteps(None, None, None, r_max=3.0, edge_bucket=8, max_graphs=2, warmup=3)
    assert steps.hit_rate == 0.0
    assert steps(_sized(4, 5)) == 1.0
    first = steps.last
    assert len(first.example["sender"]) == 8 and first.kwargs == {"warmup": 3} and first.pool == "pool"
    steps(_sized(4, 8))  # the same bucket, exactly full
    assert steps.last is first and steps.hit_rate == 0.5
    steps(_sized(4, 9))
    steps(_sized(4, 6))  # now the most recently used
    steps(_sized(5, 6))  # evicts the 9-edge shape
    steps(_sized(4, 7))
    assert steps.last is first
    steps(_sized(4, 9))
    assert {k: steps.stats[k] for k in ("calls", "hits", "recordings", "evictions", "graphs", "edges", "padded_edges")} \
        == dict(calls=7, hits=3, recordings=4, evictions=2, graphs=2, edges=50, padded_edges=22)


@pytest.mark.parametrize("slots,shared", [(1, True), (1, False), (3, True), (3, False)])
def test_pool_bookkeeping_is_bounded_across_evictions(recordings, monkeypatch, slots, shared):
    import weakref

    steps = GraphedSteps(None, None, None, edge_bucket=None, max_graphs=slots, share_pool=shared)
    refs = []
    samples = iter([0, 1024] * 64)

    def reserved(device):
        # At most slots-1 old recordings survive when the replacement is allocated.
        assert sum(ref() is not None for ref in refs) < slots
        return next(samples)

    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    handles = []

    def new_pool():
        handles.append(object())
        return handles[-1]

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", new_pool)
    for i in range(64):
        steps(_sized(3 + i % (slots + 1), 4))
        refs.append(weakref.ref(steps.last))
        assert len(steps._pool) <= (1 if shared else slots)
        assert steps.last.pool is (handles[-1] if shared else None)
    assert len(handles) == (0 if not shared else 64 if slots == 1 else 1)
    assert steps.stats["recordings"] == 64 and steps.stats["evictions"] == 64 - slots
    assert steps.stats["pool_bytes"] == 1024 * (64 if shared and slots > 1 else slots)


def test_failed_capture_does_not_leave_a_retired_pool_handle(recordings, monkeypatch):
    handles = iter(["initial", "failed", "replacement"])
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    steps = GraphedSteps(None, None, None, edge_bucket=None, max_graphs=1)
    loss = steps(_sized(3, 4))

    def fail(*args, pool, **kwargs):
        assert pool == "failed"
        raise RuntimeError("capture failed")

    with monkeypatch.context() as patch:
        patch.setattr(training_graph, "GraphedStep", fail)
        with pytest.raises(RuntimeError, match="capture failed"):
            steps(_sized(4, 4))
    assert steps.last is None and steps.stats["graphs"] == steps.stats["pool_bytes"] == 0
    steps(_sized(4, 4))
    assert loss == 1.0 and steps.last.pool == "replacement"


@pytest.mark.parametrize("bucket,slots", [(8, 2), (None, 4), (2, 1)])
def test_shape_plan_predicts_actual_replay_counts_without_training(recordings, bucket, slots):
    steps = GraphedSteps(None, None, None, r_max=3., edge_bucket=bucket, max_graphs=slots)
    batches = [_sized(*size) for size in [(4, 0), (4, 8), (5, 8), (4, 7), (4, 9), (5, 8), (4, 7, 2)]]
    batches.append(dict(batches[-1], inputs={"head": torch.ones(4, dtype=torch.int64)}))
    plan = steps.plan(iter(batches))
    assert not steps._held and steps.last is None and not steps.stats["calls"]
    for batch in batches:
        steps(batch)
    counts = dict(steps.stats)
    assert all(v == counts[k] for k, v in plan.items() if k in counts)
    assert plan["unique_shapes"] == (5 if bucket == 8 else 6 if bucket == 2 else 7)
    assert steps.plan(batches) == plan and steps.stats == counts
    assert not steps.plan([])["calls"]


def test_graphed_steps_tell_system_counts_apart(recordings):
    batch = {k: v for k, v in _sized(6, 4, 2).items() if k != "energy"}
    exact = GraphedSteps(None, None, None, edge_bucket=None)
    with pytest.raises(ValueError, match="2 systems but no per-system tensor"):
        exact(batch)
    with pytest.raises(ValueError, match="dict of tensors"):
        exact([batch])
    counted = GraphedSteps(None, None, None, edge_bucket=None, share_pool=False, max_graphs=1,
                           n_systems=lambda b: int(b["system"].max()) + 1)
    for systems in (2, 3, 3):
        counted(dict(_sized(6, 4, systems), energy=torch.ones(1)))
        assert counted.last.n_systems == systems and counted.last.pool is None
    assert counted.stats["hits"] == 1 and counted.stats["evictions"] == 1
    signature = GraphedSteps._signature
    assert signature({"b": 1, "a": None}) == signature({"a": None, "b": 1}) != signature({"a": None, "b": 2})
    assert signature(signature) == ("object", id(signature))


@pytest.mark.parametrize("options,error,match", [
    (dict(pool=1), TypeError, "pool"), (dict(max_graphs=0), ValueError, "max_graphs"),
    (dict(edge_bucket=0), ValueError, "edge_bucket"), (dict(r_max=None), ValueError, "r_max"),
    (dict(n_systems=2), TypeError, "n_systems")])
def test_graphed_steps_option_checks(options, error, match):
    with pytest.raises(error, match=match):
        GraphedSteps(None, None, None, **{"r_max": 3.0, **options})


def _same_eval(a, b, tol):
    for x, y in zip(a[:2] + tuple(a[2]), b[:2] + tuple(b[2])):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y, rtol=tol, atol=tol * max(1.0, float(y.abs().max())))


def test_constants_follow_device_and_dtype_and_ignore_later_program_edits():
    """The executor's constants are kept for the weights' device and dtype only: after ``.to()`` the old ones are
    dropped, and each dtype gives the energies, forces and gradients of a module made fresh in it with the same
    weights. The fixed tensors are the module's own copy: editing ``program.tensors`` in place afterwards changes
    nothing (before, the float64 CPU constants aliased the program's arrays and saw the edit, float32 and CUDA did
    not) (#802)."""
    import copy

    program = variant_export("residual")
    b, n, _ = _batch(program, sample_structures())
    b32 = {k: (v.float() if v.is_floating_point() else v) for k, v in b.items()}
    net = TrainableProgram(program)
    ref = _ef(net, b, n)
    assert list(net._consts) == [(torch.device("cpu"), torch.float64)]
    net.to(torch.float32)
    assert net._consts == {}
    got32 = _ef(net, b32, n)
    fresh32 = _ef(TrainableProgram(program).to(torch.float32), b32, n)
    _same_eval(got32, fresh32, 1e-5)  # torch's float32 CPU gradients vary at 5e-7 between identical calls
    net.to(torch.float64)
    assert net._consts == {}
    again = _ef(net, b, n)
    fresh = TrainableProgram(program)
    fresh.load_state_dict(net.state_dict())  # the weights the float32 trip rounded
    _same_eval(again, _ef(fresh, b, n), 1e-12)

    program = variant_export("embedding")  # with a joint embedding, whose fixed weights the inputs read
    b, n, _ = _batch(program, sample_structures())
    ref_net = TrainableProgram(program)
    ref = _ef(ref_net, b, n)
    edited = copy.deepcopy(program)
    net = TrainableProgram(edited)
    fixed = [k for k, v in edited.tensors.items() if k not in net.tensor_names.values() and v.dtype.kind == "f"]
    assert any("cg_val" in k for k in fixed) and any(k.startswith("emb_") for k in fixed), fixed
    for k in fixed:  # in place, after the module was made
        edited.tensors[k] *= 2.0
    _same_eval(_ef(net, b, n), ref, 1e-12)
    for k, v in net.to_program().tensors.items():
        np.testing.assert_array_equal(v, ref_net.to_program().tensors[k], err_msg=k)
    doubled = TrainableProgram(edited)  # made after the edit: it does see it
    assert not torch.allclose(_ef(doubled, b, n)[0], ref[0])


@pytest.mark.parametrize("strain,accumulate", [(False, 1), (True, 2)])
def test_one_shift_recording_body_matches_eager_and_rolls_back_nonfinite_steps(strain, accumulate):
    """Run the unrecorded body on CPU, including accumulation, output tensors and the skip decision."""
    from turbomace.training import OneShift

    program = variant_export("residual")
    nets = [TrainableProgram(program) for _ in range(2)]
    shifts = [OneShift(net, strain=strain, generator=torch.Generator().manual_seed(54)) for net in nets]
    opts = [torch.optim.SGD(net.parameters(), lr=1.e-5) for net in nets]
    batches = []
    for seed in range(accumulate):
        b, n, _ = _batch(program, sample_structures(seed=seed))
        b["target"] = torch.ones(n, dtype=torch.float64) * (.2 + .1 * seed)
        batches.append(b)

    def loss(e, f, batch, *d):
        result = (e - batch["target"]).square().mean() + .1 * f.square().mean()
        return result + .02 * d[0].square().mean() if strain else result

    # Only the recording and replay require CUDA. Compare the same body and
    # static storage against separate calls to the public estimator.
    step = GraphedStep.__new__(GraphedStep)
    step.net, step.one_shift, step.optimizer, step.loss_fn = nets[0], shifts[0], opts[0], loss
    step.n_systems, step.strain = n, strain
    step._static, step._rows = batches, None
    step._inputs = [step.net.prepare_inputs(b["system"], n) for b in batches]
    step._params = [p for p in step.net.parameters() if p.requires_grad]
    step.skip_nonfinite = True
    step._live = step._params
    step._kept = [p.detach().clone() for p in step._live]
    step.skipped, step.skips = torch.tensor(False), torch.tensor(0)
    step._shifted(batches[0], step._inputs[0], prime=True)
    fingerprint = step._fingerprint()
    for _ in range(2):
        predicted = step._step()
        assert not step.skipped and step.skips == 0
        opts[1].zero_grad(set_to_none=True)
        losses = []
        for i, b in enumerate(batches):
            args = [b[key] for key in training_graph._GRAPH]
            evaluate = nets[1].energy_forces_strain if strain else nets[1].energy_forces
            true = evaluate(*args, n)
            for out, ref in zip(predicted[1:], true):
                torch.testing.assert_close(out[i] if accumulate > 1 else out, ref, rtol=1.e-11, atol=1.e-12)
            losses.append(shifts[1].backward(lambda e, f, *d: loss(e, f, b, *d) / accumulate, *args, n))
        torch.testing.assert_close(predicted[0], torch.stack(losses).sum())
        opts[1].step()
        for p, ref in zip(nets[0].parameters(), nets[1].parameters()):
            torch.testing.assert_close(p, ref, rtol=0, atol=0)
        torch.testing.assert_close(shifts[0].state_dict(), shifts[1].state_dict(), rtol=0, atol=0)
        assert step._fingerprint() == fingerprint

    saved = shifts[0].state_dict()
    batches[-1]["target"].fill_(float("nan"))
    step._step()
    assert step.skipped and step.skips == 1
    torch.testing.assert_close(shifts[0].state_dict(), saved, rtol=0, atol=0)
    for p, ref in zip(nets[0].parameters(), nets[1].parameters()):
        torch.testing.assert_close(p, ref, rtol=0, atol=0)
    shifts[0].load_state_dict(saved)
    assert step._fingerprint() != fingerprint

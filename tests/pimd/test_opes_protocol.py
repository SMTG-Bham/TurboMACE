"""Exercise the shared OPES protocol on CI runners without MPI or PLUMED."""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms

from turbomace.pimd import PlumedBias, PlumedReplicas, ReplicaError, checkpoint, driver
from turbomace.pimd.replicas import _SharedBias


@pytest.fixture
def mpi(monkeypatch):
    # Stand in for the optional binding without initialising MPI in the test runner.
    api = SimpleNamespace(COMM_NULL=None, COMM_SELF=SimpleNamespace(py2f=lambda: 13),
                          Is_thread_main=lambda: True, Query_thread=lambda: 1, THREAD_FUNNELED=1)
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=api))
    return api


@pytest.fixture
def group(mpi):
    def peer(record):
        stage, value, error = record
        if stage == "checkpoint directories":
            value += "-peer"
        return [(stage, value, error), record]

    comm = SimpleNamespace(size=2, Get_size=lambda: 2, Get_rank=lambda: 1, Is_inter=lambda: False,
                           py2f=lambda: 23, allgather=peer)
    return PlumedReplicas(comm)


@pytest.fixture
def dat(tmp_path):
    path = tmp_path / "opes.dat"
    path.write_text("d: DISTANCE ATOMS=1,2\n"
                    f"o: OPES_METAD ARG=d WALKERS_MPI PACE=2 SIGMA=0.1 FILE={tmp_path}/KERNELS\n")
    return path


def test_group_preconditions(mpi):
    with pytest.raises(ValueError, match="intracommunicator"):
        PlumedReplicas(mpi.COMM_NULL)
    with pytest.raises(ValueError, match="intracommunicator"):
        PlumedReplicas(SimpleNamespace(Is_inter=lambda: True))
    mpi.Query_thread = lambda: 0
    with pytest.raises(ValueError, match="THREAD_FUNNELED"):
        PlumedReplicas(mpi.COMM_NULL)


def test_connect_uses_local_and_shared_fortran_handles(group):
    calls = []

    def command(name, data=None):
        if name == "checkAction OPES_METAD":
            data[0] = 1
        else:
            if data is not None:
                assert data.dtype == np.intc and data.shape == (1,)
            calls.append((name, None if data is None else data.item()))

    group._connect(SimpleNamespace(cmd=command))
    assert calls == [("setMPIFComm", 13), ("GREX setMPIFIntercomm", 23),
                     ("GREX setMPIFIntracomm", 13), ("GREX init", None)]


def test_incompatible_kernel_stops_before_grex(group):
    with pytest.raises(RuntimeError, match="lacks OPES_METAD"):
        group._connect(Mock())

    def no_mpi(name, data):
        if name == "checkAction OPES_METAD":
            data[0] = 1
        else:
            assert name == "setMPIFComm"
            raise RuntimeError("serial kernel")

    with pytest.raises(RuntimeError, match="MPI-enabled.*serial kernel"):
        group._connect(SimpleNamespace(cmd=no_mpi))


@pytest.mark.parametrize("peer, message", [
    (("run", None, "missing file"), "rank 0 at run: missing file"),
    (("deposition", 4, None), "disagree at deposition"),
    (("evaluation", 3, None), "disagree at evaluation"),
])
def test_rank_disagreement_precedes_local_evaluation(group, dat, peer, message):
    group.comm.allgather = lambda local: [peer, local]
    bias = _SharedBias(dat, policy="passthrough")
    bias._replicas = group
    with pytest.raises(ReplicaError, match=message):
        bias.evaluate(4, None)
    assert bias.pending is None


@pytest.mark.parametrize("options, message", [
    ({"barostat": object()}, "fixed cell"),
    ({"exchange": object()}, "no exchange"),
    ({"structure_ids": [0]}, "automatic structure_ids"),
    ({"checkpoint_interval": 2}, "requires checkpoint_dir"),
])
def test_unsupported_run_fails_collectively(group, dat, options, message):
    with pytest.raises(ReplicaError, match=message):
        group.run(Atoms("HH"), None, bias=PlumedBias(dat, policy="passthrough"), **options)


def test_missing_shared_file_is_reported_to_peers(group, dat):
    dat.write_text("o: OPES_METAD ARG=d WALKERS_MPI PACE=2 SIGMA=0.1\n")
    with pytest.raises(ReplicaError, match="explicit absolute FILE"):
        group.run(Atoms("HH"), None, bias=PlumedBias(dat, policy="passthrough"))


def test_bad_bias_and_walker_count(group, dat):
    with pytest.raises(ReplicaError, match="passthrough"):
        group.run(Atoms("HH"), None, bias=PlumedBias(dat))
    with pytest.raises(ReplicaError, match="one ASE structure"):
        group.run([Atoms("HH")], None, bias=PlumedBias(dat, policy="passthrough"))
    bias = _SharedBias(dat, policy="passthrough")
    with pytest.raises(ValueError, match="one live walker"):
        bias.setup(SimpleNamespace(W=1), 0.25, alive=[False])
    with pytest.raises(RuntimeError, match="cannot drop"):
        bias.drop([0])


def test_model_agreement_allows_different_gpus_but_checks_both_programs(group, dat):
    bias = _SharedBias(dat, policy="passthrough")
    bias._replicas = group

    def config(device):
        return SimpleNamespace(model=dict(device=device, program_sha256="base"), dispersion=None,
                               walker_inputs=None, contraction=dict(full=dict(device=device, program_sha256="full")))

    records = []
    group.comm.allgather = lambda record: records.append(record) or [records[0], record]
    bias.check_model(config("cuda:0"))
    local = config("cuda:1")
    bias.check_model(local)
    assert local.model["device"] == local.contraction["full"]["device"] == "cuda:1"
    for model in (local.model, local.contraction["full"]):
        original = model["program_sha256"]
        model["program_sha256"] = "other"
        with pytest.raises(ReplicaError, match="model and inputs"):
            bias.check_model(local)
        model["program_sha256"] = original


def test_rank_local_bias_and_collective_order(group, dat, monkeypatch):
    events = []
    gather = group.comm.allgather

    def record(local):
        events.append(local[0])
        return gather(local)

    group.comm.allgather = record
    original = PlumedBias(dat, policy="passthrough")
    state = SimpleNamespace(W=1, P=8, temperature=np.array([300.]), numbers=np.array([1, 1]),
                            masses=np.ones(2), cells=np.eye(3)[None], pbc=np.array([False]))
    monkeypatch.setattr(PlumedBias, "describe", lambda self: dict(input_sha256=["abc"], kernel_version="test"))
    setup = Mock()
    evaluate = Mock(return_value="bias result")
    monkeypatch.setattr(PlumedBias, "evaluate", evaluate)
    monkeypatch.setattr(PlumedBias, "setup", setup)

    def simulate(atoms, model, *, bias, structure_ids, **options):
        assert structure_ids == [1] and options == {"steps": 8, "seed": 45}
        assert bias is not original and bias.logs == [dat.parent / (original.logs[0].name + ".rank1")]
        bias.setup(state, .25)
        setup.assert_called_once_with(state, .25, restart=False, alive=None)
        centroids = np.zeros((2, 3))
        assert bias.evaluate(4, state, checkpoint=True, centroids=centroids) == "bias result"
        evaluate.assert_called_once_with(4, state, True, centroids)
        bias.pending = 4
        bias.commit(4)
        assert bias.last_update == 4 and bias.pending is None
        return "completed"

    monkeypatch.setattr(driver, "pimd", simulate)
    assert group.run(Atoms("HH"), None, bias=original, steps=8, seed=45) == "completed"
    assert events == ["checkpoint settings", "run length and seed", "inputs and ensemble",
                      "evaluation", "deposition", "finished"]


def test_resume_checks_external_state_before_entering_driver(group, dat, tmp_path, monkeypatch):
    state, kernels = tmp_path / "STATE", tmp_path / "KERNELS"
    dat.write_text(dat.read_text().rstrip() + f" STATE_WFILE={state} STATE_RFILE={state} STATE_WSTRIDE=4\n")
    directory = tmp_path / "ck1"
    options = dict(checkpoint_dir=directory, checkpoint_interval=4, steps=8)
    run = Mock()
    monkeypatch.setattr(driver, "pimd", run)

    def launch(resume):
        return group.run(Atoms("HH"), None, bias=PlumedBias(dat, policy="passthrough", continuation=resume),
                         **options)

    with pytest.raises(ReplicaError, match="existing checkpoint"):
        launch(True)
    run.assert_not_called()
    launch(False)
    local = run.call_args.kwargs["bias"]
    assert local.history == (state, kernels)
    state.write_bytes(b"state")
    kernels.write_bytes(b"records")
    with pytest.raises(ReplicaError, match="unused"):
        launch(False)
    local.last_update = 4
    record = local.outputs()
    assert record == {"walkers": 2, "state_sha256": hashlib.sha256(b"state").hexdigest(), "kernel_bytes": 7}
    saved = directory / "step4"
    saved.mkdir(parents=True)
    (directory / "latest").write_text("step4")
    (saved / "meta.json").write_text(json.dumps(dict(schema=checkpoint.SCHEMA, version=checkpoint.VERSION,
                                                    step=4, bias_outputs=record)))
    launch(True)
    assert run.call_count == 2
    state.write_bytes(b"other")
    with pytest.raises(ReplicaError, match="history"):
        launch(True)
    state.write_bytes(b"state")
    kernels.write_bytes(b"records\nextra")
    with pytest.raises(ReplicaError, match="history"):
        launch(True)
    assert run.call_count == 2
    group.comm.allgather = lambda local: [local, local]
    with pytest.raises(ReplicaError, match="separate checkpoint"):
        launch(True)

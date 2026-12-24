"""The protocols of PlumedReplicas on CI runners without MPI: shared histories without PLUMED's collectives, and
replica exchange between threads that stand in for the ranks."""

import hashlib
import json
import pickle
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNLater, VolumeEinstein
from turbomace.pimd import (DistanceRestraint, PlumedBias, PlumedReplicas, ReplicaError, ReplicaExchange, checkpoint,
                            driver, pimd)
from turbomace.pimd.replicas import _SharedBias, _WindowBias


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


@pytest.mark.parametrize("action", ["OPES_METAD", "METAD"])
def test_connect_uses_local_and_shared_fortran_handles(group, action):
    calls = []
    group._action = action

    def command(name, data=None):
        if name == f"checkAction {action}":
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
    ({"exchange": object()}, "without groups"),
    ({"exchange": ReplicaExchange(2, [[0, 1]])}, "without groups"),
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


def test_a_checkpointed_metad_records_its_hills(group, dat, tmp_path, monkeypatch):
    """METAD restarts from HILLS alone. Hills after the checkpoint stop the restart, with the size to cut back to."""
    hills = tmp_path / "HILLS"
    dat.write_text(f"d: DISTANCE ATOMS=1,2\nMETAD ARG=d WALKERS_MPI SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 FILE={hills}")
    options = dict(checkpoint_dir=tmp_path / "ck1", checkpoint_interval=4, steps=8)
    run = Mock()
    monkeypatch.setattr(driver, "pimd", run)

    def launch(resume=False, **changes):
        return group.run(Atoms("HH"), None, bias=PlumedBias(dat, policy="passthrough", continuation=resume),
                         **{**options, **changes})

    for changes in ({"steps": 7}, {"checkpoint_interval": 3}):
        with pytest.raises(ReplicaError, match="multiples of PACE"):
            launch(**changes)
    text = dat.read_text()
    dat.write_text(text + " ADAPTIVE=GEOM")
    with pytest.raises(ReplicaError, match="hills alone: remove ADAPTIVE"):
        launch()
    dat.write_text(text)
    launch()
    local = run.call_args.kwargs["bias"]
    assert local.history == (hills,) and group._action == "METAD"
    hills.write_bytes(b"four hills\n")
    local.last_update = 4
    record = local.outputs()
    assert record == {"walkers": 2, "hills_sha256": hashlib.sha256(b"four hills\n").hexdigest(), "hills_bytes": 11}
    saved = tmp_path / "ck1/step4"
    saved.mkdir(parents=True)
    (tmp_path / "ck1/latest").write_text("step4")
    (saved / "meta.json").write_text(json.dumps(dict(schema=checkpoint.SCHEMA, version=checkpoint.VERSION,
                                                    step=4, bias_outputs=record)))
    launch(True)
    with hills.open("ab") as stream:
        stream.write(b"a later hill\n")
    with pytest.raises(ReplicaError, match="HILLS back to its first 11 bytes"):
        launch(True)
    hills.write_bytes(b"FOUR hills\na later hill\n")
    with pytest.raises(ReplicaError, match="does not match the checkpoint$"):
        launch(True)
    assert run.call_count == 2


def test_model_agreement_allows_different_gpus_but_checks_both_programs(group, dat):
    bias = _SharedBias(dat, policy="passthrough")
    bias._replicas = group

    def config(device):
        return SimpleNamespace(model=dict(device=device, program_sha256="base"), dispersion=None,
                               walker_inputs=None, contraction=dict(full=dict(device=device, program_sha256="full")))

    records = []
    group.comm.allgather = lambda record: records.append(record) or [records[0], record]
    bias.check_config(config("cuda:0"))
    local = config("cuda:1")
    bias.check_config(local)
    assert local.model["device"] == local.contraction["full"]["device"] == "cuda:1"
    for model in (local.model, local.contraction["full"]):
        original = model["program_sha256"]
        model["program_sha256"] = "other"
        with pytest.raises(ReplicaError, match="model and inputs"):
            bias.check_config(local)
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
    assert events == ["checkpoint settings", "run length, seed and exchange", "inputs and ensemble",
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


class Ranks:
    """An intracommunicator between threads. Messages are pickled, as mpi4py does, so no rank sees another's arrays."""

    def __init__(self, size):
        self.size, self.slots, self.barrier = size, [None] * size, threading.Barrier(size, timeout=60)
        self.mail = {(a, b): queue.Queue() for a in range(size) for b in range(size)}

    def comm(self, rank):
        def allgather(record):
            self.slots[rank] = pickle.dumps(record)
            self.barrier.wait()
            records = [pickle.loads(slot) for slot in self.slots]
            self.barrier.wait()
            return records

        def sendrecv(message, dest, source):
            self.mail[rank, dest].put(pickle.dumps(message))
            return pickle.loads(self.mail[source, rank].get(timeout=60))

        return SimpleNamespace(size=self.size, Get_size=lambda: self.size, Get_rank=lambda: rank,
                               Is_inter=lambda: False, allgather=allgather, sendrecv=sendrecv)

    def run(self, job):
        """``job(rank, group)`` on every rank: the results, or the exceptions."""
        def call(rank):
            try:
                return job(rank, PlumedReplicas(self.comm(rank)))
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(self.size) as pool:
            return list(pool.map(call, range(self.size)))


CENTRES, KAPPA = [1.0, 1.15, 1.3], 2.0


def window(folder, rank, extra=""):
    path = folder / f"window{rank}.dat"
    path.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n{extra}"
                    f"r: RESTRAINT ARG=d AT={CENTRES[rank]} KAPPA={KAPPA}\n"
                    f"PRINT ARG=d,r.bias FILE={folder}/col{rank} FMT=%.17g\n")
    return PlumedBias(path)


def walker(rank, cell=None):
    atoms = Atoms("OH", positions=[[0, 0, 0], [CENTRES[rank], 0.05, 0]], cell=cell, pbc=cell is not None)
    if cell is not None:
        atoms.positions += 2  # away from the cell's faces, so that a restart keeps the atoms' images
    return atoms


def need_plumed():
    from turbomace.pimd.plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("needs PLUMED_KERNEL")


@pytest.mark.parametrize("beads, stop, cell", [(1, 12, None), (4, 13, 6 * np.eye(3)), (4, 15, None)])
def test_exchange_between_ranks_is_exchange_in_one_process(mpi, tmp_path, beads, stop, cell):
    """Three ranks reproduce three windows of one call, whole and resumed on, after and before an exchange step."""
    from turbomace.pimd.analysis import read_colvar

    need_plumed()
    def model():
        return HarmonicTrap(.01) if cell is None else VolumeEinstein(.01, 1., [[2, 2, 2], [3.1, 2, 2]], cell)

    opts = dict(beads=beads, timestep=0.5, temperature=300., seed=5, log_interval=1, trajectory_interval=1,
                log_stress=cell is not None)
    one = pimd([walker(r, cell) for r in range(3)], model(), bias=DistanceRestraint(0, 1, CENTRES, KAPPA),
               exchange=ReplicaExchange(4), steps=48, **opts)
    ranks, models = Ranks(3), [model() for _ in range(3)]

    def job(rank, group, steps=48, folder=None):
        folder = folder or tmp_path
        return group.run(walker(rank, cell), models[rank], bias=window(folder, rank), exchange=ReplicaExchange(4),
                         steps=steps, checkpoint_dir=folder / f"ck{rank}", **opts)

    whole = ranks.run(job)
    assert 0 < sum(r.exchanges[1] for r in whole) < sum(r.exchanges[0] for r in whole)
    assert all(m.calls == 49 for m in models)  # a swap brings the partner's forces: no extra model call
    split = tmp_path / "split"
    split.mkdir()
    ranks.run(lambda rank, group: job(rank, group, stop, split))
    resumed = ranks.run(lambda rank, group: job(rank, group, 48, split))
    for rank, (a, b, c) in enumerate(zip(one, whole, resumed)):
        assert a.exchanges == b.exchanges == c.exchanges and b.config["exchange"]["groups"] == [[0, 1, 2]]
        assert (a.exchange_balance is None) == (b.exchange_balance is None) == (rank == 2)
        if rank < 2:
            assert b.exchange_balance == c.exchange_balance == pytest.approx(a.exchange_balance, rel=1e-9)
        for field in a.log.dtype.names:
            np.testing.assert_allclose(b.log[field], a.log[field], rtol=0, atol=1e-10, err_msg=field)
            np.testing.assert_array_equal(c.log[field], b.log[field], err_msg=field)
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(c.beads, b.beads)
        distance = np.linalg.norm(b.trajectory[:, 1] - b.trajectory[:, 0], axis=1)
        for folder in (tmp_path, split):  # PLUMED prints the path that the rank holds after the swap
            rows = read_colvar(folder / f"col{rank}")
            np.testing.assert_allclose(rows["d"], distance, rtol=0, atol=1e-12)
            np.testing.assert_allclose(rows["r.bias"], b.log["bias"], rtol=0, atol=1e-12)


def test_unsupported_exchanges_stop_every_rank(mpi, tmp_path):
    from ase.constraints import FixAtoms

    need_plumed()
    ranks = Ranks(2)

    def refused(match, change=lambda rank, call: None):
        def job(rank, group):
            call = dict(atoms=walker(rank), model=HarmonicTrap(.01), bias=window(tmp_path, rank), steps=4, beads=2,
                        exchange=ReplicaExchange(2), checkpoint_dir=tmp_path / f"ck{rank}")
            change(rank, call)
            return group.run(call.pop("atoms"), call.pop("model"), **call)

        outcomes = ranks.run(job)
        assert all(isinstance(o, ReplicaError) for o in outcomes), outcomes
        assert all(match in str(o) for o in outcomes), outcomes

    metad = f"METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 FILE={tmp_path}/hills\n"
    refused("METAD is not in the tested subset", lambda r, c: c.update(bias=window(tmp_path, r, metad)))
    refused("policy='managed'", lambda r, c: c.update(bias=PlumedBias(c["bias"].inputs, policy="passthrough")))
    refused("without contraction", lambda r, c: c.update(constrain_centroid=object()))
    refused("unconstrained", lambda r, c: r and c["atoms"].set_constraint(FixAtoms([0])))
    refused("run length, seed and exchange", lambda r, c: c.update(exchange=ReplicaExchange(2 + r)))
    refused("run length, seed and exchange", lambda r, c: c.update(seed=r))
    refused("same temperature", lambda r, c: c.update(temperature=300 + r))
    refused("same masses, numbers", lambda r, c: r and c["atoms"].set_chemical_symbols("OHe"))
    refused("separate output files", lambda r, c: c.update(bias=PlumedBias(c["bias"].inputs, logs=[tmp_path / "log"])))
    refused("separate checkpoint directories", lambda r, c: c.update(checkpoint_dir=tmp_path / "ck"))

    def no_restraint(rank, call):
        call["bias"].inputs[0].write_text("d: DISTANCE ATOMS=1,2\n")

    refused("needs a RESTRAINT", lambda r, c: r and no_restraint(r, c))

    def diverge(rank, call):  # rank 1's energy becomes NaN between two exchanges
        call["atoms"].set_chemical_symbols("OHe")
        call["model"] = NaNLater(2 if rank else 100)

    refused("cannot drop a walker", diverge)

    def job(rank, group, steps=4):
        return group.run(walker(rank), HarmonicTrap(.01), bias=window(tmp_path, rank), exchange=ReplicaExchange(2),
                         steps=steps, beads=2, checkpoint_interval=2, checkpoint_dir=tmp_path / f"run{rank}")

    assert [r.exchanges[0] for r in ranks.run(job)] == [1, 0]
    # One rank lost its newest checkpoint.
    (tmp_path / "run1/latest").unlink()
    outcomes = ranks.run(lambda rank, group: job(rank, group, 8))
    assert all("different steps: [4, None]" in str(o) for o in outcomes)

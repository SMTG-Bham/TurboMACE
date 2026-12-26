"""PLUMED biases coordinated between MPI ranks, with one complete ring polymer on each rank.

:class:`PlumedReplicas` has two protocols. Before the ranks enter a PLUMED collective or send each other a path they
meet in a collective of their own, so a failure on one rank reaches the others as a :class:`ReplicaError` instead of
leaving them waiting.

**Shared history.** Every rank deposits into one ``OPES_METAD`` or ``METAD`` history (``WALKERS_MPI``) and feels its
bias at its own centroid. PLUMED gathers the kernels or hills of all ranks in its ``update``, and rank 0 writes them
to one file. A restart reads that history back: the ``STATE`` file of OPES, or the ``HILLS`` of METAD.

**Replica exchange.** Every rank has its own fixed restraints, and every ``interval`` steps neighbouring ranks try to
swap their paths. The pairs, random numbers and decision are those of the umbrella windows of
:mod:`turbomace.pimd.exchange`, so a group of ranks reproduces the same windows run in one process. The model and the
temperature are the same on every rank. The potential and the springs then cancel, and the biases alone decide:

``D = -beta [B_a(x_b) - B_a(x_a) + B_b(x_a) - B_b(x_b)]``.

Each rank evaluates its own PLUMED context at its partner's centroids. The tests compare the two differences with the
``getLocalDeltaBias`` and ``getForeignDeltaBias`` of PLUMED's GREX interface. TurboMACE does not use GREX here, so
any PLUMED kernel works and the output files keep the names in the input. A rank keeps its window, files, log and
random streams. An accepted swap gives it the partner's positions and momenta with the model's energies, forces and
strain derivative at them, so the model is not evaluated again. After either decision the bias is evaluated at the
path the rank now holds, before the step's one PLUMED update. The thermostat's heat absorbs the jump of
``H_P + P B``, so ``conserved`` stays continuous.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .plumed import PlumedBias, ReplicaError, parse_input, validate_input

_HISTORIES = ("OPES_METAD", "METAD")
# PLUMED rebuilds a METAD from its hills. A checkpointed one may use only keywords without any other state.
_HILLS_ONLY = {"ARG", "SIGMA", "HEIGHT", "PACE", "BIASFACTOR", "TEMP", "FILE", "LABEL", "WALKERS_MPI", "GRID_MIN",
               "GRID_MAX", "GRID_BIN", "GRID_SPACING", "CALC_RCT", "RCT_USTRIDE"}


def _shared_history(text, checkpoint=False):
    """``(action, keywords)`` of the single shared history. Only the driver can select a restart."""
    histories = []
    for action, _, keys, flags, _ in parse_input(text):
        if action == "RESTART" or "RESTART" in keys or ("STATE_RFILE" in keys and not checkpoint):
            raise ValueError("use a coordinated checkpoint to restart a shared history")
        if action in {"INCLUDE", "LOAD", "COMMITTOR"}:
            raise ValueError(f"{action} is unsupported with a shared history")
        shared = action in _HISTORIES and "WALKERS_MPI" in flags
        if not shared and (action.startswith("OPES_") or action == "METAD" or "WALKERS_MPI" in flags | set(keys)):
            raise ValueError("use OPES_METAD or METAD with WALKERS_MPI")
        for key in ("FILE", "STATE_WFILE", "STATE_RFILE"):
            if key in keys and not Path(keys[key]).is_absolute():
                raise ValueError(f"use an absolute {key} with a shared history")
        if shared:
            if "FILE" not in keys:
                raise ValueError(f"give {action} an explicit absolute FILE for the shared history")
            histories.append((action, {**keys, **dict.fromkeys(flags, "")}))
    if len(histories) != 1:
        raise ValueError("expected exactly one OPES_METAD or METAD with WALKERS_MPI")
    return histories[0]


def _checkpoint_files(action, keys, steps, interval):
    """The files a restart needs, after checking that PLUMED completes them at every checkpoint.

    PLUMED skips deposition on the first update after a restart, so that step must not be a deposition."""
    pace = int(keys.get("PACE", 0))
    if action == "METAD":
        other = sorted(set(keys) - _HILLS_ONLY)
        if other:
            raise ValueError(f"a restart rebuilds METAD from its hills alone: remove {', '.join(other)}")
        if pace < 2 or steps % pace or interval % pace:
            raise ValueError("use PACE >= 2, and checkpoint_interval and steps multiples of PACE")
        return (Path(keys["FILE"]),)
    # The kernel list lacks information that the OPES state file holds.
    if not keys.get("STATE_WFILE") or keys.get("STATE_RFILE") != keys["STATE_WFILE"]:
        raise ValueError("shared checkpoints need identical STATE_RFILE and STATE_WFILE")
    state, kernels = Path(keys["STATE_WFILE"]), Path(keys["FILE"])
    if state.resolve() == kernels.resolve():
        raise ValueError("use distinct files for OPES state and kernels")
    stride = int(keys.get("STATE_WSTRIDE", 0))
    if not keys.get("SIGMA") or "ADAPTIVE_SIGMA_STRIDE" in keys:
        raise ValueError("shared checkpoints require explicit OPES SIGMA")
    if pace < 2 or stride <= 0 or stride % pace or steps % stride or interval % stride:
        raise ValueError("use PACE >= 2, STATE_WSTRIDE a positive multiple of PACE and "
                         "checkpoint_interval and steps multiples of STATE_WSTRIDE")
    return state, kernels


def _digest(path, size=None):
    """SHA-256 of a file, or of its first ``size`` bytes."""
    digest, left = hashlib.sha256(), path.stat().st_size if size is None else size
    with path.open("rb") as stream:
        while left > 0 and (block := stream.read(min(left, 1 << 20))):
            digest.update(block)
            left -= len(block)
    return digest.hexdigest()


def _history(paths, walkers, size=None):
    """The identity of a shared history. PLUMED appends to its last file: count only the first ``size`` bytes."""
    *state, records = paths
    size = records.stat().st_size if size is None else size
    if state:
        return {"walkers": walkers, "state_sha256": _digest(state[0]), "kernel_bytes": size}
    return {"walkers": walkers, "hills_sha256": _digest(records, size), "hills_bytes": size}


class PlumedReplicas:
    """PLUMED-biased walkers on the ranks of a caller-owned mpi4py intracommunicator, one per rank.

    Call :meth:`run` on every rank, on the main thread, with one structure per rank. Each rank owns its model and all
    its beads. A one-bead run samples classical nuclei. The ranks either share one OPES or metadynamics history,
    which needs a PLUMED kernel built with the MPI implementation of mpi4py, or exchange their paths between fixed
    restraints of their own, which works with any kernel (see :mod:`turbomace.pimd.replicas`).
    """

    def __init__(self, comm):
        from mpi4py import MPI

        self._check_thread()
        if comm == MPI.COMM_NULL or comm.Is_inter() or comm.Get_size() < 2:
            raise ValueError("PlumedReplicas needs an intracommunicator with at least two ranks")
        self.comm = comm
        self.rank = comm.Get_rank()
        self._intra = MPI.COMM_SELF
        self._action = "OPES_METAD"  # the action that holds the shared history of this run

    @staticmethod
    def _check_thread():
        from mpi4py import MPI

        if not MPI.Is_thread_main() or MPI.Query_thread() < MPI.THREAD_FUNNELED:
            raise ValueError("PlumedReplicas requires the MPI main thread and MPI_THREAD_FUNNELED or higher")

    def _gather(self, stage, value=None, error=None):
        # The exception path must enter the same collective as a healthy peer.
        # Check for errors before comparing stages, including failures before init.
        records = self.comm.allgather((stage, value, error))
        for rank, (where, _, message) in enumerate(records):
            if message:
                raise ReplicaError(f"PLUMED rank {rank} at {where}: {message}")
        if any(where != stage for where, _, _ in records):
            raise ReplicaError(f"PLUMED ranks disagree at {records[0][0]}")
        return [v for _, v, _ in records]

    def _agree(self, stage, value=None):
        values = self._gather(stage, value)
        if any(v != values[0] for v in values[1:]):
            raise ReplicaError(f"PLUMED ranks disagree at {stage}")

    def _latest(self, directory):
        """The record of the newest checkpoint in this rank's own ``directory`` (None before the first)."""
        from . import checkpoint

        directories = self._gather("checkpoint directories", str(Path(directory).resolve()))
        if len(set(directories)) != len(directories):
            raise ReplicaError("use separate checkpoint directories on each rank")
        path = checkpoint.latest(directory)
        return None if path is None else checkpoint.read_meta(path)

    def _check_history(self, meta, paths, continuation):
        """The shared files must hold exactly the history of the checkpoint."""
        if continuation != (meta is not None):
            raise ValueError("continuation=True must match an existing checkpoint on every rank")
        if meta is None:
            if any(p.exists() for p in paths):
                raise ValueError("a fresh checkpointed run needs unused paths for its shared history")
            return
        saved, walkers = meta.get("bias_outputs") or {}, self.comm.size
        if meta.get("failed") or saved != _history(paths, walkers):
            size, hint = saved.get("hills_bytes", saved.get("kernel_bytes")), ""
            if size is not None and paths[-1].stat().st_size > size and saved == _history(paths, walkers, size):
                hint = f": cut {paths[-1]} back to its first {size} bytes, since later records follow them"
            raise ValueError(f"the shared PLUMED history or group size does not match the checkpoint{hint}")
        self._agree("checkpoint step and history", (meta["step"], saved))

    def _connect(self, kernel):
        """Set PLUMED's simulation and root communicators before init."""
        found = np.zeros(1, dtype=np.intc)
        kernel.cmd(f"checkAction {self._action}", found)
        if not found[0]:
            build = " (build with PLUMED_OPES=1)" if self._action.startswith("OPES_") else ""
            raise RuntimeError(f"PLUMED kernel lacks {self._action}{build}")
        # The Fortran interface takes MPI_Fint by address, including via Cython.
        inter = np.array([self.comm.py2f()], dtype=np.intc)
        intra = np.array([self._intra.py2f()], dtype=np.intc)
        try:
            kernel.cmd("setMPIFComm", intra)
        except Exception as exc:
            raise RuntimeError(f"a shared history needs an MPI-enabled PLUMED kernel: {exc}") from exc
        self._agree("kernel setup")
        kernel.cmd("GREX setMPIFIntercomm", inter)
        kernel.cmd("GREX setMPIFIntracomm", intra)
        # A rank can still fail while binding GREX. Keep its peers out of
        # the collective init until every rank has attached both communicators.
        self._agree("GREX setup")
        kernel.cmd("GREX init")

    def _share(self, bias, options):
        """This rank's part in the shared history of the common input."""
        if bias.policy != "passthrough" or bias.backend != "python":
            raise ValueError("a shared history requires policy='passthrough' and backend='python'")
        directory = options.get("checkpoint_dir")
        interval, steps = options.get("checkpoint_interval", 0), options.get("steps", 1000)
        self._action, keys = _shared_history(bias.inputs[0].read_text(), checkpoint=directory is not None)
        local = _SharedBias(bias.inputs, logs=[str(bias.logs[0]) + f".rank{self.rank}"], kernel=bias.kernel_path,
                            policy="passthrough", charges=bias.charges, continuation=bias.continuation)
        local._replicas = self
        if directory is not None:
            local.history = _checkpoint_files(self._action, keys, steps, interval)
            self._check_history(self._latest(directory), local.history, bias.continuation)
        elif bias.continuation or interval:
            raise ValueError("continuing a shared history requires checkpoint_dir")
        return local

    def _window(self, atoms, bias, options):
        """This rank's own fixed restraints, after checking that no other rank writes its files."""
        if bias.policy != "managed":
            raise ValueError("replica exchange between ranks requires policy='managed'")
        if atoms.constraints or any(options.get(k) is not None
                                    for k in ("freeze_centroid", "constrain_centroid", "contraction")):
            raise ValueError("replica exchange between ranks needs unconstrained walkers without contraction")
        text = bias.inputs[0].read_text()
        info = validate_input(text)
        if not any(action == "RESTRAINT" for action, *_ in parse_input(text)):
            raise ValueError("replica exchange between ranks needs a RESTRAINT on every rank")
        files = self._gather("output files", [os.path.realpath(f) for f in (bias.logs[0], *info["files"])])
        files = [f for rank in files for f in rank]
        if len(set(files)) != len(files):
            raise ReplicaError("use a separate PLUMED log and separate output files on each rank")
        if options.get("checkpoint_dir") is not None:
            meta = self._latest(options["checkpoint_dir"]) or {"step": None}
            if meta.get("failed"):
                raise ValueError("the checkpoint lacks the walker of this rank")
            steps = self._gather("checkpoint step", meta["step"])
            if any(s != steps[0] for s in steps):
                raise ReplicaError(f"the ranks have checkpoints of different steps: {steps}")
        local = _WindowBias(bias.inputs, logs=bias.logs, kernel=bias.kernel_path, charges=bias.charges,
                            backend=bias.backend)
        local.group = self
        return local

    def run(self, atoms, model, *, bias, exchange=None, **options):
        """Run :func:`~turbomace.pimd.pimd` on one structure per rank, collectively.

        Parameters
        ----------
        atoms : ase.Atoms
            This rank's walker. All ranks need the same atoms, masses and cell.
        model : TurboMACE
            This rank's model. Ranks can use different GPUs, but need the same model.
        bias : PlumedBias
            One input. Without ``exchange``: the same trusted input on every rank (``policy="passthrough"``), with
            one ``OPES_METAD`` or ``METAD`` that has ``WALKERS_MPI``. With ``exchange``: this rank's own fixed
            restraints in the managed input subset, with a log and output files that no other rank writes.
        exchange : ReplicaExchange, optional
            Swap paths between neighbouring ranks every ``interval`` steps. The communicator is the group, so give
            the ranks their windows in order along the collective variable. ``PIMDResult.exchanges`` and
            ``exchange_balance`` on each rank describe its pair with the next rank.
        **options
            Options of :func:`~turbomace.pimd.pimd`, the same on every rank apart from ``device`` and
            ``checkpoint_dir``. Pass a common ``seed``, since the rank separates the noise streams. To continue a
            run, pass the same directories and a larger ``steps``, with ``continuation=True`` on the bias of a
            shared history.

        Returns
        -------
        PIMDResult
            The result of this rank's walker.

        Raises
        ------
        ReplicaError
            On every rank, when one of them failed or their settings differ.
        """
        from ase import Atoms

        from ..multi_gpu import MultiGPU
        from .driver import pimd
        from .exchange import ReplicaExchange

        self._check_thread()
        try:
            if not isinstance(atoms, Atoms) or type(bias) is not PlumedBias or len(bias.inputs) != 1:
                raise ValueError("supply one ASE structure and one PlumedBias input per rank")
            if isinstance(model, MultiGPU) or "structure_ids" in options or options.get("barostat") is not None:
                raise ValueError("use one model per rank, fixed cell and automatic structure_ids")
            if exchange is not None and (not isinstance(exchange, ReplicaExchange) or exchange.groups is not None):
                raise ValueError("exchange must be a ReplicaExchange without groups: the ranks are the group")
            self._agree("checkpoint settings", (options.get("checkpoint_dir") is not None,
                                                options.get("checkpoint_interval", 0), bias.continuation))
            self._agree("run length, seed and exchange", (options.get("steps", 1000), options.get("seed", 0),
                                                          None if exchange is None else exchange.interval))
            if exchange is None:
                local = self._share(bias, options)
            else:
                local = self._window(atoms, bias, options)
                options = dict(options, exchange=exchange)
            result = pimd(atoms, model, bias=local, structure_ids=[self.rank], **options)
            self._agree("finished")
            return result
        except ReplicaError:
            raise
        except Exception as exc:
            self._gather("run", error=f"{type(exc).__name__}: {exc}")
            raise


class _RankBias(PlumedBias):
    # A distinct type keeps the driver's speculative CUDA PLUMED evaluation
    # (which can repeat a step on just one rank) off this collective path.
    def drop(self, walkers):
        raise RuntimeError("cannot drop a walker from a group of ranks")


class _SharedBias(_RankBias):
    """One rank's walker of a shared history."""

    def check_config(self, config):
        """Compare checkpoint identities once, allowing rank-local GPU placement."""
        def identity(record):
            return {key: value for key, value in record.items() if key != "device"}

        correction = config.contraction
        if correction is not None:
            correction = dict(correction, full=identity(correction["full"]))
        self._replicas._agree("model and inputs", (
            identity(config.model), config.dispersion, config.walker_inputs, correction,
        ))

    def setup(self, state, timestep_fs, restart=False, alive=None):
        if state.W != 1 or (alive is not None and not np.array_equal(alive, [True])):
            raise ValueError("a shared history requires one live walker per rank")
        info = self.describe()
        self._replicas._agree("inputs and ensemble", (
            info["input_sha256"], info["kernel_version"], info.get("charges_sha256"),
            state.P, float(timestep_fs), state.temperature.tolist(), state.numbers.tolist(),
            state.masses.tolist(), state.cells.tolist(), state.pbc.tolist(),
        ))
        super().setup(state, timestep_fs, restart=restart, alive=alive)

    def outputs(self):
        # Wait for rank zero to finish writing the shared files before any
        # rank reads them. Never truncate or overwrite PLUMED's history here.
        self._replicas._agree("checkpoint", self.last_update)
        record = _history(self.history, self._replicas.comm.size)
        self._replicas._agree("shared history", record)
        return record

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        self._replicas._agree("evaluation", int(step))
        return super().evaluate(step, state, checkpoint, centroids)

    def commit(self, step):
        self._replicas._agree("deposition", int(step))
        super().commit(step)


class _WindowBias(_RankBias):
    """One rank's fixed restraints, between which the ranks of ``group`` exchange their paths."""

    def plan(self, exchange):
        """The exchange record of the run configuration, which a restart must match."""
        return {"interval": exchange.interval, "kind": "ranks", "groups": [list(range(self.group.comm.size))]}

    def check_config(self, config):
        """Only the restraints and the starting points of the walkers may differ between the ranks."""
        record = config.to_dict()
        for field in ("bias", "structure_ids", "init", "initial_beads", "versions"):
            del record[field]
        record["model"].pop("device", None)
        records = self.group._gather("run settings", record)
        differ = sorted(field for field in record if any(r[field] != records[0][field] for r in records))
        if differ:
            raise ReplicaError(f"replica exchange needs the same {', '.join(differ)} on every rank")

    def exchange(self, run, step):
        """Try to swap this rank's path with a neighbour's at ``step`` of the driver's ``run`` (module docstring)."""
        import torch

        from ..md.exchange import balance_add, metropolis
        from .exchange import uniforms

        group, state = self.group, run.state
        attempt = step // run.exchange[0]
        lower = group.rank - (group.rank - (attempt - 1) % 2) % 2  # the lower rank of this rank's pair
        paired = 0 <= lower < group.comm.size - 1
        path = [t for t in (state.q, state.p, run.E, run.F, run.Wv) if t is not None]
        sent = [t.detach().cpu().numpy() for t in path]
        group._agree("replica exchange", step)  # every rank is here, so a partner cannot be missing below
        change = 0.0
        if paired:
            partner = 2 * lower + 1 - group.rank
            received = group.comm.sendrecv(sent, dest=partner, source=partner)
            self.discard_evaluation(step)
            trial, _, _ = self.evaluate(step, state, centroids=received[0].mean(0))
            change = float(trial[0]) - float(run.B[0])
        changes = group._gather("bias differences", change)
        if not paired:
            return
        # Both ranks of a pair decide from the same numbers.
        delta = torch.tensor([-(changes[lower] + changes[lower + 1]) / float(state.kt()[0])], dtype=torch.float64)
        accept = bool(metropolis(delta, uniforms(torch.tensor([lower]), attempt, run.config.seed)))
        if group.rank == lower:  # as in one process, the lower walker holds the pair's record
            run.ex_counts[0, 0] += 1
            run.ex_counts[0, 1] += int(accept)
            row = torch.zeros(1, dtype=torch.int64, device=state.device)
            run.ex_balance = balance_add(run.ex_balance, row, delta.to(state.device))
        h_old = run._hamiltonian()
        if accept:
            for mine, theirs in zip(path, received):
                mine.copy_(torch.as_tensor(theirs, device=state.device))
            run.forces.rebuild(state)
            if run.forces.polar:
                run._evaluate(False, step)  # the multipoles of the new path
        self.discard_evaluation(step)
        run._bias_eval(step, run._checkpoint_due(step))
        run.heat_atom_base = run.heat_atom_base + (h_old - run._hamiltonian())

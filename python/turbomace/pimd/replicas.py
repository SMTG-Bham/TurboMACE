"""Collective OPES sampling with one complete ring polymer per MPI process."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .plumed import PlumedBias, ReplicaError, parse_input


def _check_opes(text, checkpoint=False):
    """Find the single shared history. Only the driver can select a restart."""
    histories = []
    for action, _, keys, flags, _ in parse_input(text):
        if action == "RESTART" or "RESTART" in keys or ("STATE_RFILE" in keys and not checkpoint):
            raise ValueError("use a coordinated checkpoint for shared OPES restart")
        if action in {"INCLUDE", "LOAD", "COMMITTOR", "METAD"}:
            raise ValueError(f"{action} is unsupported in an OPES group")
        if action.startswith("OPES_") or "WALKERS_MPI" in flags or "WALKERS_MPI" in keys:
            if action != "OPES_METAD" or "WALKERS_MPI" not in flags:
                raise ValueError("use OPES_METAD with WALKERS_MPI")
            histories.append(keys)
        for key in ("FILE", "STATE_WFILE", "STATE_RFILE"):
            if key in keys and not Path(keys[key]).is_absolute():
                raise ValueError(f"use an absolute {key} for shared OPES")
        if action == "OPES_METAD" and "FILE" not in keys:
            raise ValueError("give OPES_METAD an explicit absolute FILE for the shared kernels")
    if len(histories) != 1:
        raise ValueError("expected exactly one OPES_METAD with WALKERS_MPI")
    return histories[0]


def _checkpoint_files(keys, steps, interval):
    """An OPES state file captures information missing from the kernel list."""
    if not keys.get("STATE_WFILE") or keys.get("STATE_RFILE") != keys["STATE_WFILE"]:
        raise ValueError("shared checkpoints need identical STATE_RFILE and STATE_WFILE")
    state, kernels = Path(keys["STATE_WFILE"]), Path(keys["FILE"])
    if state.resolve() == kernels.resolve():
        raise ValueError("use distinct files for OPES state and kernels")
    pace, stride = int(keys.get("PACE", 0)), int(keys.get("STATE_WSTRIDE", 0))
    if not keys.get("SIGMA") or "ADAPTIVE_SIGMA_STRIDE" in keys:
        raise ValueError("shared checkpoints require explicit OPES SIGMA")
    # PLUMED skips deposition on the first update after a restart.
    if pace < 2 or stride <= 0 or stride % pace or steps % stride or interval % stride:
        raise ValueError("use PACE >= 2, STATE_WSTRIDE a positive multiple of PACE and "
                         "checkpoint_interval and steps multiples of STATE_WSTRIDE")
    return state, kernels


def _history(paths, size):
    state, kernels = paths
    digest = hashlib.sha256()
    with state.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"walkers": size, "state_sha256": digest.hexdigest(), "kernel_bytes": kernels.stat().st_size}


class PlumedReplicas:
    """One shared OPES bias per caller-owned mpi4py intracommunicator.

    Call :meth:`run` on every rank, on the main thread, with one structure per
    rank. Each rank owns its model and all its beads. A one-bead run samples
    classical nuclei. PLUMED and mpi4py must use the same MPI implementation.
    Use a fixed cell and the Python PLUMED backend.
    """

    def __init__(self, comm):
        from mpi4py import MPI

        self._check_thread()
        if comm == MPI.COMM_NULL or comm.Is_inter() or comm.Get_size() < 2:
            raise ValueError("shared OPES needs an intracommunicator with at least two ranks")
        self.comm = comm
        self.rank = comm.Get_rank()
        self._intra = MPI.COMM_SELF

    @staticmethod
    def _check_thread():
        from mpi4py import MPI

        if not MPI.Is_thread_main() or MPI.Query_thread() < MPI.THREAD_FUNNELED:
            raise ValueError("shared OPES requires the MPI main thread and MPI_THREAD_FUNNELED or higher")

    def _gather(self, stage, value=None, error=None):
        # The exception path must enter the same collective as a healthy peer.
        # Check for errors before comparing stages, including failures before init.
        records = self.comm.allgather((stage, value, error))
        for rank, (where, _, message) in enumerate(records):
            if message:
                raise ReplicaError(f"OPES rank {rank} at {where}: {message}")
        if any(where != stage for where, _, _ in records):
            raise ReplicaError(f"OPES ranks disagree at {records[0][0]}")
        return [v for _, v, _ in records]

    def _agree(self, stage, value=None):
        values = self._gather(stage, value)
        if any(v != values[0] for v in values[1:]):
            raise ReplicaError(f"OPES ranks disagree at {stage}")

    def _checkpoint(self, directory, paths, continuation):
        from . import checkpoint

        directory = Path(directory).resolve()
        directories = self._gather("checkpoint directories", str(directory))
        if len(set(directories)) != len(directories):
            raise ReplicaError("use separate checkpoint directories on each rank")
        path = checkpoint.latest(directory)
        if continuation != (path is not None):
            raise ValueError("continuation=True must match an existing checkpoint on every rank")
        if path is None:
            if any(p.exists() for p in paths):
                raise ValueError("fresh checkpointed OPES runs need unused state and kernel paths")
            return
        meta = checkpoint.read_meta(path)
        if meta.get("failed") or meta.get("bias_outputs") != _history(paths, self.comm.size):
            raise ValueError("the shared OPES history or group size does not match the checkpoint")
        self._agree("checkpoint step and history", (meta["step"], meta["bias_outputs"]))

    def _connect(self, kernel):
        """Set PLUMED's simulation and root communicators before init."""
        found = np.zeros(1, dtype=np.intc)
        kernel.cmd("checkAction OPES_METAD", found)
        if not found[0]:
            raise RuntimeError("PLUMED kernel lacks OPES_METAD (build with PLUMED_OPES=1)")
        # The Fortran interface takes MPI_Fint by address, including via Cython.
        inter = np.array([self.comm.py2f()], dtype=np.intc)
        intra = np.array([self._intra.py2f()], dtype=np.intc)
        try:
            kernel.cmd("setMPIFComm", intra)
        except Exception as exc:
            raise RuntimeError(f"shared OPES needs an MPI-enabled PLUMED kernel: {exc}") from exc
        self._agree("kernel setup")
        kernel.cmd("GREX setMPIFIntercomm", inter)
        kernel.cmd("GREX setMPIFIntracomm", intra)
        kernel.cmd("GREX init")

    def run(self, atoms, model, *, bias, **options):
        """Collectively run :func:`pimd` on one ASE structure per rank.

        Supply identical trusted passthrough inputs and a common seed. Rank
        IDs separate the noise streams. Use distinct output paths per group.
        To resume, set continuation=True on the bias and pass the original
        per-rank checkpoint directories and a cumulative step count.
        """
        from ase import Atoms

        from ..multi_gpu import MultiGPU
        from .driver import pimd

        self._check_thread()
        try:
            if not isinstance(atoms, Atoms) or type(bias) is not PlumedBias or len(bias.inputs) != 1:
                raise ValueError("supply one ASE structure and one PlumedBias input per rank")
            if bias.policy != "passthrough" or bias.backend != "python":
                raise ValueError("shared OPES requires policy='passthrough' and backend='python'")
            if isinstance(model, MultiGPU) or "structure_ids" in options or any(
                    options.get(k) is not None for k in ("exchange", "barostat")):
                raise ValueError("use one model per rank, fixed cell, no exchange and automatic structure_ids")
            directory = options.get("checkpoint_dir")
            interval, steps = options.get("checkpoint_interval", 0), options.get("steps", 1000)
            self._agree("checkpoint settings", (directory is not None, interval, bias.continuation))
            self._agree("run length and seed", (steps, options.get("seed", 0)))
            keys = _check_opes(bias.inputs[0].read_text(), checkpoint=directory is not None)
            local = _SharedBias(bias.inputs, logs=[str(bias.logs[0]) + f".rank{self.rank}"],
                                kernel=bias.kernel_path, policy="passthrough", charges=bias.charges,
                                continuation=bias.continuation)
            local._replicas = self
            if directory is not None:
                local.history = _checkpoint_files(keys, steps, interval)
                self._checkpoint(directory, local.history, bias.continuation)
            elif bias.continuation or interval:
                raise ValueError("shared OPES continuation requires checkpoint_dir")
            result = pimd(atoms, model, bias=local, structure_ids=[self.rank], **options)
            self._agree("finished")
            return result
        except ReplicaError:
            raise
        except Exception as exc:
            self._gather("run", error=f"{type(exc).__name__}: {exc}")
            raise


class _SharedBias(PlumedBias):
    # A distinct type keeps the driver's speculative CUDA PLUMED evaluation
    # (which can repeat a step on just one rank) off this collective path.
    def check_model(self, config):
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
            raise ValueError("shared OPES requires one live walker per rank")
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
        self._replicas._agree("shared OPES history", record)
        return record

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        self._replicas._agree("evaluation", int(step))
        return super().evaluate(step, state, checkpoint, centroids)

    def commit(self, step):
        self._replicas._agree("deposition", int(step))
        super().commit(step)

    def drop(self, walkers):
        raise RuntimeError("cannot drop a walker from a shared OPES group")

"""Collective OPES sampling with one complete ring polymer per MPI process."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .plumed import PlumedBias, ReplicaError, parse_input


def _check_opes(text):
    """Limit the initial protocol to one fresh history and ordinary CVs."""
    histories = 0
    for action, _, keys, flags, _ in parse_input(text):
        if action == "RESTART" or keys.keys() & {"STATE_RFILE", "RESTART"}:
            raise ValueError("shared OPES restart is unsupported")
        if action in {"INCLUDE", "LOAD", "COMMITTOR", "METAD"}:
            raise ValueError(f"{action} is unsupported in an OPES group")
        if action.startswith("OPES_") or "WALKERS_MPI" in flags or "WALKERS_MPI" in keys:
            if action != "OPES_METAD" or "WALKERS_MPI" not in flags:
                raise ValueError("use OPES_METAD with WALKERS_MPI")
            histories += 1
        for key in ("FILE", "STATE_WFILE"):
            if key in keys and not Path(keys[key]).is_absolute():
                raise ValueError(f"use an absolute {key} for shared OPES")
        if action == "OPES_METAD" and "FILE" not in keys:
            raise ValueError("give OPES_METAD an explicit absolute FILE for the shared kernels")
    if histories != 1:
        raise ValueError("expected exactly one OPES_METAD with WALKERS_MPI")


class PlumedReplicas:
    """One shared OPES bias per caller-owned mpi4py intracommunicator.

    Call :meth:`run` on every rank, on the main thread, with one structure per
    rank. Each rank owns its model and all its beads. A one-bead run samples
    classical nuclei. PLUMED and mpi4py must use the same MPI implementation.
    Only fresh, fixed-cell runs with the Python PLUMED backend are supported.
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

    def _agree(self, stage, value=None, error=None):
        # The exception path must enter the same collective as a healthy peer.
        # Check for errors before comparing stages, including failures before init.
        records = self.comm.allgather((stage, value, error))
        for rank, (where, _, message) in enumerate(records):
            if message:
                raise ReplicaError(f"OPES rank {rank} at {where}: {message}")
        if any(record != records[0] for record in records[1:]):
            raise ReplicaError(f"OPES ranks disagree at {records[0][0]}")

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
            if bias.continuation or options.get("checkpoint_dir") is not None or options.get("checkpoint_interval"):
                raise ValueError("shared OPES checkpoint and continuation are not supported")
            if isinstance(model, MultiGPU) or "structure_ids" in options or any(
                    options.get(k) is not None for k in ("exchange", "barostat")):
                raise ValueError("use one model per rank, fixed cell, no exchange and automatic structure_ids")
            _check_opes(bias.inputs[0].read_text())
            local = _SharedBias(bias.inputs, logs=[str(bias.logs[0]) + f".rank{self.rank}"],
                                kernel=bias.kernel_path, policy="passthrough", charges=bias.charges)
            local._replicas = self
            self._agree("run length and seed", (options.get("steps", 1000), options.get("seed", 0)))
            result = pimd(atoms, model, bias=local, structure_ids=[self.rank], **options)
            self._agree("finished")
            return result
        except ReplicaError:
            raise
        except Exception as exc:
            self._agree("run", error=f"{type(exc).__name__}: {exc}")
            raise


class _SharedBias(PlumedBias):
    # A distinct type keeps the driver's speculative CUDA PLUMED evaluation
    # (which can repeat a step on just one rank) off this collective path.
    def setup(self, state, timestep_fs, restart=False, alive=None):
        if restart or alive is not None or state.W != 1:
            raise ValueError("shared OPES requires one fresh walker per rank")
        info = self.describe()
        self._replicas._agree("inputs and ensemble", (
            info["input_sha256"], info["kernel_version"], info.get("charges_sha256"),
            state.P, float(timestep_fs), state.temperature.tolist(), state.numbers.tolist(),
            state.masses.tolist(), state.cells.tolist(), state.pbc.tolist(),
        ))
        super().setup(state, timestep_fs)

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        self._replicas._agree("evaluation", int(step))
        return super().evaluate(step, state, checkpoint, centroids)

    def commit(self, step):
        self._replicas._agree("deposition", int(step))
        super().commit(step)

    def drop(self, walkers):
        raise RuntimeError("cannot drop a walker from a shared OPES group")

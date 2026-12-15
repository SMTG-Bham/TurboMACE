"""Opt-in PLUMED MPI integration, one complete PIMD walker on each rank."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .plumed import PlumedBias, parse_input, validate_input


class ReplicaError(RuntimeError):
    """An error already communicated to all replicas."""


class PlumedReplicas:
    """Run a PLUMED shared bias or exchange a pair of fixed restraints.

    Each rank owns a full local system. Pass the same mpi4py communicator
    on all ranks. The kernel and mpi4py must use the same MPI library.
    For shared histories use a common WALKERS_MPI input. For pairwise GREX
    specify ``exchange_interval`` and use a stateless input per rank.
    """

    def __init__(self, comm, *, exchange_interval=None):
        from mpi4py import MPI

        if comm.Get_size() < 2 or comm.Is_inter():
            raise ValueError("PLUMED replicas require an intracommunicator with at least two ranks")
        if exchange_interval is not None and (comm.Get_size() != 2 or exchange_interval < 1
                                              or int(exchange_interval) != exchange_interval):
            raise ValueError("GREX needs two ranks and a positive integer exchange_interval")
        self.intra, self.comm = MPI.COMM_SELF, comm
        self.rank, self.size = comm.Get_rank(), comm.Get_size()
        self.interval = None if exchange_interval is None else int(exchange_interval)
        self.decisions = []

    def _gather(self, stage, value=None, error=None):
        # A rank failing between collectives joins its peers' next rendezvous.
        # Never continue to an action collective with a missing walker.
        records = self.comm.allgather((stage, value, error))
        for rank, (where, _, message) in enumerate(records):
            if message:
                raise ReplicaError(f"PLUMED replica {rank} at {where}: {message}")
        for where, _, _ in records:
            if where != records[0][0]:
                raise ReplicaError(f"replicas reached different stages: {where} and {records[0][0]}")
        return [row[1] for row in records]

    def _agree(self, stage, value):
        values = self._gather(stage, value)
        if any(v != values[0] for v in values):
            raise ReplicaError(f"PLUMED replicas disagree on {stage}")

    def _validate(self, run, path):
        from . import checkpoint

        cfg = run.config
        meta = checkpoint.read_meta(path) if path else {}
        if meta.get("failed"):
            raise ValueError("a coordinated checkpoint cannot omit a failed walker")
        if path and meta.get("replica_state") != self._state():
            raise ValueError("external PLUMED state does not match the replica checkpoint")
        self._agree("run and checkpoint", (cfg.beads, cfg.steps, cfg.seed, cfg.timestep, cfg.temperature,
                                          cfg.checkpoint_interval, meta.get("step"), cfg.numbers, cfg.masses,
                                          cfg.cells, cfg.pbc, self.interval, cfg.bias["kernel_version"],
                                          cfg.bias["backend"]))
        directories = self._gather("checkpoint directories", str(run.dir.resolve()) if run.dir else None)
        if any(directories) and (not all(directories) or len(set(directories)) != self.size):
            raise ReplicaError("use a separate checkpoint directory for every rank")
        if self.interval is not None and (cfg.beads != 1 or cfg.fixed or cfg.freeze_centroid or cfg.constrain_centroid
                                          or cfg.contraction or cfg.path_integral != "trotter" or run.gle is not None):
            raise ValueError("GREX requires one unconstrained bead and no contraction or GLE")

    def _state(self):
        """Identity of explicitly declared, PLUMED-owned files. Never truncate these."""
        result = {}
        for p in self._files:
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            result[str(p)] = digest.hexdigest()
        return result

    def run(self, atoms, model, *, bias, state_files=(), **options):
        """Collective call to ``pimd`` with one structure and a separate checkpoint directory per rank.

        Supply the actual shared restart files in ``state_files`` when checkpointing a
        shared history. The driver compares their digests before any continuation.
        """
        from ase import Atoms

        from .driver import pimd

        self.decisions = []
        self.stage = "setup"
        try:
            if not isinstance(atoms, Atoms) or type(bias) is not PlumedBias or len(bias.inputs) != 1:
                raise ValueError("supply one ASE structure and one PLUMED input per rank")
            if bias.mode != "passthrough" or bias.overlap or bias.threads != 1:
                raise ValueError("coordinated PLUMED requires synchronous passthrough with one thread")
            if type(model).__name__ == "MultiGPU" or options.get("barostat") or options.get("exchange"):
                raise ValueError("use one device per rank, fixed cell and no driver exchange")
            obj = bias.subset([0])
            text = obj.inputs[0].read_text()
            self._files = [Path(p).resolve() for p in state_files]
            if self.interval is None:
                histories = [(name, keys) for name, _, keys, flags, _ in parse_input(text)
                             if "WALKERS_MPI" in flags]
                if not histories or any(name not in ("OPES_METAD", "METAD") for name, _ in histories):
                    raise ValueError("a shared PLUMED history needs METAD or OPES_METAD with WALKERS_MPI")
                if options.get("checkpoint_dir") and not self._files:
                    raise ValueError("declare state_files for shared PLUMED checkpoints")
                for name, keys in histories:
                    if obj.restart_step is not None and (obj.restart_step + 1) % int(keys["PACE"]) == 0:
                        raise ValueError("PLUMED skips deposition on its first update. Resume from a checkpoint "
                                         "whose next step is not a deposition")
                    if options.get("checkpoint_dir"):
                        if name == "OPES_METAD" and ("STATE_RFILE" not in keys or
                                                    keys.get("STATE_WFILE") != keys["STATE_RFILE"]):
                            raise ValueError("use the same OPES STATE_RFILE and STATE_WFILE")
                        stride = int(keys.get("STATE_WSTRIDE", 0))
                        if stride > 0 and (options.get("steps", 1000) % stride
                                           or options.get("checkpoint_interval", 0) % stride):
                            raise ValueError("align checkpoint_interval and the last step with STATE_WSTRIDE")
                        path = keys.get("STATE_WFILE") if name == "OPES_METAD" else keys.get("FILE", "HILLS")
                        if Path(path).resolve() not in self._files:
                            raise ValueError(f"state_files must include {path}")
                signature = hashlib.sha256(text.encode()).hexdigest()
            else:
                validate_input(text, allow_metad=False)
                if not any(name == "RESTRAINT" for name, *_ in parse_input(text)):
                    raise ValueError("GREX is qualified for fixed restraints only")
                signature = None
            self._agree("replica protocol", (self.interval, signature, obj.restart_step,
                                           bool(options.get("checkpoint_dir")), self._files))
            obj.logs = [Path(str(obj.logs[0]) + f".rank{self.rank}")]
            obj._replicas = self
            options.setdefault("structure_ids", [self.rank])
            result = pimd(atoms, model, bias=obj, **options)
            self._gather("finished")
            return result
        except ReplicaError:
            raise
        except Exception as exc:
            self._gather(self.stage, error=f"{type(exc).__name__}: {exc}")
            raise

    def _exchange(self, run, step):
        """Hamiltonian exchange at equal temperature. Only the paths change ownership."""
        import torch

        state = run.state
        partner = 1 - self.rank
        old_h = run._hamiltonian()
        original = torch.stack((state.q, state.p))
        received = self.comm.sendrecv(original.cpu().numpy(), dest=partner, source=partner)
        trial = torch.as_tensor(received, device=state.device)
        original_u = float(run.E[0, 0])
        state.q.copy_(trial[0])
        run._evaluate(True)
        if run._non_finite():
            raise ValueError("non-finite trial energy, force or strain in GREX")
        self._gather("exchange trial")
        delta = run.bias._batch.exchange_delta(partner, original_u, float(run.E[0, 0]))
        if not np.isfinite(delta):
            raise ValueError("non-finite GREX energy difference")
        rng = np.random.default_rng([run.config.seed, step])
        take = bool(np.log(rng.random()) < -delta / float(state.kt()[0]))
        self._agree("exchange decision", (step, take))
        self.decisions.append((step, delta, take))
        if take:
            state.p.copy_(trial[1])
        else:
            state.q.copy_(original[0])
            run._evaluate(True)
        # GREX temporarily installed foreign coordinates in PLUMED. Restore
        # the selected geometry for both the next kick and the single PRINT.
        run.bias.pending = None
        run._bias_eval(step, run._checkpoint_due(step))
        if run._non_finite():
            raise ValueError("invalid accepted GREX forces")
        run.heat_atom_base = run.heat_atom_base + (old_h - run._hamiltonian())

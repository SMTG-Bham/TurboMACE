"""Restart a mixed or rotationally projected ring without repeating earlier proposals."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import checkpoint
from .config import array_digest, dispersion_identity, model_identity
from .forces import bead_input_identity


class SplittingRun:
    """Save the normal coordinates and sampler state at completed steps.

    Each checkpoint commits a prefix of the per-step integrand, including
    repeats on rejection. Only new samples are written. A crash between
    flushing the samples and publishing the checkpoint can leave an extra
    tail. Readers use only the committed prefix.
    """

    def __init__(self, directory, interval, steps, skip, state, forces, modes, left, symmetry, **settings):
        # Signs and bases in degenerate mode spaces can change between
        # eigensolvers. Check the actual transform before reusing q and p.
        settings.update(left=left, model=model_identity(forces.tm), dispersion=dispersion_identity(forces.tm),
                        inputs=bead_input_identity(forces.tm, left), device=str(state.device), skin=forces.skin,
                        centroid_lists=forces.centroid_lists, beads=state.P, points=modes.points,
                        replicas=modes.replicas, mobile=symmetry.mobile, permutation=symmetry.perm,
                        rotation=symmetry.rotation, centre=symmetry.centre, basis=array_digest(modes.C.cpu().numpy()))
        root = Path(directory)
        if not (root / "driver.json").exists() and ((root / "integrand.bin").exists()
                                                   or (root / "checkpoints").exists()):
            raise ValueError(f"{root} contains data without a pimd_splitting driver record")
        root = checkpoint.driver_record(root, "pimd_splitting", settings)
        self.driver = json.loads((root / "driver.json").read_text())
        self.directory = root / "checkpoints"
        self.history = root / "integrand.bin"
        self.digest = hashlib.sha256()
        self.interval, self.steps, self.skip = interval, steps, skip
        self.state, self.forces = state, forces
        self.reference = state.q.new_empty(state.q.shape)
        self.parts = forces.n_parts
        self.path = checkpoint.latest(self.directory)
        self.start = 0
        if self.path is not None:
            meta = checkpoint.read_meta(self.path)
            if meta.get("driver") != self.driver:
                raise ValueError("checkpoint does not match this pimd_splitting run")
            self.start = meta.get("step")
            if not isinstance(self.start, int) or self.path.name != f"step{self.start:010d}":
                raise ValueError("invalid pimd_splitting checkpoint step")
            if not 0 < self.start <= steps:
                raise ValueError(f"steps must reach checkpoint step {self.start}")
        self.written = max(0, self.start - skip)

    def record_graph(self, rebuilt):
        if not rebuilt and self.parts != self.forces.n_parts:
            # A memory retry has rebuilt just the failed interval. Use one
            # reference for all intervals so the lists can be reconstructed.
            self.forces.rebuild(self.state)
            rebuilt = True
        if rebuilt:
            self.parts = self.forces.n_parts
            self.reference.copy_(self.state.q)

    def due(self, step):
        return step == self.steps or (self.interval and step % self.interval == 0)

    def restore(self, generator, trace, **templates):
        import torch

        arrays, meta = checkpoint.load(self.path)
        if (arrays.keys() != templates.keys() | {"reference", "rng", "partition"}
                or meta.get("state_digest") != array_digest(*(arrays[k] for k in sorted(arrays)))):
            raise ValueError("incomplete or damaged pimd_splitting checkpoint")
        generator.set_state(torch.from_numpy(arrays["rng"]))
        for key, target in dict(templates, reference=self.reference).items():
            if arrays[key].shape != tuple(target.shape) or arrays[key].dtype != np.float64:
                raise ValueError(f"invalid {key} in pimd_splitting checkpoint")
        self.reference.copy_(torch.from_numpy(arrays["reference"]))
        if self.written:
            prefix = trace[:self.written]
            values = np.fromfile(self.history, dtype=np.float64, count=prefix.numel())
            self.digest.update(values)
            if values.size != prefix.numel() or self.digest.hexdigest() != meta.get("history_digest"):
                raise ValueError("incomplete or damaged pimd_splitting integrand")
            prefix.copy_(torch.from_numpy(values).view_as(prefix))
        if self.start < self.steps:
            # A rejected trial can leave the neighbour lists based on a
            # different position from the last accepted one. Restore their
            # reference. The next proposal overwrites the scratch positions.
            self.state.q.copy_(self.reference)
            boundaries = arrays["partition"].tolist()
            self.forces.parts = [self.forces._part(a, b) for a, b in zip(boundaries, boundaries[1:])]
            self.forces.rebuild(self.state)
            self.parts = self.forces.n_parts
        return tuple(torch.from_numpy(arrays[k]).to(trace.device) for k in templates)

    def save(self, step, generator, trace, **tensors):
        stop = max(0, step - self.skip)
        if stop > self.written:
            rows = trace[self.written:stop].contiguous().cpu().numpy()
            offset = self.written * rows[0].nbytes
            with self.history.open("r+b" if self.history.exists() else "xb") as out:
                if out.seek(0, os.SEEK_END) < offset:
                    raise ValueError("incomplete pimd_splitting integrand")
                out.seek(offset)
                rows.tofile(out)
                out.truncate()
                out.flush()
                os.fsync(out.fileno())
            self.digest.update(rows)
            self.written = stop
        arrays = {k: v.contiguous().cpu().numpy() for k, v in tensors.items()}
        ends = [part["s"][1] for part in self.forces.parts]
        arrays.update(reference=self.reference.cpu().numpy(), rng=generator.get_state().cpu().numpy(),
                      partition=np.asarray([0, *ends], dtype=np.int64))
        meta = dict(driver=self.driver, history_digest=self.digest.hexdigest(),
                    state_digest=array_digest(*(arrays[k] for k in sorted(arrays))))
        checkpoint.save(self.directory, step, arrays, meta)

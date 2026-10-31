"""Per-rank trajectory files for the distributed driver (#39).

Every rank appends its own atoms to ``<directory>/rank<rank>.tmtraj`` (no gathering, one file per rank for the
whole run, so hundreds of ranks do not create a file per frame). A frame record is a 32-byte header (magic,
step, atom count, flags) then ids (int64), unwrapped positions (float32 or float64 by flag) and optionally
velocities (same type). A run restarted from step ``k`` first cuts each file after its last frame with
step <= ``k``, so frames written after the checkpoint by the killed job are not duplicated.

:func:`read_frames` gathers all ranks' records of each step, sorted by atom id (for systems that fit in host
memory); :func:`iter_rank_frames` reads one rank's file.
"""

from __future__ import annotations

import glob
import os

import numpy as np

__all__ = ["TrajectoryWriter", "iter_rank_frames", "read_frames"]

_MAGIC = 0x4A5254544D  # "MTTRJ"
_F64, _VEL = 1, 2


def _scan(path: str):
    """``(offset, step)`` of each complete frame of a rank file (a torn last record is ignored)."""
    out = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        off = 0
        while off + 32 <= size:
            f.seek(off)
            magic, step, n, flags = np.frombuffer(f.read(32), dtype=np.int64)
            if magic != _MAGIC:
                break
            item = 8 if flags & _F64 else 4
            length = 32 + 8 * n + 3 * item * n * (2 if flags & _VEL else 1)
            if off + length > size:
                break
            out.append((off, int(step)))
            off += length
        return out, off


def iter_rank_frames(path: str):
    """Yield ``(step, ids, positions, velocities or None)`` for each complete frame of one rank file."""
    frames, _ = _scan(path)
    with open(path, "rb") as f:
        for off, _step in frames:
            f.seek(off)
            _, step, n, flags = np.frombuffer(f.read(32), dtype=np.int64)
            dt = np.float64 if flags & _F64 else np.float32
            ids = np.frombuffer(f.read(8 * n), dtype=np.int64)
            pos = np.frombuffer(f.read(3 * n * dt().itemsize), dtype=dt).reshape(n, 3)
            vel = None
            if flags & _VEL:
                vel = np.frombuffer(f.read(3 * n * dt().itemsize), dtype=dt).reshape(n, 3)
            yield int(step), ids, pos, vel


def read_frames(directory: str):
    """Yield ``(step, positions, velocities or None)`` per step with every rank's atoms, rows ordered by id
    (ids must be ``0 .. N-1``). Reads all rank files; meant for systems that fit in host memory."""
    files = sorted(glob.glob(os.path.join(directory, "rank*.tmtraj")))
    if not files:
        raise FileNotFoundError(f"no rank*.tmtraj files in {directory}")
    its = [iter_rank_frames(p) for p in files]
    while True:
        parts = [next(it, None) for it in its]
        if all(p is None for p in parts):
            return
        if any(p is None for p in parts) or len({p[0] for p in parts}) != 1:
            raise ValueError(f"rank files in {directory} do not hold the same steps")
        ids = np.concatenate([p[1] for p in parts])
        order = np.argsort(ids, kind="stable")
        pos = np.concatenate([p[2] for p in parts])[order]
        vel = None if parts[0][3] is None else np.concatenate([p[3] for p in parts])[order]
        yield parts[0][0], pos, vel


class TrajectoryWriter:
    """Appends this rank's atoms (ids, unwrapped positions, optionally velocities) as one frame per call.

    Parameters
    ----------
    directory : str
    rank : int
    precision : ``"fp32"`` (default) or ``"fp64"``
    velocities : bool
    first_step : int
        On a restart, frames after this step are cut from an existing file before appending.
    """

    def __init__(self, directory: str, rank: int, precision: str = "fp32", velocities: bool = False,
                 first_step: int = 0):
        if precision not in ("fp32", "fp64"):
            raise ValueError("precision must be 'fp32' or 'fp64'")
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"rank{int(rank):06d}.tmtraj")
        self.f64, self.velocities = precision == "fp64", bool(velocities)
        if os.path.exists(self.path):
            frames, end = _scan(self.path)
            keep = end
            for off, step in frames:
                if step > first_step:
                    keep = off
                    break
            with open(self.path, "r+b") as f:  # also drops a torn last record
                f.truncate(keep)
        self._f = open(self.path, "ab")

    def write(self, step: int, atoms):
        import torch

        dt = torch.float64 if self.f64 else torch.float32
        cell = torch.as_tensor(atoms.grid.cell, dtype=torch.float64, device=atoms.device)
        pos = (atoms.positions + atoms.image.to(torch.float64) @ cell).to(dt)
        arrays = [atoms.ids.to(torch.int64), pos]
        if self.velocities:
            arrays.append(atoms.velocities.to(dt))
        host = [a.cpu().numpy() for a in arrays]
        flags = (_F64 if self.f64 else 0) | (_VEL if self.velocities else 0)
        self._f.write(np.array([_MAGIC, int(step), len(atoms), flags], dtype=np.int64).tobytes())
        for a in host:
            self._f.write(np.ascontiguousarray(a).tobytes())
        self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.close()

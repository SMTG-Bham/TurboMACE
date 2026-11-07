"""Counter-based Gaussian noise for path-integral runs (#58).

Every random number is a function of ``(seed, purpose, walker id, normal mode, atom of the walker, counter)``
alone, so it does not depend on how walkers and beads are packed into force calls, on the order of the walkers or
on which other walkers share the run, and the generator's state is the step counter: a checkpoint restores it
exactly. The thermostat's counter is ``2 step + half`` (the two O half-steps of a step).

A noise key is ``(walker id << 40) + (mode << 24) + atom`` (walkers below ``2^23``, beads below ``2^16``, atoms of a
walker below ``2^24``); the seed and the counter are mixed into it with a 63-bit xorshift-multiply hash and the
normals come from :func:`turbomace.domain_decomposition.system._hash_normal` on a stream of their own.
"""

from __future__ import annotations

__all__ = ["INIT_MOMENTA", "INIT_POSITIONS", "THERMOSTAT", "mode_keys", "normals"]

_MASK = 0x7FFFFFFFFFFFFFFF
_STREAM = 1 << 22  # above the streams of turbomace.md (integrators.py)
THERMOSTAT, INIT_MOMENTA, INIT_POSITIONS = 0, 1, 2

MAX_WALKER_ID = 1 << 23
MAX_BEADS = 1 << 16
MAX_ATOMS = 1 << 24


def _mix_int(x: int) -> int:
    for _ in range(2):
        x ^= x >> 29
        x = (x * 0x5851F42D4C957F2D) & _MASK
        x ^= x >> 31
    return x


def _mix(x):
    for _ in range(2):
        x = x ^ (x >> 29)
        x = (x * 0x5851F42D4C957F2D) & _MASK
        x = x ^ (x >> 31)
    return x


def mode_keys(walker_ids, local_index, P: int, device):
    """Noise keys ``[P, A]`` (int64) of every mode of every atom: ``walker_ids`` and ``local_index`` are per-atom
    int64 tensors (the atom's walker id and its index inside the walker)."""
    import torch

    k = torch.arange(P, dtype=torch.int64, device=device)[:, None]
    return (walker_ids[None, :] << 40) + (k << 24) + local_index[None, :]


def normals(keys, seed: int, purpose: int, counter: int):
    """Standard normals ``keys.shape + (3,)`` for ``keys`` at ``counter``."""
    from ..domain_decomposition.system import _hash_normal

    tag = _mix_int((_mix_int(int(seed) & _MASK) ^ (int(counter) * 0x9E3779B97F4A7C1 + 0x632BE5AB)) & _MASK)
    x = _mix(keys.reshape(-1)) ^ tag
    return _hash_normal(x, _STREAM + int(purpose)).view(*keys.shape, 3)

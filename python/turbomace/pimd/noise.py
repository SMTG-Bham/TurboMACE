"""Counter-based Gaussian noise for path-integral runs.

Every random number is a function of ``(seed, purpose, walker id, normal mode, atom of the walker, counter)``
alone, so it does not depend on how walkers and beads are packed into force calls, on the order of the walkers or
on which other walkers share the run, and the generator's state is the step counter: a checkpoint restores it
exactly. The thermostat's counter is ``2 step + half`` (the two O half-steps of a step). With joined
OBABO thermostat updates, even counters drive the combined steps, odd counters supply independent
noise for the observed intermediate momentum.

A noise key is ``(walker id << 40) + (mode << 24) + atom`` (walkers below ``2^23``, beads below ``2^16``, atoms of a
walker below ``2^24``). Keys are hashed once per run (:func:`hashed_keys`); each draw XORs in a tag mixed from the
seed and the counter and runs the counter-based generator of
:func:`turbomace.domain_decomposition.system._hash_normal` (the same xorshift-multiply rounds and Box-Muller
transform) on a stream of its own, with its six uniforms per key computed as one ``[n, 6]`` tensor so that a draw is
about twenty kernels on a GPU.
"""

from __future__ import annotations

from .._hashrng import KEY_MUL, MASK as _MASK, OFFSET, STREAM_MUL, box_muller, rounds, unit

__all__ = ["BAROSTAT", "INIT_MOMENTA", "INIT_POSITIONS", "THERMOSTAT", "counter_tag", "hashed_keys", "mode_keys",
           "normals", "normals_tagged", "seed_tag", "stage_seed"]

# Stream base of the PIMD draws. It equals the Monte-Carlo barostat's base in turbomace.md (integrators._MC_BASE),
# and the exchange streams (1 << 23) lie above it; the draws are still distinct because PIMD keys are mixed and XORed
# with a seed and counter tag before the generator. Moving it would change every PIMD draw and checkpoint replay.
_STREAM = 1 << 22
THERMOSTAT, INIT_MOMENTA, INIT_POSITIONS, BAROSTAT = 0, 1, 2, 3

MAX_WALKER_ID = 1 << 23
MAX_BEADS = 1 << 16
MAX_ATOMS = 1 << 24


def _mix_int(x: int) -> int:
    return rounds(x, 2)


def _mix(x):
    return rounds(x, 2)


def hashed_keys(keys):
    """Keys after the per-run mixing rounds; pass these to :func:`normals` with ``hashed=True``."""
    return _mix(keys.reshape(-1)).view(keys.shape)


def mode_keys(walker_ids, local_index, P: int, device):
    """Noise keys ``[P, A]`` (int64) of every mode of every atom: ``walker_ids`` and ``local_index`` are per-atom
    int64 tensors (the atom's walker id and its index inside the walker)."""
    import torch

    k = torch.arange(P, dtype=torch.int64, device=device)[:, None]
    return (walker_ids[None, :] << 40) + (k << 24) + local_index[None, :]


def _normals6(ids, stream: int):
    """Standard normals ``(len(ids), 3)``: :func:`~turbomace.domain_decomposition.system._hash_normal`'s rounds on
    all six uniforms at once."""
    import torch

    k = torch.arange(6, dtype=torch.int64, device=ids.device)
    x = ids[:, None] * KEY_MUL + ((stream * 6 + k) * STREAM_MUL + OFFSET)[None, :]
    return box_muller(unit(rounds(x), torch.float64), 3)


def seed_tag(seed: int) -> int:
    """The seed's part of every draw's tag (a host integer, fixed per run)."""
    return _mix_int(int(seed) & _MASK)


def stage_seed(seed: int, stage: int) -> int:
    """Seed of stage ``stage`` (1, 2, ...) of a multi-stage driver (:func:`~turbomace.pimd.rpmd`,
    :func:`~turbomace.pimd.rpmd_rate`) called with ``seed``; stage 0 is ``seed`` itself. The stages' seeds are
    hashed, not ``seed + stage``, so the calls with seeds ``s`` and ``s + 1`` share no stream."""
    if int(stage) == 0:
        return int(seed)
    return _mix_int((int(seed) & _MASK) ^ _mix_int((0x9E3779B97F4A7C15 * (int(stage) + 1)) & _MASK)) & _MASK


def counter_tag(seedtag: int, counter):
    """The tag of a draw from a device counter (0-d int64 tensor): the same bits as :func:`normals` computes on the
    host (int64 products wrap modulo 2^64, which leaves the low 63 bits the host keeps unchanged), so a captured
    CUDA graph can draw the noise of any step without a host value."""
    return _mix(((counter * 0x9E3779B97F4A7C1 + 0x632BE5AB) ^ seedtag) & _MASK)


def normals_tagged(hkeys, tag, purpose: int):
    """:func:`normals` of hashed keys with a tag tensor from :func:`counter_tag`."""
    return _normals6(hkeys.reshape(-1) ^ tag, _STREAM + int(purpose)).view(*hkeys.shape, 3)


def normals(keys, seed: int, purpose: int, counter: int, hashed: bool = False):
    """Standard normals ``keys.shape + (3,)`` for ``keys`` (already :func:`hashed_keys` if ``hashed``) at
    ``counter``."""
    tag = _mix_int((_mix_int(int(seed) & _MASK) ^ (int(counter) * 0x9E3779B97F4A7C1 + 0x632BE5AB)) & _MASK)
    x = (keys.reshape(-1) if hashed else _mix(keys.reshape(-1))) ^ tag
    return _normals6(x, _STREAM + int(purpose)).view(*keys.shape, 3)

"""The counter-based hash generator shared by the MD, domain-decomposed and path-integral noise.

A counter ``x`` (an int64 tensor, or a Python int for the host-side mixing) goes through xorshift-multiply rounds on
63 bits; its top 52 bits give a uniform in ``(0, 1)``, and pairs of uniforms a standard normal (Box-Muller). The
callers keep their own key and stream arithmetic, which checkpoints and restarts replay:

* :func:`turbomace.domain_decomposition.system._hash_normal` (MD with ``noise="hash"``, DD velocities and rattles),
  one column per uniform;
* :func:`turbomace.pimd.noise._normals6`, the same counters as ``_hash_normal(ids, stream, dim=3)`` computed as one
  ``[n, 6]`` tensor, and the PIMD key and tag mixing (two rounds);
* :func:`turbomace.md.exchange.hash_uniform`, one uniform per key and step.

Pinned by ``tests/test_hashrng.py``.
"""

import math

MASK = 0x7FFFFFFFFFFFFFFF  # the 63 bits a counter keeps
STEP_MUL = 1_000_003  # folds a step into a key: ``key * STEP_MUL + fold_step(step)``
KEY_MUL, STREAM_MUL, OFFSET = 0x2545F491, 0x632BE5AB, 0x9E3779B9  # counter = key * KEY_MUL + c * STREAM_MUL + OFFSET
_ROUND_MUL = 0x5851F42D4C957F2D
_BLOCK_MUL = 0x1E3779B97F4A7C15  # 2^64 / golden ratio, low 62 bits: spreads the step blocks of fold_step evenly


def rounds(x, n: int = 3):
    """``n`` xorshift-multiply rounds on 63 bits of ``x`` (an int64 tensor or a Python int; not modified)."""
    for _ in range(n):
        x = x ^ (x >> 29)
        x = (x * _ROUND_MUL) & MASK
        x = x ^ (x >> 31)
    return x


def fold_step(step):
    """The step's part of a counter ``key * STEP_MUL + fold_step(step)`` (an int, or an int64 tensor or array).

    ``step`` itself in the first ``STEP_MUL`` steps. Each later block of ``STEP_MUL`` steps is moved far away:
    unmoved, atom ``j + 1`` at step ``s`` would share its counter with atom ``j`` at step ``s + STEP_MUL``. Runs of
    ``10^9`` steps keep all counters apart up to 1.7e7 atoms per structure and 64 structures. Negative times (the
    quantum thermal bath's history) are left alone."""
    block = step // STEP_MUL * (step >= 0)
    return step + ((block * _BLOCK_MUL) & (MASK >> 1))


def unit(x, real):
    """Uniforms in ``(0, 1)`` (dtype ``real``) from mixed counters ``x``: their top 52 of 63 bits, plus one half."""
    return ((x >> 11).to(real) + 0.5) / float(1 << 52)


def box_muller(u, dim: int):
    """Standard normals ``(n, dim)`` from uniforms ``u`` ``(n, 2 dim)``: radii from the first ``dim`` columns,
    angles from the last ``dim``."""
    return (-2.0 * u[:, :dim].log()).sqrt() * ((2.0 * math.pi) * u[:, dim:]).cos()

"""The counter-based hash generator shared by the MD, domain-decomposed and path-integral noise.

A counter ``x`` (an int64 tensor, or a Python int for the host-side mixing) goes through xorshift-multiply rounds on
63 bits; its top 52 bits give a uniform in ``(0, 1)``, and pairs of uniforms a standard normal (Box-Muller). The
callers keep their own key and stream arithmetic, which checkpoints and restarts replay:

* :func:`normals`: MD with ``noise="hash"`` (:func:`turbomace.md.integrators.hashed_normals`), DD velocities and
  rattles (:func:`turbomace.domain_decomposition.system._hash_normal`) and PIMD (:mod:`turbomace.pimd.noise`, which
  mixes its keys and tags with two rounds first). One kernel on CUDA and one loop on the CPU
  (``cpp/include/turbomace/hash_noise.hpp``);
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


def _cuda_normals(keys, step, offset, out):
    """:func:`normals` with ``dim=3`` from one kernel, or ``None`` where it does not apply."""
    import torch

    from . import _core

    device_step = isinstance(step, torch.Tensor)
    if (torch.version.hip is not None or not hasattr(_core, "_cuda_hash_normals")
            or (device_step and (step.dim() or step.dtype != torch.int64 or step.device != keys.device
                                 or step.is_neg()))):
        return None
    if out is not None and (out.dtype != torch.float64 or not out.is_contiguous() or out.requires_grad or out.is_neg()):
        # The kernel writes three adjacent doubles per key. Let copy_ handle conversions and views.
        return None
    keys = keys.contiguous()
    key_ptr = keys.data_ptr()
    step_ptr = step.data_ptr() if device_step else 0
    if out is None:
        out = torch.empty((len(keys), 3), dtype=torch.float64, device=keys.device)
    else:
        # A reinterpreted workspace can hold keys or the clock inside the destination. A thread might
        # overwrite another thread's input. The tensor path finishes the draw before copying it out.
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        if (key_ptr < end and start < key_ptr + keys.numel() * keys.element_size()) or start <= step_ptr < end:
            return None
    with torch.cuda.device(keys.device):
        _core._cuda_hash_normals(len(keys), key_ptr, step is not None,
                                 0 if device_step or step is None else fold_step(step),
                                 step_ptr, offset, out.data_ptr(),
                                 torch.cuda.current_stream().cuda_stream)
    return out


def _native(keys, stream, dim, step, out):
    """:func:`normals` with the engine module: one kernel on CUDA, a loop for the uniforms on the CPU. ``None`` where
    it does not apply."""
    import torch

    from . import _core

    offset = stream * 2 * dim * STREAM_MUL + OFFSET
    if keys.dtype != torch.int64 or keys.is_neg() or abs(offset) > MASK // 2:
        return None
    if keys.is_cuda and dim == 3:
        return _cuda_normals(keys, step, offset, out)
    if keys.device.type != "cpu" or isinstance(step, torch.Tensor):  # (a captured step counts on the device)
        return None
    u = torch.empty((len(keys), 2 * dim), dtype=torch.float64, device=keys.device)
    _core._hash_uniforms(keys.numpy(), step is not None, 0 if step is None else int(fold_step(step)), offset, u.numpy())
    return box_muller(u, dim) if out is None else out.copy_(box_muller(u, dim))


def normals(keys, stream: int, dim: int = 3, step=None, out=None):
    """Standard normals ``(len(keys), dim)`` for the int64 ``keys`` in ``stream``, or with ``step`` the keys' numbers at
    that step: an int, a scalar integer tensor (the captured step graphs count on the device) or one step per key.
    ``out``: a tensor of this shape on the same device. CUDA writes directly to contiguous float64 buffers."""
    import torch

    if keys.ndim != 1:
        raise ValueError("noise keys must be one-dimensional")
    if isinstance(step, torch.Tensor):
        if step.ndim > 1 or (step.ndim == 1 and len(step) not in (1, len(keys))):
            raise ValueError("noise step must be a scalar or a vector with one step per key")
        if step.dtype != torch.int64:
            if step.dtype not in (torch.int32, torch.int16, torch.int8, torch.uint8):
                raise TypeError("noise step must be an integer tensor")
            step = step.to(torch.int64)  # fold_step's offset needs 62 bits even for the second block
    if out is not None and (out.shape != (len(keys), dim) or out.device != keys.device):
        raise ValueError(f"noise out must have shape ({len(keys)}, {dim}) on {keys.device}")
    z = _native(keys, stream, dim, step, out)
    if z is not None:
        return z
    x = keys.to(torch.int64)
    if step is not None:
        x = x * STEP_MUL + fold_step(step)
    k = torch.arange(2 * dim, dtype=torch.int64, device=keys.device)
    x = rounds(x[:, None] * KEY_MUL + (k * STREAM_MUL + (stream * 2 * dim * STREAM_MUL + OFFSET)))
    z = box_muller(unit(x, torch.float32 if keys.device.type == "mps" else torch.float64), dim)  # (MPS has no float64)
    return z if out is None else out.copy_(z)

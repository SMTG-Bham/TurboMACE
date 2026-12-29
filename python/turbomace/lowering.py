"""Lowering of a :class:`~turbomace.program.Program` into a C++ engine, and the ``nl_gate`` fusion pass.

Both passes run in the canonical native lowerer of ``tmace_reader.cpp``, which the ``.tmace`` file reader
and the LAMMPS library share; this module keeps Python's argument conventions and error types at that
boundary. :class:`~turbomace.model.TurboMACE` calls :func:`lower` when a model is loaded.

Attributes
----------
RESERVED : dict of str to int
    Value ids reserved by the engine for the spherical harmonics (``"Y"``), the edge lengths
    (``"r"``) and the radial basis (``"E"``).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from . import _core
from . import _isa
from .program import Program

__all__ = ["RESERVED", "lower", "fuse_nl_gate"]

RESERVED = {"Y": 0, "r": 1, "E": 2}


def _i64(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.int64))


def _f64(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def lower(program: Program, engine_cls=None, spline: bool = True, spline_tol: float = 1e-7,
          spline_mem_budget: Optional[int] = 512 << 20, fuse: Optional[bool] = None, fold: bool = False):
    """Build a C++ engine from a program.

    Parameters
    ----------
    program : Program
        Model program. ``program.meta`` must provide ``atomic_numbers``, ``sh_lmax`` and
        ``r_max``.
    engine_cls : callable, optional
        Constructor of the engine, called as ``engine_cls(n_values, n_elements, sh_lmax, r_max)``.
        The default is the double-precision CPU ``Engine`` of the selected instruction set.
    spline : bool, optional
        Evaluate the radial functions from splines (default) instead of the exact MLP.
    spline_tol : float, optional
        Target accuracy of the splines relative to the column maximum (default ``1e-7``);
        must be finite and positive.
    spline_mem_budget : int, optional
        Maximum size in bytes of the spline tables (default 512 MiB here; :class:`~turbomace.model.TurboMACE`
        passes the per-device limit, or ``None`` for automatic Metal cubic and quintic limits).
        If the tables would be larger the engines fall back to the exact MLP with a warning.
    fuse : bool, optional
        Fuse the ``node_div -> add -> gate`` chain of the NonLinear interaction block into one
        ``nl_gate`` op (:func:`fuse_nl_gate`). The default fuses unless ``TM_NL_FUSE=0``.
    fold : bool, optional
        Compose chains of linear maps before building the engine (#771): the species embedding's linear into
        the table, a linear through a following ``node_div`` into the next linear, a plain linear into the
        linears that read it, and a narrowing linear through a residual ``add`` into both arms. Results change
        at rounding level. :class:`~turbomace.model.TurboMACE` sets it for CPU engines unless
        ``TM_LIN_FOLD=0``; the CUDA engine composes the same maps itself. Default ``False``.

    Returns
    -------
    engine : object
        The engine with all ops added.
    ids : dict of str to int
        Maps value names (including the reserved ``Y``, ``r`` and ``E``) to engine value ids.

    Raises
    ------
    ValueError
        If the program contains an op kind that cannot be lowered.
    """
    if fuse is None:
        fuse = _nl_fuse_enabled()
    # Metadata and fusion share the native file reader's builder. Weight arrays retain the original
    # add_op protocol: normalize once, then let each engine binding copy only that op's parameters.
    description = json.dumps({"meta": program.meta, "ops": [op.to_json() for op in program.ops]})
    lowered, head, ids = _native_lowering(_core._lower_program, description, program.tensors, bool(fuse),
                                          bool(fold))
    calls = _core._lowered_calls(lowered)
    eng = (engine_cls or _isa.cpu.Engine)(*head)
    eng.set_options(spline, spline_tol, spline_mem_budget)
    frame = program.meta.get("sh_frame", "xyz")
    if frame != "xyz":
        if frame != "yzx" or not hasattr(eng, "set_sh_frame"):
            # An engine that also rejects one of the ops (HIP and the polar ops of PolarMACE) names
            # that op, which says more than the frame: let it see them before reporting the frame.
            for kind, inputs, output, ints, reals in calls:
                eng.add_op(kind, inputs, output, ints, reals)
            raise ValueError(f"edge harmonics frame {frame!r} is not supported by this engine")
        eng.set_sh_frame(True)
    for kind, inputs, output, ints, reals in calls:
        eng.add_op(kind, inputs, output, ints, reals)
    return eng, ids


def _native_lowering(call, *args):
    """Keep Python's public argument errors at the native lowering boundary."""
    try:
        return call(*args)
    except RuntimeError as exc:
        message = str(exc)
        if not message.startswith("tmace:"):
            raise
        if message.startswith("tmace: missing key '") and message.endswith("'"):
            raise KeyError(message[len("tmace: missing key '"):-1]) from None
        for prefix in ("tmace: missing tensor ", "tmace: unknown activation ",
                       "tmace: unknown radial basis ", "tmace: unknown radial transform "):
            if message.startswith(prefix):
                raise KeyError(message[len(prefix):]) from None
        raise ValueError(message.removeprefix("tmace: ")) from None


def _nl_fuse_enabled() -> bool:
    return os.environ.get("TM_NL_FUSE", "1").strip() != "0"


def _lin_fold_enabled() -> bool:
    return os.environ.get("TM_LIN_FOLD", "1").strip() != "0"


def fuse_nl_gate(calls, ids):
    """Fuse the NonLinear interaction block's ``node_div -> add -> gate`` chain into one op.

    ``gate(node_div(m1, rho) + res)`` becomes ``nl_gate(m1, rho, res)``: the engines form
    ``x = m1 / (a rho + b) + res`` per node inside the gate kernel, so the two intermediate node values
    (as wide as the gate input) are neither written nor read, in the forward or the backward pass. When
    ``res`` comes from a linear that is its only consumer and leaves some output blocks without a path
    (the block's ``linear_res`` maps the hidden features to the gate's wider irreps: layer 0 reaches only
    the scalars), that linear is narrowed to the blocks it writes and ``res_blocks`` maps each of its
    blocks to the gate input block it adds to. The native reader and Python both use
    the canonical rewrite in ``tmace_reader.cpp``.

    Parameters
    ----------
    calls : list of tuple
        ``(kind, inputs, output, ints, reals)`` per op, as passed to ``add_op``.
    ids : dict of str to int
        Value name to id.

    Returns
    -------
    calls : list of tuple
        Rewritten operations with the fused gates.
    ids : dict of str to int
        Value IDs renumbered after removing intermediates. Reserved IDs stay unchanged.
    """
    packed = [(kind, list(inputs), output, {name: _i64(value) for name, value in ints.items()},
               {name: _f64(value) for name, value in reals.items()})
              for kind, inputs, output, ints, reals in calls]
    return _native_lowering(_core._fuse_nl_gate, packed, ids)

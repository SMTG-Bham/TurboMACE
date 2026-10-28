"""Select the CPU engine module built for the best instruction set this CPU supports.

The wheel contains the same CPU engine compiled three times: ``_core`` (baseline x86-64),
``_core_v3`` (x86-64-v3: AVX2, FMA, BMI) and ``_core_v4`` (x86-64-v4: AVX-512). The newest one
the CPU can run is imported. ``TM_ISA=base|v3|v4`` forces a choice (an unavailable or
unsupported choice falls back to ``base``). Only the CPU engine classes come from the selected
module; CUDA and the neighbour list always use ``_core``.
"""

from __future__ import annotations

import importlib
import os
from typing import Optional

_V3 = {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}
_V4 = _V3 | {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}


def _cpu_flags() -> set:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def _supported(name: str, flags: set) -> bool:
    return name == "base" or (name == "v3" and _V3 <= flags) or (name == "v4" and _V4 <= flags)


def select(choice: Optional[str] = None):
    """Return ``(name, module)`` of the engine module to use."""
    choice = (choice or os.environ.get("TM_ISA", "auto")).lower()
    if choice not in ("auto", "base", "v3", "v4"):
        raise ValueError("TM_ISA must be one of auto, base, v3, v4")
    flags = _cpu_flags()
    order = ["v4", "v3", "base"] if choice == "auto" else [choice, "base"]
    for name in order:
        if not _supported(name, flags):
            continue
        try:
            mod = importlib.import_module("turbomace._core" + ("" if name == "base" else "_" + name))
        except ImportError:
            continue
        return name, mod
    from . import _core

    return "base", _core


name, cpu = select()

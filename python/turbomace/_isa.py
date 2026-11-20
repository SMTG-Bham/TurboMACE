"""Select the CPU engine module built for the best instruction set this CPU supports.

The wheel contains the same CPU engine compiled three times: ``_core`` (baseline x86-64),
``_core_v3`` (x86-64-v3: AVX2, FMA, BMI) and ``_core_v4`` (x86-64-v4: AVX-512). The newest one
the CPU can run is imported. ``TM_ISA=base|v3|v4`` forces a choice (an unavailable or
unsupported choice falls back to ``base``). Only the CPU engine classes come from the selected
module; CUDA and the neighbour list always use ``_core``.

Attributes
----------
name : str
    Name of the selected module (``"base"``, ``"v3"`` or ``"v4"``), chosen at import time.
cpu : module
    The selected engine module; its ``Engine`` and ``EngineF32`` classes are the CPU engines.
"""

from __future__ import annotations

import importlib
import os
import warnings
from typing import Optional

from ._warn import TurboMACEWarning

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
    """Return the name and module of the CPU engine to use.

    The candidates are tried from the newest instruction set to ``base`` and the first one that
    the CPU supports (according to the flags in ``/proc/cpuinfo``) and that imports is returned.
    A forced choice that is unsupported, not built or fails to import falls back to the next best module with a :class:`~turbomace.TurboMACEWarning`; an automatic choice warns only if a module exists but fails to import.

    Parameters
    ----------
    choice : str, optional
        One of ``"auto"``, ``"base"``, ``"v3"`` or ``"v4"`` (case-insensitive). If omitted, the
        ``TM_ISA`` environment variable is used, and ``"auto"`` if that is unset.

    Returns
    -------
    tuple of (str, module)
        Name of the selected instruction set (``"base"``, ``"v3"`` or ``"v4"``) and the imported
        ``turbomace._core`` module built for it.

    Raises
    ------
    ValueError
        If the choice is not one of ``auto``, ``base``, ``v3`` or ``v4``.
    """
    choice = (choice or os.environ.get("TM_ISA", "auto")).lower()
    if choice not in ("auto", "base", "v3", "v4"):
        raise ValueError("TM_ISA must be one of auto, base, v3, v4")
    flags = _cpu_flags()
    forced = choice != "auto"
    order = ["v4", "v3", "base"] if not forced else [choice, "base"]
    for name in order:
        modname = "turbomace._core" + ("" if name == "base" else "_" + name)
        if not _supported(name, flags):
            if forced and name == choice:
                warnings.warn(
                    f"TM_ISA={choice} was requested but this CPU does not support it; using the "
                    "next best module (the baseline one took 1.6-2.2x as long as v4 on an Ice Lake Xeon)",
                    TurboMACEWarning,
                    stacklevel=2)
            continue
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError as e:
            if e.name != modname:  # the module exists but one of its dependencies does not
                warnings.warn(f"{modname} could not be imported ({e}); using the next best CPU "
                              "module, which may be slower", TurboMACEWarning, stacklevel=2)
            elif forced and name == choice:
                warnings.warn(f"TM_ISA={choice} was requested but {modname} was not built in this "
                              "installation; using the next best module", TurboMACEWarning,
                              stacklevel=2)
            continue
        except ImportError as e:
            warnings.warn(f"{modname} failed to import ({e}); using the next best CPU module, "
                          "which may be slower", TurboMACEWarning, stacklevel=2)
            continue
        return name, mod
    from . import _core

    return "base", _core


name, cpu = select()

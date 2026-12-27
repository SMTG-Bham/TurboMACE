"""The CPU engine modules (``TM_ISA``) that this machine loads, for tests that compare them or compile for them.

Every decision uses ``turbomace._isa``'s own CPU flag sets and support test, so a case runs exactly when the loader
would load that module, and is skipped otherwise. ``auto`` is never a case of its own: it loads the newest module
listed here (:func:`default_module`), so an ``auto`` case would repeat that module's case, or test it under another
name. Parametrise with :func:`isa_params`: the skip is decided at collection, before any child process starts.
"""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

NAMES = ("base", "v3", "v4")

# The compiler flags of each ISA build, for tests that compile a native kernel themselves.
COMPILE_FLAGS = {"base": [], "v3": ["-march=x86-64-v3", "-mprefer-vector-width=256"],
                 "v4": ["-march=x86-64-v4", "-mprefer-vector-width=256"]}


def cpu_runs(name):
    """Whether this CPU runs ``name``'s code (x86-64-v3 or v4), by ``turbomace._isa``'s flag sets."""
    from turbomace import _isa

    return _isa._supported(name, _isa._cpu_flags())


def built(name):
    """Whether this installation has the engine module of ``name``."""
    return importlib.util.find_spec("turbomace._core" + ("" if name == "base" else "_" + name)) is not None


def skip_reason(name, compiled=False):
    """Why ``TM_ISA=name`` does not load the ``name`` module here, or ``None`` when it does. ``compiled``: the test
    compiles its own code with :data:`COMPILE_FLAGS`, so only the CPU has to run it."""
    if not cpu_runs(name):
        return f"this CPU does not run x86-64-{name} code"
    if not compiled and not built(name):
        return f"the {name} module was not built"
    return None


def compiled_features(name=None):
    """Vector features of the actual CPU module, including single-module native builds."""
    from turbomace import _isa

    selected, module = _isa.select(name)
    if name is not None:
        assert selected == name
    return set(module.cpu_compile_features)


def x86_packed_default(name):
    """Whether the x86 packed linear and attention kernels are the defaults."""
    features = compiled_features(name)
    return "fma" in features and bool(features & {"avx2", "avx512f"})


def modules():
    """The distinct modules ``TM_ISA`` loads on this machine, from base up."""
    return [name for name in NAMES if skip_reason(name) is None]


def default_module():
    """The module the default (``TM_ISA`` unset or ``auto``) loads: the newest of :func:`modules`."""
    return modules()[-1]


def isa_params(which=NAMES, compiled=False):
    """``pytest.param`` values for ``@pytest.mark.parametrize("isa", ...)``: one per module in ``which``, each skipped
    unless this machine loads it (``compiled``: unless this CPU runs its code). ``"default"`` in ``which`` stands for
    :func:`default_module` (a duplicate of another entry is dropped), e.g. ``isa_params(("base", "default"))`` for the
    portable and the default module."""
    names = []
    for name in which:
        name = default_module() if name == "default" else name
        if name not in names:
            names.append(name)
    out = []
    for name in names:
        reason = skip_reason(name, compiled)
        out.append(pytest.param(name, id=name, marks=pytest.mark.skip(reason=reason)) if reason else name)
    return out


def build_native(tmp_path, source, isa, args=(), std="c++20"):
    """Compile ``tests/native/<source>`` with ``-O3`` and the flags of the ``isa`` build, with ``cpp/include`` on the
    include path and any further ``args`` (defines, include directories); return the executable. Skips when there is
    no C++ compiler (``CXX``, else ``c++``) or it does not know the ``-march`` of ``isa``."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    exe = tmp_path / Path(source).stem
    command = [compiler, f"-std={std}", "-O3", "-Wall", *COMPILE_FLAGS[isa], f"-I{ROOT / 'cpp/include'}", *args,
               str(ROOT / "tests/native" / source), "-o", str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if build.returncode != 0 and isa != "base" and "-march" in build.stderr:
        pytest.skip(f"the compiler does not know -march=x86-64-{isa}")
    assert build.returncode == 0, build.stdout + build.stderr
    return exe

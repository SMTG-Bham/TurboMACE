"""Fresh-process checks for cached native options and standalone C++ invariants."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"


def python_env(overrides=None, *, remove=()):
    """Inherit the environment, remove cached switches, then apply explicit overrides."""
    env = os.environ.copy()
    for name in remove:
        env.pop(name, None)
    env.update(overrides or {})
    env["PYTHONPATH"] = str(TESTS) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_python(source, *args, env=None, timeout=600, cwd=None, options=()):
    """Run a fresh interpreter; retain both output streams for failure diagnostics."""
    result = subprocess.run([sys.executable, *options, "-c", source, *map(str, args)],
                            env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


_OPENMP_PROBE = "#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n"


def _openmp_candidates():
    """Flag sets to try, in order. Apple clang rejects a bare -fopenmp: it needs -Xclang -fopenmp plus libomp's
    header and library (conda env, OpenMP_ROOT, Homebrew), the way CMake's FindOpenMP finds them for the build."""
    if sys.platform != "darwin":
        return [["-fopenmp"]]
    roots = [os.environ.get(v) for v in ("OpenMP_ROOT", "CONDA_PREFIX")] + [
        sys.prefix, "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"]
    out = [["-Xclang", "-fopenmp", f"-I{r}/include", f"-L{r}/lib", f"-Wl,-rpath,{r}/lib", "-lomp"]
           for r in dict.fromkeys(filter(None, roots)) if (Path(r) / "include/omp.h").is_file()]
    return out + [["-fopenmp"]]  # a non-Apple c++ (Homebrew gcc) first on PATH


def openmp_flags(compiler, tmp_path):
    """Compiler and link flags that make ``compiler`` build and run an OpenMP program, or None."""
    probe = tmp_path / "omp_probe.cpp"
    probe.write_text(_OPENMP_PROBE)
    for flags in _openmp_candidates():
        exe = tmp_path / "omp_probe"
        try:
            ok = subprocess.run([compiler, *flags, str(probe), "-o", str(exe)], capture_output=True,
                                timeout=60).returncode == 0 and subprocess.run([str(exe)], timeout=30).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            return flags
    return None


# libraries a native test of code that calls dlopen links (cuda_nvrtc.hpp; glibc before 2.34 keeps dlopen in libdl)
DL_LIBS = ("-ldl",) if sys.platform.startswith("linux") else ()


def run_native_test(tmp_path, source, *, flags=(), includes=(), sources=(), timeout=60, openmp=False, libs=(),
                    args=()):
    """Compile and run one standalone native test without requiring a CUDA toolkit. ``openmp=True`` adds the
    platform's OpenMP flags and skips (never silently passes) when the compiler has none. ``args``: the test's
    command-line arguments. ``timeout``: seconds it may run. A busy CI machine can slow threads that wait for each
    other a few hundred times, so stay far above the usual time."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required for the native test")
    if openmp:
        omp = openmp_flags(compiler, tmp_path)
        if omp is None:
            pytest.skip(f"{compiler} cannot build an OpenMP program here (on macOS: install libomp, e.g. "
                        "`conda install llvm-openmp` or `brew install libomp`); the parallel part is not checked")
        flags = (*flags, *omp)
    source = TESTS / "native" / source
    executable = tmp_path / source.stem
    command = [compiler, "-std=c++20", *flags, *(f"-I{ROOT / path}" for path in includes),
               str(source), *(str(ROOT / path) for path in sources), "-o", str(executable), *libs]
    for command, limit in ((command, 60), ([str(executable), *map(str, args)], timeout)):
        result = subprocess.run(command, capture_output=True, text=True, timeout=limit)
        assert result.returncode == 0, result.stdout + result.stderr

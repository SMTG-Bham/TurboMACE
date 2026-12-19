import os
import sys

import pytest

# Tiny test systems are faster without thread-pool startup/oversubscription.
# Honour explicit settings for dedicated threaded validation runs.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# CUDA adds the layer-2 backward's dE/dH by atomics by default, so its last bits vary between runs (fp32 #757, fp64
# #746). Many tests compare repeats, graph replays or separate processes bit for bit: they run with identical-run
# mode, here and in the processes they start. TM_DETERMINISTIC=0 runs the suite on the default path (those
# comparisons then fail); tests/backends/cuda/test_cuda_deterministic.py checks the default against it.
os.environ.setdefault("TM_DETERMINISTIC", "1")
sys.path.insert(0, os.path.dirname(__file__))


def pytest_sessionstart(session):
    """Stop at once when a CUDA build runs where there is no NVIDIA driver.

    A CUDA build of `_core` links `libcuda.so.1`, which a CPU-only node does not have, so `turbomace` cannot be
    imported there at all: every test file that imports it fails to collect and
    the tests that import it inside the test fail (in `tests/bench`). One clear line is more useful than
    that. Other import errors (no build, a broken CPU build) are left to the tests, which report them.
    """
    try:
        import turbomace._core  # noqa: F401
    except ImportError as exc:
        if "libcuda" in str(exc):
            pytest.exit(f"this turbomace build needs the NVIDIA driver ({exc}); on a CPU node put the toolkit's stub "
                        "on the library path (append $EBROOTCUDA/lib64/stubs to LD_LIBRARY_PATH; CUDA_STUB_DIR in "
                        "scripts/cluster/relax_cpu.slurm), use a CPU build "
                        "(TURBOMACE_CUDA=OFF) or run on a GPU node", returncode=pytest.ExitCode.USAGE_ERROR)


@pytest.fixture(scope="session")
def variant_cases():
    """Reuse expensive exports/oracles, returning isolated inputs to every caller.

    Native engines remain local to each test so graph caches, spline options and
    backend state cannot leak between tests. The raw MACE oracle is kept separate
    from the reference derivatives used for Chebyshev engine comparisons.
    """
    from copy import deepcopy
    from functools import cache

    from support.model_cases import ENERGY_ONLY, make_variant_cases, reference_force_cases

    @cache
    def raw(name):
        return make_variant_cases(name)

    @cache
    def corrected(name):
        return reference_force_cases(raw(name))

    def get(name="residual", *, reference_forces=False):
        cases = corrected(name) if reference_forces and name in ENERGY_ONLY else raw(name)
        return deepcopy(cases)

    return get


@pytest.fixture(scope="module")
def cuda_device():
    from support.devices import skip_unless_cuda  # imports turbomace._core: not at the top (pytest_sessionstart)

    skip_unless_cuda()

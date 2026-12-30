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


def pytest_addoption(parser):
    parser.addoption("--shard", metavar="K/N", help="run only the K-th of N parts of the suite, split by test file")
    parser.addoption("--file-seconds", metavar="PATH",
                     help="write each test file's summed test time as JSON (the source of tests/data/shard_seconds.json)")


def pytest_configure(config):
    from support import sharding

    if config.getoption("--shard"):
        try:
            sharding.parse(config.getoption("--shard"))
        except ValueError as exc:
            raise pytest.UsageError(str(exc)) from None
    if config.getoption("--file-seconds") and not hasattr(config, "workerinput"):  # not in the xdist workers
        config.pluginmanager.register(_FileSeconds(config.getoption("--file-seconds")))


@pytest.hookimpl(trylast=True)  # after -m and -k
def pytest_collection_modifyitems(config, items):
    if not config.getoption("--shard"):
        return
    from support import sharding

    mine = sharding.select([item.nodeid.partition("::")[0] for item in items],
                           sharding.parse(config.getoption("--shard")))
    config.hook.pytest_deselected(items=[item for item, keep in zip(items, mine) if not keep])
    items[:] = [item for item, keep in zip(items, mine) if keep]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    """The CPU engines in CUDA and HIP tests read cubic radial tables (TM_BSPLINE=0), as those backends do. The errors
    of the two kinds of table differ by up to 5e-8 in the forces of the synthetic models, more than these tests allow
    between a CPU and a GPU. Around the whole test, for the references that module fixtures compute. Tests of B-spline
    tables set the switch themselves."""
    with pytest.MonkeyPatch.context() as patch:
        if "TM_BSPLINE" not in os.environ and any(item.get_closest_marker(m) for m in ("cuda", "hip")):
            patch.setenv("TM_BSPLINE", "0")
        return (yield)


class _FileSeconds:
    def __init__(self, path):
        self.path, self.seconds = path, {}

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.partition("::")[0]
        self.seconds[name] = self.seconds.get(name, 0.0) + report.duration

    def pytest_sessionfinish(self):
        import json

        with open(self.path, "w") as f:
            json.dump({k: round(v, 1) for k, v in sorted(self.seconds.items())}, f, indent=0)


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

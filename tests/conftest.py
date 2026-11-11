import os
import sys

import pytest

# Tiny test systems are faster without thread-pool startup/oversubscription.
# Honour explicit settings for dedicated threaded validation runs.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
sys.path.insert(0, os.path.dirname(__file__))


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
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")

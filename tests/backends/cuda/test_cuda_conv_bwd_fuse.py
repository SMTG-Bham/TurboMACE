"""Fused conv backward (#746, TM_CONV_BWD_FUSE): the basis path's k_basis_bwd (1), and the K-form receiver kernels too
(2), turn each edge's dE/dY and dE/dr into dE/dvec themselves (sph_dvec_g) instead of writing the rows that k_dvec
reads back.

Forces, virial and energy must agree with the rows (TM_CONV_BWD_FUSE=0) to rounding: fp64 and fp32, the receiver
and basis paths, atomic, fixed-point (TM_DETERMINISTIC=1) and per-edge-row dE/dH, spline and materialised weights
(attention block, exact radial MLP), skin slots past the cutoff, and a batch of two systems. TM_DETERMINISTIC=1 must
stay bitwise reproducible. Switches are read once per process, so each configuration runs in a fresh subprocess, with
both precisions and every model in it; tests that ask for the same configuration share it
(``support/cuda_conv_child.py``, #745)."""

import numpy as np
import pytest

from support import cuda_conv_child
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

VARIANTS = (("residual", ""), ("corr4", ""), ("att", ""), ("hidden_l2", ""), ("residual", "exact"))
CASES = ((0.0, 1), (0.8, 1), (0.0, 2))  # 0.8: dead slots past the cutoff; 2: a batch of two systems
_STRIP = ("TM_PROFILE", "TM_CONV_BWD_FUSE", "TM_DETERMINISTIC", "TM_CONV_ATOMIC", "TM_CONV_FIXED", "TM_CONV_GHBUF",
          "TM_CONV_BASIS", "TM_CONV_BASIS_MIN", "TM_RECV_K", "TM_RECV_STAGE", "TM_DEBUG", "TM_CONV_SPLIT",
          "TM_RECV_WARP_ATOMIC")


def _run(precision, env_overrides, again=False):
    return cuda_conv_child.run(tuple(sorted(env_overrides.items())), VARIANTS, CASES, _STRIP, again)[precision]


def _close(new, old, tol):
    rel = np.abs(new - old) / np.maximum(1.0, np.abs(old))
    assert rel.max() <= tol, (rel.max(), np.abs(old).max())


@pytest.mark.parametrize("fuse", ["1", "2"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("extra", [{}, {"TM_CONV_BASIS": "0"}, {"TM_CONV_BASIS": "1", "TM_CONV_BASIS_MIN": "0"}],
                         ids=["default", "receivers", "basis"])
def test_bwd_fuse_matches_rows(precision, extra, fuse):
    old, _ = _run(precision, {"TM_CONV_BWD_FUSE": "0", **extra})
    new, err = _run(precision, {"TM_CONV_BWD_FUSE": fuse, **extra})
    # =1 fuses only where the first layer takes the basis path (fp64: any size; fp32: from 200 atoms, not these)
    want = fuse == "2" or extra.get("TM_CONV_BASIS") == "1" or (not extra and precision == "fp64")
    assert ("conv bwd fuse: dE/dvec from the convs' kernels" in err) == want, err[-4000:]
    _close(new, old, 1e-12 if precision == "fp64" else 1e-4)


@pytest.mark.parametrize("fuse", ["1", "2"])
@pytest.mark.parametrize("dedh", [{}, {"TM_CONV_FIXED": "0"}], ids=["fixed_point", "rows"])
def test_bwd_fuse_deterministic(dedh, fuse):
    env = {"TM_DETERMINISTIC": "1", **dedh}
    old, _ = _run("fp64", {"TM_CONV_BWD_FUSE": "0", **env})
    a, _ = _run("fp64", {"TM_CONV_BWD_FUSE": fuse, **env})
    b, _ = _run("fp64", {"TM_CONV_BWD_FUSE": fuse, **env}, again=True)
    assert a.tobytes() == b.tobytes()  # identical runs
    _close(a, old, 1e-12)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_recv_warp_atomics_match_ring(precision):
    """The receivers' per-warp dE/dY atomics (TM_RECV_WARP_ATOMIC, default) agree with the partial-sum ring."""
    old, _ = _run(precision, {"TM_RECV_WARP_ATOMIC": "0"})
    new, _ = _run(precision, {})
    _close(new, old, 1e-12 if precision == "fp64" else 1e-4)

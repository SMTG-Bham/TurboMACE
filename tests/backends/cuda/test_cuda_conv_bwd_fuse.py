"""Fused conv backward (#746, TM_CONV_BWD_FUSE): the basis path's k_basis_bwd (1), and the K-form receiver kernels too
(2), turn each edge's dE/dY and dE/dr into dE/dvec themselves (sph_dvec_g) instead of writing the rows that k_dvec
reads back.

Forces, virial and energy must agree with the rows (TM_CONV_BWD_FUSE=0) to rounding: fp64 and fp32, the receiver
and basis paths, atomic, fixed-point (TM_DETERMINISTIC=1) and per-edge-row dE/dH, spline and materialised weights
(attention block, exact radial MLP), skin slots past the cutoff, and a batch of two systems. TM_DETERMINISTIC=1 must
stay bitwise reproducible. Switches are read once per process, so each configuration runs in a fresh subprocess."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

_CHILD = """
import sys, dataclasses, numpy as np
sys.path.insert(0, {tests!r})
from ase.build import bulk
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
out = []
rng = np.random.default_rng(0)
base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
base.rattle(0.15, seed=1)
other = base.copy()
other.rattle(0.1, seed=2)
for name, radial in {variants!r}:
    kw = dict(radial="exact") if radial else {{}}
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r}, **kw)
    for skin, systems in ((0.0, [base]), (0.8, [base]), (0.0, [base, other])):  # 0.8: dead slots past the cutoff
        g, cells, pbcs = build_graph(systems, tm.r_max + skin, tm.species_of)
        g = dataclasses.replace(g, version=next_graph_version())
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
np.save({out!r}, np.concatenate(out))
"""

VARIANTS = [("residual", ""), ("corr4", ""), ("att", ""), ("hidden_l2", ""), ("residual", "exact")]
_STRIP = ("TM_PROFILE", "TM_CONV_BWD_FUSE", "TM_DETERMINISTIC", "TM_CONV_ATOMIC", "TM_CONV_FIXED", "TM_CONV_GHBUF",
          "TM_CONV_BASIS", "TM_CONV_BASIS_MIN", "TM_RECV_K", "TM_RECV_STAGE", "TM_DEBUG", "TM_CONV_SPLIT",
          "TM_RECV_WARP_ATOMIC")


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(env_overrides, remove=_STRIP)
        src = _CHILD.format(tests=tests, precision=precision, variants=VARIANTS, out=out)
        result = run_python(src, env=env, options=("-W", "ignore"))
        return np.load(out), result.stderr


def _close(new, old, tol):
    rel = np.abs(new - old) / np.maximum(1.0, np.abs(old))
    assert rel.max() <= tol, (rel.max(), np.abs(old).max())


@pytest.mark.parametrize("fuse", ["1", "2"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("extra", [{}, {"TM_CONV_BASIS": "0"}, {"TM_CONV_BASIS": "1", "TM_CONV_BASIS_MIN": "0"}],
                         ids=["default", "receivers", "basis"])
def test_bwd_fuse_matches_rows(precision, extra, fuse):
    old, _ = _run(precision, {"TM_CONV_BWD_FUSE": "0", **extra})
    new, err = _run(precision, {"TM_CONV_BWD_FUSE": fuse, "TM_DEBUG": "1", **extra})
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
    b, _ = _run("fp64", {"TM_CONV_BWD_FUSE": fuse, **env})
    assert a.tobytes() == b.tobytes()  # identical runs
    _close(a, old, 1e-12)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_recv_warp_atomics_match_ring(precision):
    """The receivers' per-warp dE/dY atomics (TM_RECV_WARP_ATOMIC, default) agree with the partial-sum ring."""
    old, _ = _run(precision, {"TM_RECV_WARP_ATOMIC": "0"})
    new, _ = _run(precision, {})
    _close(new, old, 1e-12 if precision == "fp64" else 1e-4)

"""SM80 mixed forward dispatch across graph sizes and moving frames."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
saved = {}
out = {}
for index, spec in enumerate(sys.argv[2:]):
    n, lattice = int(spec.split("/")[0]), float(spec.split("/")[1])
    print("MIXED CASE", n, file=sys.stderr, flush=True)
    if spec not in saved:
        repeats = (3, 3, 1) if n == 65 else (2, 2, (n + 31) // 32)
        a = bulk("Si", "diamond", a=lattice, cubic=True) * repeats
        if len(a) > n:
            del a[np.random.default_rng(807).choice(len(a), len(a) - n, replace=False)]
        a.rattle(.04, seed=77)
        g, *_ = build_graph([a], m.r_max + .12, m.species_of)
        assert (32 * n <= len(g.sender) <= 64 * n) == (lattice == 5.43), (spec, len(g.sender))
        saved[spec] = m.device_graph(g, repeated=False), g.positions.copy()
    view, initial = saved[spec]
    for frame, shift in enumerate((0., .026, -.013, 0.)):
        xyz = initial.copy()
        xyz[1, 0] += shift
        view.positions = xyz
        result = m.compute_graph(view, forces=True, virial=True, node_energy=True)
        for key, value in result.items():
            assert np.isfinite(value).all(), (n, frame, key)
            out[f"{index}/{frame}/{key}"] = value.copy()
np.savez(sys.argv[1], **out)
"""


def test_sm80_small_mixed_forward(tmp_path):
    """Restore the same 64-atom view after a larger graph changed the forward schedule."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    sizes = (64, 256, 64, 47, 48, 63, 65, 80, 96, 97, 128)
    inputs = [(n, 5.43) for n in sizes] + [(64, 6.8), (64, 4.2), (64, 5.43)]
    args = [f"{n}/{a}" for n, a in inputs]
    controls = ("TM_DETERMINISTIC", "TM_PROFILE", "TM_JIT", "TM_CONV_ATOMIC", "TM_CONV_SPLIT",
                "TM_FWD_CPT", "TM_FWD_STAGE", "TM_FWD_SB", "TM_FWD_PF", "TM_FWD_J", "TM_FWD_JW",
                "TM_CONV_FWD_BOUNDS", "TM_CONV_LOC", "TM_CONV_ORDER", "TM_MX_H16", "TM_FUSE")
    marker = "conv: SM80 small mixed forward, one channel per lane"
    for name, override in (("auto", {}), ("control", {"TM_FWD_CPT": "2"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", **override}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", *args, cwd=ROOT, env=env)
        cases = child.stderr.split("MIXED CASE ")[1:]
        assert len(cases) == len(inputs), child.stderr
        for (n, lattice), case in zip(inputs, cases):
            expected = name == "auto" and 48 <= n <= 96 and lattice == 5.43
            assert (marker in case) == expected, (n, lattice, case)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "control.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:  # Floating-point receiver atomics can change the last bits.
                peak = np.abs(got[key] - ref[key]).max()
                assert peak <= 2e-5 * max(1., np.abs(ref[key]).max()), (key, peak)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm80_scaled_forward(tmp_path, precision):
    """Cross the small-graph threshold and the previous upper bound, then reuse a graph."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 with the MPA-0 export")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    lo, hi = 4 * sms, 48 * sms
    cases = [(n, 5.43) for n in (lo - 1, lo, lo + 1, hi, hi + 1, lo)]
    inputs = [f"{n}/{a}" for n, a in cases]
    marker = "conv: SM80 scaled forward"
    script = _RUN.replace('precision="mixed"', f'precision="{precision}"')
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_")))
    for name, opts in (("auto", {}), ("override", {"TM_FWD_CPT": "2" if precision == "mixed" else "1", "TM_RECV_COMPACT_GY": "0"}),
                      ("fixed", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=remove)
        child = run_python(script, tmp_path / f"{name}.npz", *inputs, cwd=ROOT, env=env)
        logs = child.stderr.split("MIXED CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr
        for (n, _), log in zip(cases, logs):
            expected = name == "auto" and lo <= n
            assert (marker in log) == expected, (name, n, log[-1500:])
            assert ("compact joint gradient" in log) == expected, (name, n, log[-1500:])
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "override.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            n, _ = cases[int(key.split("/")[0])]
            limit = 1e-6 * n if key.endswith("/energy") else 2e-5 * max(1., np.abs(ref[key]).max())
            error = np.abs(got[key] - ref[key]).max()
            assert error <= limit, (key, error, limit)

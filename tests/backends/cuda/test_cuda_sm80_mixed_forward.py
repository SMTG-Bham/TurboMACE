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
    size, spacing, *padding = spec.split("/")
    n, lattice = int(size), float(spacing)
    print("MIXED CASE", n, file=sys.stderr, flush=True)
    if spec not in saved:
        repeats = (3, 3, 1) if n == 65 else (2, 2, (n + 31) // 32)
        a = bulk("Si", "diamond", a=lattice, cubic=True) * repeats
        if len(a) > n:
            del a[np.random.default_rng(807).choice(len(a), len(a) - n, replace=False)]
        a.rattle(.04, seed=77)
        g, *_ = build_graph([a], m.r_max + .12, m.species_of)
        if lattice == 6.8:
            assert len(g.sender) < 32 * n
        elif lattice == 4.2:
            assert 64 * n < len(g.sender) <= 128 * n
        if padding:
            # Insert inactive periodic images before real edges. A 257-edge
            # row retains input order even though the average degree is low.
            count = int(padding[0]) - np.count_nonzero(g.receiver == 0)
            assert 0 < count < n
            g.sender = np.r_[np.arange(count, dtype=np.int32), g.sender]
            g.receiver = np.r_[np.zeros(count, dtype=np.int32), g.receiver]
            g.shifts = np.vstack((np.tile(3 * a.cell[0], (count, 1)), g.shifts))
            assert 32 * n <= len(g.sender) <= 128 * n
        saved[spec] = m.device_graph(g, repeated=False), g.positions.copy()
    view, initial = saved[spec]
    print("MIXED EDGES", len(view.sender), file=sys.stderr, flush=True)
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

    if torch.cuda.get_device_capability(0) != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    sizes = (64, 256, 64, 47, 48, 63, 65, 80, 96, 97, 128)
    inputs = [(n, 5.43) for n in sizes] + [(64, 6.8), (64, 4.2), (64, 5.43)]
    args = [f"{n}/{a}" for n, a in inputs]
    controls = ("TM_DETERMINISTIC", "TM_PROFILE", "TM_JIT", "TM_CONV_ATOMIC", "TM_CONV_SPLIT",
                "TM_FWD_CPT", "TM_FWD_STAGE", "TM_FWD_SB", "TM_FWD_PF", "TM_FWD_J", "TM_FWD_JW",
                "TM_CONV_FWD_BOUNDS", "TM_CONV_LOC", "TM_CONV_ORDER", "TM_MX_H16", "TM_FUSE")
    marker = "conv: SM80 small mixed forward, one channel per lane"
    for name, override in (("auto", {}), ("control", {"TM_FWD_CPT": "2"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_SM80_SHORT_CONV": "0", **override}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", *args, cwd=ROOT, env=env)
        cases = child.stderr.split("MIXED CASE ")[1:]
        assert len(cases) == len(inputs), child.stderr
        for (n, lattice), case in zip(inputs, cases):
            expected = name == "auto" and 48 <= n <= 96 and lattice == 5.43
            assert (marker in case) == expected, (n, lattice, case)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "control.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            # On a partition, one channel per lane can exceed the budget of
            # 40 warps per SM at J=4. Other populated rows may already scale.
            n, spacing = inputs[int(key.split("/")[0])]
            tiny = 48 <= n <= 96 and spacing == 5.43
            same_tree = 16 * n <= 40 * sms if tiny else n < 4 * sms or spacing == 6.8
            if same_tree and key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                peak = np.abs(got[key] - ref[key]).max()
                limit = 1e-6 * n if key.endswith("/energy") else 2e-5 * max(1., np.abs(ref[key]).max())
                assert peak <= limit, (key, peak, limit)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm80_scaled_forward(tmp_path, precision):
    """Cross the small-graph threshold and the previous upper bound, then reuse a graph."""
    import torch

    if torch.cuda.get_device_capability(0) != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 with the MPA-0 export")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    lo, hi = 4 * sms, 48 * sms
    cases = [(n, 5.43) for n in (127, 128, 191, 192, 216, lo - 1, lo, lo + 1, hi, hi + 1, lo, 128)]
    if sms == 108 and precision == "fp32":
        cases += [(215, 5.43), (224, 5.43), (288, 5.43), (289, 5.43), (240, 4.2)]
    if sms == 108 and precision == "mixed":
        cases += [(512, 5.43), (513, 5.43), (512, 4.2)]
    cases += [(216, 6.8), (216, 5.43)]
    inputs = [f"{n}/{a}" for n, a in cases]
    marker = "conv: SM80 scaled forward"
    script = _RUN.replace('precision="mixed"', f'precision="{precision}"')
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_SM80_")))
    modes = [("auto", {}), ("fixed", {"TM_DETERMINISTIC": "1"}),
             ("override", {"TM_FWD_CPT": "2" if precision == "mixed" else "1", "TM_RECV_COMPACT_GY": "0"})]
    if precision == "mixed":
        modes += [("prior", {"TM_SM80_SHORT_CONV": "0"}), ("full", {"TM_RECV_COMPACT_GY": "0"})]
    for name, opts in modes:
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=remove)
        child = run_python(script, tmp_path / f"{name}.npz", *inputs, cwd=ROOT, env=env)
        logs = child.stderr.split("MIXED CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr
        if name in ("auto", "fixed", "override"):
            unbounded = "SM80 mixed forward without launch bounds" in child.stderr
            assert unbounded == (precision == "mixed" and name == "auto" and sms == 108)
            if unbounded:
                assert "forward kernels spill under launch bounds" not in child.stderr, child.stderr[-4000:]
        for (n, _), log in zip(cases, logs):
            # A partition's 4*SM boundary can fall inside the tiny range
            # or below the minimum size for the first convolution's basis.
            edges = int(log.split("MIXED EDGES ")[1].split()[0])
            tiny = precision == "mixed" and 48 <= n <= 96 and 32 * n <= edges <= 64 * n
            short = precision == "mixed" and 128 <= n < lo and 32 * n <= edges <= 96 * n
            ordinary = n >= lo and 32 * n <= edges <= 128 * n
            default = name in ("auto", "full")
            full_warp = (precision == "mixed" and default and sms == 108 and
                         192 <= n <= 512 and 32 * n <= edges <= 64 * n)
            assert ("SM80 full-warp forward" in log) == full_warp, (name, n, log[-1500:])
            split = (precision == "fp32" and sms == 108 and name == "auto" and
                     128 <= n < lo and 32 * n <= edges <= 96 * n)
            if "SM80 split forward" in log:
                assert split, (name, n, log[-1500:])
            if split and n == 216:
                assert "SM80 split forward" in log, log[-1500:]
            scaled = not full_warp and ((ordinary and not tiny and (default or name == "prior")) or (short and default))
            assert (marker in log) == scaled, (name, n, log[-1500:])
            assert ("SM80 short mixed forward" in log) == (short and default and not full_warp), (name, n, log[-1500:])
            # Sparse rows can now use the compact layout from 128 atoms.
            early = short and sms == 108 and n <= 288 and edges <= 64 * n
            basis = early or n >= (300 if precision == "mixed" else 200)
            # The ordinary forward accepts denser inputs than the mixed
            # joint receiver below 2,048 rows (ampere_mixed).
            receiver = ordinary and (precision != "mixed" or n >= 2048 or edges <= 96 * n)
            compact = basis and ((receiver and name in ("auto", "prior")) or (short and name == "auto"))
            compact |= (precision == "fp32" and sms == 108 and name == "auto" and 128 <= n <= 216
                        and 32 * n <= edges <= 64 * n)
            assert ("compact joint gradient" in log) == compact, (name, n, log[-1500:])
            if n < lo and precision == "mixed":
                assert ("small joint receiver" in log) == (short and name == "auto"), log[-1500:]
            pair = short and name == "auto" and not compact and 160 <= n <= 2 * sms and edges <= 64 * n
            assert ("SM80 short receiver, J=2" in log) == pair, (name, n, log[-1500:])
            three = (precision == "fp32" and sms == 108 and name == "auto" and 216 < n <= 288
                     and 32 * n <= edges <= 64 * n)
            assert ("SM80 fp32 joint receiver, J=3" in log) == three, (name, n, log[-1500:])
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "override.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            n, _ = cases[int(key.split("/")[0])]
            limit = 1e-6 * n if key.endswith("/energy") else 2e-5 * max(1., np.abs(ref[key]).max())
            error = np.abs(got[key] - ref[key]).max()
            assert error <= limit, (key, error, limit)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm80_ordered_skin_rows(tmp_path, precision):
    """Compare split and unsplit launches on both sides of the row sorting limit."""
    import torch

    if torch.cuda.get_device_capability(0) != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 with the MPA-0 export")
    script = _RUN.replace('precision="mixed"', f'precision="{precision}"')
    cases = [f"{n}/5.43/{degree}" for n in (513, 1025, 1729) for degree in (256, 257)]
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_SM80_")))
    for name, overrides in (("base", {"TM_SM80_FWD_TRIM": "0"}), ("trim", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **overrides}, remove=remove)
        child = run_python(script, tmp_path / f"{name}.npz", *cases, cwd=ROOT, env=env)
        logs = child.stderr.split("MIXED CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        for log in logs:
            assert "SM80 scaled forward" in log and "compact joint gradient" in log, log[-1500:]
            assert ("SM80 trimmed forward" in log) == (name == "trim"), log[-1500:]
        if name == "base":
            continue
        with np.load(tmp_path / "base.npz") as ref, np.load(tmp_path / f"{name}.npz") as got:
            assert ref.files == got.files and ref.files
            for k in ref.files:
                if k.endswith(("/energy", "/node_energy")):
                    np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
                else:
                    np.testing.assert_allclose(got[k], ref[k], rtol=0.,
                                               atol=2e-5 * max(1., np.max(np.abs(ref[k]))), err_msg=k)

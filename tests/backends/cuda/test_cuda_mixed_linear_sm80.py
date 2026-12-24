"""SM80 linear dispatch for short rows and the two-blocks-per-SM thresholds."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_MODEL = """
import os
import sys
import numpy as np
import torch
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
outputs = {}

def evaluate(key, atoms, g):
    dg = model.device_graph(g, repeated=False)
    for step, delta in enumerate((0., .002, -.002)):
        pos = atoms.positions.copy()
        pos[0, 0] += delta
        dg.positions = pos
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for field, value in result.items():
            assert np.isfinite(value).all()
            outputs[f"{key}/{step}/{field}"] = value.copy()
"""


_RUN = _MODEL + """
target = 2 * torch.cuda.get_device_properties(0).multi_processor_count

def first_wide(dims):
    return next(n for n in range(1, 128 * target + 1)
                if sum((n * d + 127) // 128 for d in dims) >= target)

# Four harmonic blocks and two blocks cross at 1,707 and 6,870 rows on a 108-SM A100.
lo, hi = first_wide((1, 3, 5, 7)), first_wide((1, 3))
counts = {1535, 1536, lo - 1, lo, 4095, 4096, 4097, hi - 1, hi}
for n in sorted(counts):
    repeat = next(k for k in range(1, 32) if 8 * k**3 >= n)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    del atoms[n:]
    atoms.rattle(.02, seed=0)
    g, _, _ = build_graph([atoms], model.r_max + .012, model.species_of)
    evaluate(n, atoms, g)
np.savez(sys.argv[1], **outputs)
"""


_SHORT = _MODEL + """
from ase import Atoms

for index, spec in enumerate(sys.argv[3:]):
    n, target = map(int, spec.split("/"))
    if n == 135:
        # Uneven species segments of 27, 27 and 81 rows.
        atoms = Atoms("SrTiO3", cell=[3.905]*3, pbc=True,
                      scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]]) * 3
    else:
        if n <= 128:
            repeat = (2, 2, 2 if n <= 64 else 4)
        else:
            repeat = (3, 3, 3) if n == 216 else (4, 4, (n + 127) // 128)
        atoms = bulk("Si", "diamond", a=6.8 if n == 216 else 5.43, cubic=True) * repeat
        del atoms[n:]
    atoms.rattle(.02, seed=0)
    g, _, _ = build_graph([atoms], model.r_max + .012, model.species_of)
    if target:
        # Add inactive images to cross a density threshold by exactly one edge.
        assert len(g.sender) < target
        k = np.arange(target - len(g.sender), dtype=np.int32)
        g.sender = np.r_[g.sender, (k % n + 1 + k // n) % n]
        g.receiver = np.r_[g.receiver, k % n]
        g.shifts = np.vstack((g.shifts, np.tile(3 * atoms.cell[0], (len(k), 1))))
        assert len(g.sender) == target
    else:
        assert 32 * n <= len(g.sender) <= 128 * n
    print("LINEAR CASE", index, file=sys.stderr, flush=True)
    evaluate(index, atoms, g)
np.savez(sys.argv[1], **outputs)
"""


def test_sm80_mixed_linear_thresholds(tmp_path):
    """Keep atomic reductions active and compare with the general K32 schedule."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    remove = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_")))
    for name, settings in (("auto", {}), ("general", {"TM_MX_K32": "1"})):
        env = python_env(settings, remove=remove + ("TM_DETERMINISTIC", "TM_PROFILE", "TM_GRAPH"))
        run_python(_RUN, tmp_path / f"{name}.npz", "mixed", cwd=ROOT, env=env)
    _compare_outputs(tmp_path)


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_short_mixed_linear(tmp_path, precision):
    """Check masked forward and reverse launches, then reuse an eligible size after fallback."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    # Keep 256 rows dense so the forward still uses small-row FMAs beyond the upper bound.
    cases = [(63, 0), (64, 0), (127, 0), (128, 0), (135, 0), (191, 0), (192, 0), (213, 0), (214, 0),
             (216, 32 * 216 - 1), (216, 32 * 216),
             (216, 128 * 216), (216, 128 * 216 + 1), (255, 0), (256, 128 * 256), (135, 0)]
    remove = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_", "TM_SM80_")))
    if precision == "fp32":
        cases = [(63, 0), (64, 0), (135, 0), (216, 32 * 216), (255, 0), (256, 0),
                 (300, 0), (768, 0), (769, 0), (135, 0)]
    args = [precision, *(f"{n}/{edges}" for n, edges in cases)]
    for name, settings in (("auto", {}), ("general", {"TM_SM80_SHORT_LINEAR": "0"})):
        # The limits count stored edges, so the inactive ones stay in the rows.
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0",
                          "TM_SM80_MIXED_PRODUCT": "0", **settings},
                         remove=remove + ("TM_PROFILE",))
        child = run_python(_SHORT, tmp_path / f"{name}.npz", *args, cwd=ROOT, env=env)
        logs = child.stderr.split("LINEAR CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        for (n, edges), log in zip(cases, logs):
            if precision == "fp32":
                expected = name == "auto" and 64 <= n <= 768
            else:
                expected = name == "auto" and 64 <= n < 256 and (not edges or 32 * n <= edges <= 128 * n)
            masked = [line for line in log.splitlines() if "SM80 masked linear" in line]
            assert bool(masked) == expected, (name, n, edges, log[-2000:])
            staged = [line for line in log.splitlines() if "SM80 staged linear" in line]
            prefetch = precision == "fp32" or (n >= 192 and edges <= 96 * n)
            assert bool(staged) == (prefetch and any("ks=1," in s for s in masked)), log[-2000:]
            if n == 216 and expected and edges <= 96 * n:
                assert staged, log[-2000:]
            if expected:
                assert {line.rsplit("bwd=", 1)[-1] for line in masked} == {"0", "1"}, masked
    _compare_outputs(tmp_path)


def _compare_outputs(tmp_path):
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "general.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                # Floating-point atomics can change the order of gradient sums.
                err = np.linalg.norm(got[key] - ref[key]) / max(np.linalg.norm(ref[key]), 1e-12)
                assert err < 2e-5, (key, err)

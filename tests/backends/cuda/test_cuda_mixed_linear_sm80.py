"""SM80 128-column mixed linears around the two-blocks-per-SM thresholds."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import os
import sys
import numpy as np
import torch
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
target = 2 * torch.cuda.get_device_properties(0).multi_processor_count

def first_wide(dims):
    return next(n for n in range(1, 128 * target + 1)
                if sum((n * d + 127) // 128 for d in dims) >= target)

# Four harmonic blocks and two blocks cross at 1,707 and 6,870 rows on a 108-SM A100.
lo, hi = first_wide((1, 3, 5, 7)), first_wide((1, 3))
counts = {1535, 1536, lo - 1, lo, 4095, 4096, 4097, hi - 1, hi}
outputs = {}
for n in sorted(counts):
    repeat = next(k for k in range(1, 32) if 8 * k**3 >= n)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    del atoms[n:]
    atoms.rattle(.02, seed=0)
    g, _, _ = build_graph([atoms], model.r_max + .012, model.species_of)
    dg = model.device_graph(g, repeated=False)
    for step, delta in enumerate((0., .002, -.002)):
        pos = atoms.positions.copy()
        pos[0, 0] += delta
        dg.positions = pos
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for field, value in result.items():
            assert np.isfinite(value).all()
            outputs[f"{n}/{step}/{field}"] = value.copy()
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
        run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "general.npz") as ref:
        assert got.files == ref.files
        for key in ref.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                # Floating-point atomics can change the order of gradient sums.
                err = np.linalg.norm(got[key] - ref[key]) / max(np.linalg.norm(ref[key]), 1e-12)
                assert err < 2e-5, (key, err)

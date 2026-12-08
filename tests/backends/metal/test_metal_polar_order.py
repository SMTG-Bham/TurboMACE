"""Metal backend: the grouped execution order of the polar ops (#478, metal_polar.mm, polar_order).

The polar ops run on the host and wait for the GPU work before them; the engine runs them in an order that groups
them, so fewer of them wait. ``TM_METAL_POLAR_GROUP=0`` (read at every call) keeps the program order. Checked on a
synthetic polar program that needs no PolarMACE oracle (``support.synthetic_polar``): the GPU waits per call, the
same energies and multipoles bitwise and forces / stress to float32 rounding with and without grouping, and the
results against the CPU fp32 engine to the tolerances of ``test_metal_polar.py``.
"""

import re

import numpy as np
import pytest

from support.devices import requires_metal
from support.process_helpers import python_env, run_python

pytest.importorskip("torch")

pytestmark = [pytest.mark.metal,
              requires_metal]


@pytest.fixture(scope="module")
def program():
    from support.synthetic_polar import make_synthetic_polar_program

    return make_synthetic_polar_program()


def _compute(model, atl, group, monkeypatch):
    monkeypatch.setenv("TM_METAL_POLAR_GROUP", group)
    return model.compute(atl)


def test_metal_polar_order_matches_program_order_and_cpu(program, monkeypatch):
    from support.synthetic_polar import synthetic_polar_structures
    from turbomace import load

    cpu = load(program, precision="fp32")
    met = load(program, device="metal", precision="fp32")
    ats = synthetic_polar_structures()
    for atl in [[at] for at in ats] + [ats]:
        r_c = cpu.compute(atl)
        r_0 = _compute(met, atl, "0", monkeypatch)
        r_1 = _compute(met, atl, "1", monkeypatch)
        assert np.array_equal(r_1["energy"], _compute(met, atl, "1", monkeypatch)["energy"])  # deterministic
        for k in ("energy", "charges", "dipoles", "dipole"):  # the same kernels on the same inputs
            assert np.array_equal(r_1[k], r_0[k]), k
        for k in ("forces", "stress"):  # gradients with several consumers may sum in another order
            a, b = np.asarray(r_1[k]), np.asarray(r_0[k])
            assert np.abs(a - b).max() <= 1e-6 * max(1.0, float(np.abs(b).max())), k
        n = np.array([len(at) for at in atl])
        assert np.all(np.abs(r_1["energy"] - r_c["energy"]) / n <= 2e-5 * np.maximum(1.0, np.abs(r_c["energy"]) / n))
        for k, tol in (("forces", 2e-4), ("stress", 2e-5), ("charges", 1e-4), ("dipoles", 1e-4), ("dipole", 1e-4)):
            a, b = np.asarray(r_1[k]), np.asarray(r_c[k])
            assert np.abs(a - b).max() <= tol * max(1.0, float(np.abs(b).max())), k


_SYNCS = """
from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures
from turbomace import load
met = load(make_synthetic_polar_program(), device="metal", precision="fp32")
ats = synthetic_polar_structures()
met.compute(ats[2:], forces=False, stress=False)
met.compute(ats[2:])
"""


@pytest.mark.parametrize("group,expected", [("1", (6, 6)), ("0", (9, 7))])
def test_metal_polar_syncs(group, expected):
    """GPU waits of the polar ops per energy call and per energy + forces + stress call (TM_TIMING=1 reports them):
    two-step model with the local electron energy, 15 polar ops."""
    out = run_python(_SYNCS, env=python_env({"TM_TIMING": "1", "TM_METAL_POLAR_GROUP": group}))
    found = re.findall(r"metal polar syncs: forward (\d+) backward (\d+) \(grouping (on|off)\)", out.stderr)
    mode = "on" if group == "1" else "off"
    assert [tuple(f) for f in found] == [(str(expected[0]), "0", mode), (str(expected[0]), str(expected[1]), mode)], \
        out.stderr[-2000:]

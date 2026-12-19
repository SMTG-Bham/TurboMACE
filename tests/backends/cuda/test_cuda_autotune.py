"""Schedule choice, CUDA graph invalidation and fallback on the same engine."""

import os

import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import os
import sys
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk

import turbomace as tm
from turbomace import _cuda_tune as tune
from turbomace.ase import TurboMACECalculator

cache = Path(sys.argv[1])
source = os.environ.get("TM_REPEATED_MPA0")
if not source:
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    torch.set_default_dtype(torch.float64)
    source = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(14,), r_max=6.,
                                     radial_MLP=(64, 64, 64)))
calc = TurboMACECalculator(tm.load(source, device="cuda", precision="fp32"))
eng = calc.model.engine
a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
del a[-1]  # incomplete tile and half-full final block
a.rattle(.03, seed=4)
before = a.positions.copy()

def evaluate(atoms):
    for _ in range(7):
        calc.calculate(atoms)
    return {k: np.array(calc.results[k], copy=True) for k in ("energy", "forces", "stress")}

if sys.argv[2] == "override":
    result = calc.autotune(a, cache_dir=cache)
    assert result["schedule"] == "auto" and set(result["timings_ms"]) == {"auto"}, result
    assert eng._forward_schedule_info()["mode"] == 0
    sys.exit(0)

for bad in (-1, 6, 1):
    try:
        eng._set_forward_schedule(bad)
    except ValueError:
        continue
    raise AssertionError("invalid schedule or missing graph")
ref = evaluate(a)
accepted = []
for mode in range(1, len(tune._MODES)):
    eng._set_forward_schedule(mode)
    result = evaluate(a)
    if eng._forward_schedule_info()["applied"] == mode:
        accepted.append(mode)
    assert tune._matches(result, ref, len(a)), mode
assert accepted
chosen = accepted[-1]
eng._set_forward_schedule(chosen)
assert tune._matches(evaluate(a), ref, len(a))
assert eng._forward_schedule_info()["applied"] == chosen
dilute = a.copy()
dilute.set_cell(1.35 * a.cell, scale_atoms=True)
for other in (dilute, a[:-5]):
    # An affine expansion can legally retain every original skin edge.
    # Use a fresh list to change the edge count while keeping N fixed.
    TurboMACECalculator(calc.model).calculate(other)
    assert eng._forward_schedule_info()["applied"] == 0, eng._forward_schedule_info()
    assert tune._matches(evaluate(a), ref, len(a))
    assert eng._forward_schedule_info()["applied"] == chosen

# Keep both densities, including when only the shorter list has a win.
for current in (accepted[0], 0):
    TurboMACECalculator(calc.model).calculate(dilute)
    eng._set_forward_schedule(chosen)
    evaluate(a)
    eng._set_forward_schedule(current, retain=True)
    assert tune._matches(evaluate(a), ref, len(a))
    assert eng._forward_schedule_info()["applied"] == current
    alt = TurboMACECalculator(calc.model)
    for _ in range(7):
        alt.calculate(dilute)
        assert eng._forward_schedule_info()["applied"] == chosen
    eng._set_forward_schedule(0)
    TurboMACECalculator(calc.model).calculate(dilute)
    assert eng._forward_schedule_info()["applied"] == 0

# Exercise the early trial even on devices that normally defer it.
if sys.argv[2] == "early":
    from turbomace import neighbors
    neighbors.ASE_INNER_LIMIT = 0

# Exercise the cache hit independently of timing noise on CI.
fingerprints = []
original = tune._fingerprint
def count(program):
    fingerprints.append(original(program))
    return fingerprints[-1]
tune._fingerprint = count
saved = []
write = tune._write
def record(path, schedule):
    saved.append(path)
    write(path, schedule)
tune._write = record
decision = calc.autotune(a, cache_dir=cache)
tune._write = write
assert len(fingerprints) == 1
for choice in [decision] + ([decision["inner"]] if "inner" in decision else []):
    assert len(choice["confirmation_ms"]) <= 2
    assert choice["screen_calls"].keys() == choice["timings_ms"].keys()
    assert choice["screen_calls"]["auto"] == 32
    assert set(choice["screen_calls"].values()) <= {16, 32}
    assert choice["timings_ms"].keys().isdisjoint(choice["pruned_calls"])
    assert all(16 < calls < 32 for calls in choice["pruned_calls"].values())
    assert choice["schedule"] in choice["timings_ms"]
assert not decision["cached"] and "auto" in decision["timings_ms"], decision
paths = list(cache.glob("*.json"))
assert len(paths) == 1 + ("inner" in decision)
if sys.argv[2] == "early":
    assert decision["inner"]["first_call"] == 16
assert set(paths) == set(saved)
tune._write(saved[0], tune._MODES[chosen])
if "inner" in decision:
    tune._write(saved[1], "auto")
second = TurboMACECalculator(tm.load(source, device="cuda", precision="fp32"))
hit = second.autotune(a, cache_dir=cache)
assert len(fingerprints) == 2 and fingerprints[0] == fingerprints[1]
assert not hit["screen_calls"] and not hit["pruned_calls"] and hit["confirmation_ms"] == [] and hit["timings_ms"] == {}
assert hit["cached"] and hit["schedule"] == tune._MODES[chosen], hit
assert second.model.engine._forward_schedule_info()["applied"] == chosen
assert eng._forward_schedule_info()["mode"] == tune._MODES.index(decision["schedule"])
np.testing.assert_array_equal(a.positions, before)
if "inner" in hit:
    # Different cached decisions must be honoured on both sides of
    # the switch and when motion retires the shorter list.
    switch = hit["inner"]["first_call"]
    assert hit["inner"]["schedule"] == "auto" and switch in (16, 256)
    info = second.model.engine._forward_schedule_info
    for _ in range(switch - 1):
        second.calculate(a)
    assert info()["applied"] == chosen
    second.calculate(a)
    assert info()["applied"] == 0
    assert tune._matches(second.results, ref, len(a))
    moved = a.copy()
    moved.positions[0, 0] += .07
    second.calculate(moved)
    assert info()["applied"] == chosen
    second.calculate(a)
    assert tune._matches(second.results, ref, len(a))

# Cross the 512-row tile boundary with nonuniform distances. A zero
# component in a symmetric crystal can hide a wrong output scale.
b = bulk("Si", "diamond", a=5.43, cubic=True) * 5
del b[-3:]
b.rattle(.05, seed=52)
eng._set_forward_schedule(0)
# Keep a fixed skin. A shorter list on call 16 would deliberately
# invalidate the choice halfway through the sweep on some GPUs.
calc = TurboMACECalculator(calc.model, skin=0.5)
target = evaluate(b)
for mode in accepted:
    eng._set_forward_schedule(mode)
    assert tune._matches(evaluate(b), target, len(b)), mode
    assert eng._forward_schedule_info()["applied"] == mode, eng._forward_schedule_info()
eng._set_forward_schedule(0)

# A syntactically valid but numerically unsound cached choice must lose.
tune._matches = lambda *args: False
bad = second.autotune(a, cache_dir=cache)
assert not bad["cached"] and bad["schedule"] == "auto", bad
assert second.model.engine._forward_schedule_info()["mode"] == 0
"""


@pytest.mark.parametrize("override", [None, "early", "TM_FWD_CPT", "TM_DETERMINISTIC"])
def test_forward_schedules(tmp_path, override):
    settings = {"TM_GRAPH": "1", "TM_DETERMINISTIC": "0"}
    scenario = override or "search"
    if override and override.startswith("TM_"):
        settings[override] = "1"
        scenario = "override"
    env = python_env(settings, remove=[k for k in os.environ if k.startswith(
        ("TM_FWD_", "TM_CONV_", "TM_JIT", "TM_SPLINE_PLANES", "TM_MX_H16"))])
    run_python(_RUN, tmp_path, scenario, cwd=ROOT, env=env)

"""CPU engine time record (#284): Engine.set_profiling / profile / reset_profile in both precisions."""

import numpy as np
import pytest

from support.model_cases import engine_on_oracle_graph
from turbomace import Graph, load

STAGES = {"graph", "prepare", "geometry", "plan", "harmonics", "halo", "energy", "zero_grad", "dE_dvec", "forces",
          "virial", "profile_output"}


def recorded(p):
    return sum(p["stages"].values()) + sum(op["forward_ms"] + op["backward_ms"] for op in p["ops"])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_profile_records_stages_and_ops_that_add_up_to_the_call(precision, variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision=precision)
    e = tm.engine
    assert not e.profiling
    off = engine_on_oracle_graph(tm, o, version=1)
    assert e.profile()["calls"] == 0  # off: nothing recorded
    e.set_profiling(True)
    assert e.profiling
    on = [engine_on_oracle_graph(tm, o, version=1) for _ in range(2)]
    p = e.profile()
    assert p["calls"] == 2
    assert set(p["stages"]) == STAGES
    assert all(v >= 0 for v in p["stages"].values())
    assert p["stages"]["profile_output"] == 0  # only TM_PROFILE=1 prints
    names = [op["name"] for op in p["ops"]]
    assert "conv" in names and [op["index"] for op in p["ops"]] == list(range(len(names)))
    assert all(op["forward_ms"] >= 0 and op["backward_ms"] >= 0 for op in p["ops"])
    assert sum(op["forward_ms"] for op in p["ops"]) > 0 and sum(op["backward_ms"] for op in p["ops"]) > 0
    assert p["stages"]["geometry"] > 0 and p["stages"]["dE_dvec"] > 0
    # the lap clock tiles the call: the stages and ops add up to the call's own wall time (within 2%)
    assert recorded(p) <= p["total_ms"] * (1 + 1e-9)
    assert recorded(p) == pytest.approx(p["total_ms"], rel=0.02)
    assert p["parts"] == [] or all(part["ms"] >= 0 or "other" in part["part"] for part in p["parts"])
    # profiling never changes results
    for r in on:
        for k in ("energy", "forces", "stress"):
            assert np.array_equal(r[k], off[k]), k
    e.reset_profile()
    p = e.profile()
    assert p["calls"] == 0 and p["total_ms"] == 0 and recorded(p) == 0
    e.set_profiling(False)
    engine_on_oracle_graph(tm, o, version=1)
    assert e.profile()["calls"] == 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tm_profile_env_prints_op_lines_and_records(precision):
    """TM_PROFILE=1 keeps its stderr lines ("fwd <op> <ms> ms", parsed by other tools) and turns the record on."""
    import os
    import re
    import subprocess
    import sys

    tests = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = (f"import sys; sys.path.insert(0, {tests!r})\n"
            "from support.helpers import make_model, sample_structures\n"
            "from turbomace.export.mace_export import export_model\n"
            "from turbomace import load\n"
            f"tm = load(export_model(make_model()), precision={precision!r})\n"
            "tm.compute(sample_structures())\n"
            "p = tm.engine.profile()\n"
            "print('RECORD', p['calls'], p['stages']['profile_output'] > 0)\n")
    env = dict(os.environ, TM_PROFILE="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = re.findall(r"^(fwd|bwd) (\S+)\s+([0-9.]+) ms$", out.stderr, re.M)
    assert {d for d, _, _ in lines} == {"fwd", "bwd"} and any(n == "conv" for _, n, _ in lines)
    record = [line for line in out.stdout.splitlines() if line.startswith("RECORD ")]
    assert len(record) == 1, out.stdout[-2000:]
    _, calls, printed = record[0].split()
    assert int(calls) >= 1 and printed == "True"


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_profile_energy_only_call_has_no_backward(precision, variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision=precision)
    tm.engine.set_profiling(True)
    snd, rcv = o["edge_index"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], o["cell"][o["batch"][snd]])
    g = Graph(positions=o["positions"], species=o["species"].astype(np.int32), system=o["batch"].astype(np.int32),
              sender=snd.astype(np.int32), receiver=rcv.astype(np.int32), shifts=shifts, n_systems=o["n_systems"],
              version=-1)
    tm.compute_graph(g, forces=False, virial=False)
    p = tm.engine.profile()
    assert p["calls"] == 1
    assert all(op["backward_ms"] == 0 for op in p["ops"])
    assert p["stages"]["forces"] == 0 and p["stages"]["dE_dvec"] == 0
    assert recorded(p) == pytest.approx(p["total_ms"], rel=0.02)

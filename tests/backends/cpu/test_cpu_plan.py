"""CPU lifetime-planned arena (#23, F8): node and edge values share one buffer by lifetime.

The plan changes only where buffers live: every output must equal TM_PLAN=0 (each value in its own vectors)
bit for bit, in both precisions, with gradients and energy-only, and the arena must be smaller than the values.
"""


import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python

from support.model_cases import VARIANTS

PLAN_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in NAMES:
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None])[:2]:
        prog = export_model(model, head=head)
        for precision in ("fp64", "fp32"):
            tag = f"{name}/{head}/{precision}"
            tm = load(prog, precision=precision)
            g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
            feats = None
            if kw.get("embedding"):
                from support.helpers import FEATURES
                feats = FEATURES
            res = tm.compute_graph(g, forces=False, virial=False, features=feats)  # a plan without gradients
            out[f"{tag}/energy_only"] = res["energy"]
            for k, v in tm.compute_graph(g, node_energy=True, features=feats).items():
                out[f"{tag}/{k}"] = v
            rep = tm.engine.memory_report()
            out[f"{tag}/allocated"] = np.array(rep["values_allocated"])
            out[f"{tag}/logical"] = np.array(rep["node_values"] + rep["edge_values"])
            res = tm.compute_graph(g, forces=False, virial=False, features=feats)  # and back
            out[f"{tag}/energy_only2"] = res["energy"]
np.savez(sys.argv[1], **out)
'''


# TM_PLAN=0: every value in its own vectors (and no first-writer overwrite); TM_OVERWRITE=0: the planned arena
# with every gradient zeroed and accumulated
# TM_ALIGN=0: the allocator of the arena, the tables and owned buffers changes addresses only (#297)
@pytest.mark.parametrize("switch,on", [("TM_PLAN", "1"), ("TM_OVERWRITE", "1"), ("TM_ALIGN", "1")])
@pytest.mark.parametrize("names", [list(VARIANTS)[i::4] for i in range(4)], ids=lambda n: n[0])
def test_planned_arena_is_bit_identical(tmp_path, names, switch, on):
    script = PLAN_SCRIPT.replace("NAMES", repr(names))
    results = {}
    for plan in (on, "0"):
        path = tmp_path / f"plan{plan}.npz"
        env = python_env()
        env[switch] = plan
        run_python(script, path, cwd=ROOT, env=env, timeout=1800)
        results[plan] = dict(np.load(path))
    planned, own = results[on], results["0"]
    assert planned.keys() == own.keys()
    for key in planned:
        if key.endswith("/allocated"):
            logical = planned[key.replace("allocated", "logical")]
            assert 0 < planned[key] < logical, key  # buffers overlap by lifetime
            if switch == "TM_PLAN":
                assert own[key] >= own[key.replace("allocated", "logical")], key
        elif key.endswith("/logical"):
            continue
        else:
            assert np.array_equal(planned[key], own[key]), key


ALIGN_SCRIPT = r'''
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

model = make_model(**VARIANTS[NAME])
for precision in ("fp64", "fp32"):
    tm = load(export_model(model), precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    tm.compute_graph(g)
'''


def test_arena_and_tables_are_64_byte_aligned():
    name = next(iter(VARIANTS))
    proc_env = python_env()
    proc_env["TM_DEBUG"] = "1"
    err = run_python(ALIGN_SCRIPT.replace("NAME", repr(name)), cwd=ROOT, env=proc_env, timeout=1800).stderr
    arenas = [ln for ln in err.splitlines() if "arena base" in ln]
    tables = [ln for ln in err.splitlines() if "radial: table base" in ln]
    assert arenas, err
    for ln in arenas + tables:
        assert "mod 64 = 0" in ln, ln

"""Early rejection in the CPU spline grid search (on by default, TM_GRID_PROBE=0 disables it; #790).

A trial grid is first measured on its first and last sampled intervals and rejected when they already miss the
tolerance by 2%; otherwise the whole sample is measured as before. Only rejected trials change, so the tables, the
reported spline error and every result must be bit-identical, with fewer MLP rows searched. The switches are read once
per process, so each setting runs in its own subprocess.
"""
import json
import re

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

CHILD = r"""
import json, sys, warnings
import numpy as np
from support.helpers import sample_structures
from turbomace import load
warnings.simplefilter("ignore")
out = {}
for name, path, precision in json.loads(sys.argv[1]):
    tm = load(path, precision=precision)
    res = []
    for at in sample_structures():
        r = tm.compute(at, forces=True, stress=True)
        res.append({"e": float(np.sum(r["energy"])), "f": np.asarray(r["forces"]).tolist(),
                    "s": np.asarray(r["stress"]).tolist()})
    # the structures bring new elements in turn, so later tables are incremental rebuilds, which read the failed-level
    # bound that the probe can lower
    out[f"{name}/{precision}"] = {"res": res, "err": float(tm.spline_error)}
print("RESULT" + json.dumps(out))
"""

VARIANTS = ["residual", "agnesi_zbl", "soft_transform", "nonlinear"]
BY_LEVEL = {"TM_GRID_NEIGHBOUR": "0"}  # the search from the neighbouring segment has few trials left to reject
SEARCHES = {"level": BY_LEVEL, "serial": {**BY_LEVEL, "TM_TABLE_LEVEL": "0"}, "shared_grid": {"TM_PAIR_GRID": "0"},
            "no_fine_steps": {**BY_LEVEL, "TM_GRID_STEPS": "0"}}
REMOVE = ("TM_GRID_PROBE", "TM_GRID_NEIGHBOUR", "TM_TABLE_LEVEL", "TM_PAIR_GRID", "TM_GRID_STEPS", "TM_PROFILE", "TM_XTABLE")


@pytest.fixture(autouse=True)
def cubic_tables(monkeypatch):
    """The search under test is the cubic build's."""
    monkeypatch.setenv("TM_BSPLINE", "0")


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    from support.helpers import make_model
    from support.model_cases import VARIANTS as CASES
    from turbomace.export.mace_export import export_model

    d = tmp_path_factory.mktemp("grid-probe")
    paths = {}
    for name in VARIANTS:
        paths[name] = str(d / f"{name}.tmace")
        export_model(make_model(**CASES[name])).save(paths[name])
    return paths


def _run(paths, env):
    jobs = [(v, paths[v], p) for v in VARIANTS for p in ("fp64", "fp32")]
    r = run_python(CHILD, json.dumps(jobs), env=python_env({"TM_PROFILE": "1", **env}, remove=REMOVE))
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")][0]
    rows = [(int(n), bool(p)) for n, p in re.findall(r"search [0-9.]+ ms \((\d+) MLP rows(, probed)?\)", r.stderr)]
    return json.loads(line[6:]), rows


@pytest.mark.parametrize("search", list(SEARCHES))
def test_probe_gives_the_same_tables_with_fewer_rows(programs, search):
    base, rows0 = _run(programs, {**SEARCHES[search], "TM_GRID_PROBE": "0"})
    probed, rows1 = _run(programs, SEARCHES[search])  # the default
    assert rows0 and len(rows0) == len(rows1), (rows0, rows1)
    assert not any(p for _, p in rows0) and all(p for _, p in rows1)
    for key in base:
        assert base[key]["err"] == probed[key]["err"], key
        for a, b in zip(base[key]["res"], probed[key]["res"]):
            assert a["e"] == b["e"], key
            assert np.array_equal(a["f"], b["f"]) and np.array_equal(a["s"], b["s"]), key
    assert sum(n for n, _ in rows1) < sum(n for n, _ in rows0), (rows0, rows1)


def test_neighbour_search_meets_the_tolerance_with_fewer_rows(programs):
    """The default search of the per-pair grids starts from the neighbouring segment (TM_GRID_NEIGHBOUR). Its grids may
    differ from those found by level, not their accuracy."""
    level, rows0 = _run(programs, BY_LEVEL)
    neighbour, rows1 = _run(programs, {})
    for key in level:
        limit = 1e-7 if key.endswith("fp64") else 2e-7  # fp32: the rounding of the stored numbers on top
        assert 0 < neighbour[key]["err"] <= limit and level[key]["err"] <= limit, key
        for a, b in zip(level[key]["res"], neighbour[key]["res"]):
            tol = 1e-5 if key.endswith("fp64") else 1e-3
            scale = max(1.0, np.abs(a["f"]).max())
            assert np.abs(np.subtract(a["f"], b["f"])).max() <= tol * scale, key
    assert sum(n for n, _ in rows1) < 0.8 * sum(n for n, _ in rows0), (rows0, rows1)

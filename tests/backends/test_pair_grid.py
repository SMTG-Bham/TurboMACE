"""Element-pair spline tables with per-pair grids (TM_PAIR_GRID, TM_GRID_STEPS, TM_PAIR_SEGS) and the ZBL
early return (TM_ZBL_SKIP).

Per-pair grids choose the interval counts of every pair table separately (the Agnesi and Soft transforms
move each pair's rough short-range part to its own r0), so the tables are smaller for the same tolerance
and the results stay within the spline tolerance of the exact radial MLP. The ZBL early return leaves the
results bit-identical.

Models with apply_cutoff=False and no element-pair inputs get one CPU table in the transformed distance instead
(TM_XTABLE): it serves every pair, is far smaller, and meets the same tolerance against the exact MLP.
"""

import re

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python
from turbomace import load
from turbomace.export.mace_export import export_model

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def _need(device):
    if device == "cuda":
        skip_unless_cuda()


KW = {"agnesi_zbl": dict(distance_transform="Agnesi", pair_repulsion=True),
      "soft_transform": dict(distance_transform="Soft")}


@pytest.fixture(scope="module", params=list(KW))
def program(request):
    return export_model(make_model(**KW[request.param]))


@pytest.fixture(scope="module")
def agnesi():
    return export_model(make_model(**KW["agnesi_zbl"]))


def _run(program, device, monkeypatch, env, budget=None, radial="spline"):
    for k in ("TM_PAIR_GRID", "TM_GRID_STEPS", "TM_PAIR_SEGS", "TM_ZBL_SKIP"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TM_DEBUG", "1")
    m = load(program, device=device, radial=radial, spline_mem_budget=budget)
    out = m.compute(sample_structures(), forces=True, stress=True)
    return m, out


def _close(x, ref, tol):
    """|x - ref| <= tol * max(1, |ref|) (the short-range test cell has forces of ~1000 eV/A)."""
    x, ref = np.asarray(x), np.asarray(ref)
    assert np.all(np.abs(x - ref) <= tol * np.maximum(1.0, np.abs(ref))), np.max(np.abs(x - ref))


def _table_mb(text):
    # the host build prints "radial:...", the CUDA device build (the CUDA default) "radial (device build):..."
    found = re.findall(r"radial(?: \(device build\))?: \d+ pair tables x .* ([0-9.]+) MB", text)
    assert found, text[-2000:]
    return float(found[-1])


@pytest.mark.parametrize("device", DEVICES)
def test_pair_grids_are_smaller_and_accurate(program, device, monkeypatch, capfd):
    _need(device)
    _, shared = _run(program, device, monkeypatch, {"TM_PAIR_GRID": "0"})
    mb_shared = _table_mb(capfd.readouterr().err)
    _, pair = _run(program, device, monkeypatch, {})
    err = capfd.readouterr().err
    mb_pair = _table_mb(err)
    assert "per-pair grids" in err
    assert "x-table" not in err  # apply_cutoff=True: the MLP input carries the envelope
    assert mb_pair < 0.8 * mb_shared, (mb_pair, mb_shared)
    _, exact = _run(program, device, monkeypatch, {}, radial="exact")
    capfd.readouterr()
    tol_e, tol_f = 2e-6, 2e-5
    n = np.array([len(a) for a in sample_structures()])
    for ref in (exact, shared):
        _close(pair["energy"] / n, ref["energy"] / n, tol_e)
        _close(np.concatenate(pair["forces"]), np.concatenate(ref["forces"]), tol_f)


@pytest.mark.parametrize("device", DEVICES)
def test_pair_grids_fit_a_budget_the_shared_grid_does_not(agnesi, device, monkeypatch, capfd):
    _need(device)
    if device == "cuda":
        # Compare the same cubic representation at both budgets. Automatic
        # CUDA tables can retry a smaller quintic grid before the exact MLP.
        monkeypatch.setenv("TM_CUDA_QUINTIC", "0")
    _run(agnesi, device, monkeypatch, {"TM_PAIR_GRID": "0"}, budget=1 << 34)
    mb_shared = _table_mb(capfd.readouterr().err)
    _run(agnesi, device, monkeypatch, {}, budget=1 << 34)
    mb_pair = _table_mb(capfd.readouterr().err)
    budget = int(0.5 * (mb_shared + mb_pair) * 1048576)
    m, _ = _run(agnesi, device, monkeypatch, {}, budget=budget)
    assert not any("falling back to the exact radial MLP" in s for s in m.notices), m.notices
    m, _ = _run(agnesi, device, monkeypatch, {"TM_PAIR_GRID": "0"}, budget=budget)
    assert any("falling back to the exact radial MLP" in s for s in m.notices), m.notices


@pytest.mark.parametrize("device", DEVICES)
def test_pair_grid_segment_counts_agree(agnesi, device, monkeypatch, capfd):
    _need(device)
    _, a = _run(agnesi, device, monkeypatch, {"TM_PAIR_SEGS": "32", "TM_GRID_STEPS": "0"})
    _, b = _run(agnesi, device, monkeypatch, {})
    capfd.readouterr()
    n = np.array([len(x) for x in sample_structures()])
    _close(a["energy"] / n, b["energy"] / n, 2e-6)
    _close(np.concatenate(a["forces"]), np.concatenate(b["forces"]), 2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_zbl_skip_is_bit_identical(agnesi, device, monkeypatch):
    _need(device)
    _, a = _run(agnesi, device, monkeypatch, {"TM_ZBL_SKIP": "0"})
    _, b = _run(agnesi, device, monkeypatch, {})
    for k in ("energy", "forces", "stress"):
        x = np.concatenate([np.ravel(v) for v in a[k]]) if isinstance(a[k], list) else np.ravel(a[k])
        y = np.concatenate([np.ravel(v) for v in b[k]]) if isinstance(b[k], list) else np.ravel(b[k])
        assert np.array_equal(x, y), k


_DEDUP_SCRIPT = r'''
import os, re, sys
import numpy as np
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model

zs = (8, 40, 72)
prog = export_model(make_model(zs=zs, distance_transform="Agnesi", pair_repulsion=True))
out = {}
for tag, dedup in (("d0", "0"), ("d1", None)):
    if dedup is None:
        os.environ.pop("TM_PAIR_DEDUP", None)
    else:
        os.environ["TM_PAIR_DEDUP"] = dedup
    res = load(prog, device=sys.argv[2]).compute(sample_structures(zs=zs), forces=True, stress=True)
    for k in ("energy", "forces", "stress"):
        v = res[k]
        out[f"{tag}/{k}"] = np.concatenate([np.ravel(a) for a in v]) if isinstance(v, list) else np.ravel(v)
np.savez(sys.argv[1], **out)
'''

# CUDA: the conv forward ranks each receiver's edges by global spline-table row (TM_CONV_ORDER), and sharing a table
# changes those rows, so the sums run in another order; the K-form receivers' warp atomics (TM_RECV_WARP_ATOMIC) are
# run-to-run order outside deterministic mode. Bit identity therefore holds with the list order and
# TM_DETERMINISTIC=1; the defaults agree to rounding. TM_CONV_ORDER is read once per process: one subprocess each.
_DEDUP_CASES = [
    pytest.param("cpu", {}, True, id="cpu"),
    pytest.param("cuda", {"TM_CONV_ORDER": "0", "TM_DETERMINISTIC": "1"}, True, id="cuda-list-det",
                 marks=pytest.mark.cuda),
    pytest.param("cuda", {}, False, id="cuda", marks=pytest.mark.cuda),
]


@pytest.mark.parametrize("device, env, bitwise", _DEDUP_CASES)
def test_pairs_with_equal_radii_share_a_table(device, env, bitwise, tmp_path):
    """Zr and Hf have the same covalent radius (1.75 A): O-Zr/O-Hf and Zr-Zr/Zr-Hf/Hf-Hf share tables
    (TM_PAIR_DEDUP), 3 tables instead of 6, and the results are bit-identical (CUDA: with the list order and
    TM_DETERMINISTIC=1; to rounding with the defaults)."""
    _need(device)
    path = tmp_path / "dedup.npz"
    err = run_python(_DEDUP_SCRIPT, path, device, cwd=ROOT, timeout=900,
                     env=python_env({"TM_DEBUG": "1", **env}, remove=("TM_PAIR_DEDUP",))).stderr
    counts = [int(c) for c in re.findall(r"radial(?: \(device build\))?: (\d+) pair tables", err)]
    assert counts == [6, 3], counts
    out = dict(np.load(path))
    for k in ("energy", "forces", "stress"):
        x, y = out[f"d0/{k}"], out[f"d1/{k}"]
        if bitwise:
            assert np.array_equal(x, y), k
        else:  # fp64; the measured differences are below 1e-15 of the largest component
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-12 * np.abs(x).max(), err_msg=k)


# ---------------------------------------------------------------- one table in the transformed distance
XZ = (1, 6, 8, 16)  # covalent radii 0.31, 0.76, 0.66, 1.05: ten distinct radius sums


def _xstructs(zs=XZ):
    """sample_structures plus a molecule with every element, so every pair is present."""
    from ase import Atoms
    mol = Atoms(numbers=list(zs), positions=[[1.3 * i, 0.2 * (i % 2), 0.0] for i in range(len(zs))],
                cell=np.eye(3) * 30.0, pbc=False)
    return sample_structures(zs=zs) + [mol]


@pytest.fixture(scope="module", params=["Agnesi", "Soft"])
def xprogram(request):
    return export_model(make_model(zs=XZ, distance_transform=request.param, apply_cutoff=False))


def _flat(out, k):
    v = out[k]
    return np.concatenate([np.ravel(a) for a in v]) if isinstance(v, list) else np.ravel(v)


def _xrun(program, monkeypatch, env, precision="fp64", radial="spline", structures=None, num_threads=None,
          budget=None):
    for k in ("TM_XTABLE", "TM_PAIR_GRID", "TM_TABLE_HASH"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TM_DEBUG", "1")
    m = load(program, precision=precision, radial=radial, num_threads=num_threads, spline_mem_budget=budget)
    out = m.compute(structures or _xstructs(), forces=True, stress=True)
    return m, out


def _sweep_error(m, spline=True):
    """Largest radial error over every element pair and 1500 distances in [spline_rmin, r_max): value and 0.1 A x
    d/dr against the engine's float64 exact MLP, relative to each column's largest |R| (the tables' measure)."""
    rid = m.value_ids["R"]
    rs = list(np.linspace(0.4, m.r_max * (1 - 1e-9), 1500))
    got, ref = [], []
    for s in range(len(XZ)):
        for t in range(s, len(XZ)):
            got.append([np.reshape(a, (len(rs), -1)) for a in m.engine.debug_radial(rid, rs, s, t, spline)])
            ref.append([np.reshape(a, (len(rs), -1)) for a in m.engine.debug_radial(rid, rs, s, t, False)])
    colmax = np.max([np.abs(v).max(0) for v, _ in ref], axis=0)
    colmax = np.maximum(colmax, 1e-6 * colmax.max())
    worst = 0.0
    for (gv, gd), (rv, rd) in zip(got, ref):
        worst = max(worst, (np.abs(gv - rv) / colmax).max(), (0.1 * np.abs(gd - rd) / colmax).max())
    return worst


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_one_table_in_transformed_distance(xprogram, precision, monkeypatch, capfd):
    """apply_cutoff=False, no pair inputs, TM_XTABLE=1: one table in x for the ten pair transforms, at least 4x
    smaller than the per-pair tables, within the same tolerance of the exact radial MLP."""
    mx, x = _xrun(xprogram, monkeypatch, {"TM_XTABLE": "1"}, precision)
    report = mx.engine.memory_report()
    rows = {k: v for k, v in report.items() if k.startswith("radial ")}
    assert rows and all(k.endswith(" xtable") and v > 0 for k, v in rows.items())
    assert report["spline_tables"] == sum(rows.values())
    err = capfd.readouterr().err
    assert re.search(r"radial: 1 x-table for 10 pair transform", err), err[-2000:]
    mb_x = float(re.findall(r"radial: 1 x-table .* ([0-9.]+) MB", err)[-1])
    mp, pair = _xrun(xprogram, monkeypatch, {}, precision)
    err = capfd.readouterr().err
    assert "x-table" not in err  # under the budget the default keeps the per-pair tables
    mb_pair = _table_mb(err)
    assert mb_x < 0.25 * mb_pair, (mb_x, mb_pair)
    _, exact = _xrun(xprogram, monkeypatch, {}, precision, radial="exact")
    capfd.readouterr()
    n = np.array([len(a) for a in _xstructs()])
    tol_e, tol_f = (2e-6, 2e-5) if precision == "fp64" else (2e-5, 2e-4)
    for ref in (exact, pair):
        _close(x["energy"] / n, ref["energy"] / n, tol_e)
        _close(np.concatenate(x["forces"]), np.concatenate(ref["forces"]), tol_f)
    # the stored-table error sampled in x: at spline_tol in fp64, at the float rounding floor in fp32 as the per-pair
    # tables' (whose error the engine reports at their own sample points)
    assert mx.spline_error <= (1e-7 if precision == "fp64" else 1.5 * mp.spline_error), (mx.spline_error,
                                                                                        mp.spline_error)
    # the radial functions themselves, every pair at 1500 distances: no worse than the per-pair tables
    ex, ep = _sweep_error(mx), _sweep_error(mp)
    assert ex <= 1.1 * ep, (ex, ep)


def test_transformed_distance_table_replaces_the_exact_fallback(monkeypatch, capfd):
    """By default the x-table is built only when the per-pair tables exceed the memory budget, in place of the exact
    radial MLP; under the budget the default and TM_XTABLE=0 build the same per-pair tables bit for bit."""
    prog = export_model(make_model(zs=XZ, distance_transform="Agnesi", apply_cutoff=False))
    _xrun(prog, monkeypatch, {"TM_XTABLE": "1"})
    mb_x = float(re.findall(r"radial: 1 x-table .* ([0-9.]+) MB", capfd.readouterr().err)[-1])
    runs, hashes = [], []
    for env in ({}, {"TM_XTABLE": "0"}):
        runs.append(_xrun(prog, monkeypatch, dict(env, TM_TABLE_HASH="1"))[1])
        err = capfd.readouterr().err
        mb_pair = _table_mb(err)
        hashes.append(re.findall(r"TABLE_HASH (\w+) rows", err)[-1])
    assert hashes[0] == hashes[1]
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(_flat(runs[0], k), _flat(runs[1], k)), k
    budget = int(0.5 * (mb_x + mb_pair) * 1048576)
    m, out = _xrun(prog, monkeypatch, {}, budget=budget)
    assert "radial: 1 x-table" in capfd.readouterr().err
    assert not any("falling back to the exact radial MLP" in s for s in m.notices), m.notices
    assert any("one table in the transformed distance" in s for s in m.notices), m.notices
    _, exact = _xrun(prog, monkeypatch, {}, radial="exact")
    n = np.array([len(a) for a in _xstructs()])
    _close(out["energy"] / n, exact["energy"] / n, 2e-6)
    _close(np.concatenate(out["forces"]), np.concatenate(exact["forces"]), 2e-5)
    m, _ = _xrun(prog, monkeypatch, {"TM_XTABLE": "0"}, budget=budget)
    assert any("falling back to the exact radial MLP" in s for s in m.notices), m.notices
    m, _ = _xrun(prog, monkeypatch, {}, budget=int(0.5 * mb_x * 1048576))  # the x-table over the budget too
    assert any("falling back to the exact radial MLP" in s for s in m.notices), m.notices


def test_transformed_distance_table_rebuilds_for_new_elements(monkeypatch):
    """A graph that adds an element rebuilds the x-table over the new x range: the results are bit-identical to an
    engine that saw every element at once."""
    prog = export_model(make_model(zs=XZ, distance_transform="Agnesi", apply_cutoff=False))
    monkeypatch.delenv("TM_DEBUG", raising=False)
    monkeypatch.setenv("TM_XTABLE", "1")
    m = load(prog)
    m.compute(sample_structures(zs=XZ[:3]))
    a = m.compute(_xstructs())
    b = load(prog).compute(_xstructs())
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(_flat(a, k), _flat(b, k)), k


def test_transformed_distance_table_is_thread_count_independent(monkeypatch, capfd):
    prog = export_model(make_model(zs=XZ, distance_transform="Soft", apply_cutoff=False))
    hashes = []
    for threads in (1, 4):
        _xrun(prog, monkeypatch, {"TM_TABLE_HASH": "1", "TM_XTABLE": "1"}, num_threads=threads)
        hashes.append(re.findall(r"TABLE_HASH (\w+) rows \d+ tables 1 ", capfd.readouterr().err)[-1])
    assert hashes[0] == hashes[1], hashes


@pytest.mark.parametrize("kw", [dict(apply_cutoff=True),
                                dict(apply_cutoff=False, block="RealAgnosticResidualNonLinearInteractionBlock",
                                     first_block="RealAgnosticResidualNonLinearInteractionBlock")],
                         ids=["apply_cutoff", "pair_inputs"])
def test_transformed_distance_table_only_where_it_serves_every_pair(kw, monkeypatch, capfd):
    prog = export_model(make_model(zs=XZ, distance_transform="Agnesi", **kw))
    _xrun(prog, monkeypatch, {"TM_XTABLE": "1"})
    err = capfd.readouterr().err
    assert "x-table" not in err and "pair tables" in err, err[-2000:]

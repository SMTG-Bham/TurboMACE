"""Element-pair spline tables with per-pair grids (TM_PAIR_GRID, TM_GRID_STEPS, TM_PAIR_SEGS) and the ZBL
early return (TM_ZBL_SKIP), #23.

Per-pair grids choose the interval counts of every pair table separately (the Agnesi and Soft transforms
move each pair's rough short-range part to its own r0), so the tables are smaller for the same tolerance
and the results stay within the spline tolerance of the exact radial MLP. The ZBL early return leaves the
results bit-identical.
"""

import re

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import _core, load
from turbomace.export.mace_export import export_model

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
PRECISIONS = ["fp64", "fp32"]


def _need(device):
    if device == "cuda":
        import torch

        if not (_core.has_cuda and torch.cuda.is_available()):
            pytest.skip("needs CUDA build and device")


@pytest.fixture(scope="module", params=["agnesi_zbl", "soft_transform"])
def program(request):
    kw = {"agnesi_zbl": dict(distance_transform="Agnesi", pair_repulsion=True),
          "soft_transform": dict(distance_transform="Soft")}[request.param]
    return export_model(make_model(**kw))


def _run(program, device, precision, monkeypatch, env, budget=None, radial="spline"):
    for k in ("TM_PAIR_GRID", "TM_GRID_STEPS", "TM_PAIR_SEGS", "TM_ZBL_SKIP"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TM_DEBUG", "1")
    m = load(program, device=device, precision=precision, radial=radial, spline_mem_budget=budget)
    out = m.compute(sample_structures(), forces=True, stress=True)
    return m, out


def _close(x, ref, tol):
    """|x - ref| <= tol * max(1, |ref|) (the short-range test cell has forces of ~1000 eV/A)."""
    x, ref = np.asarray(x), np.asarray(ref)
    assert np.all(np.abs(x - ref) <= tol * np.maximum(1.0, np.abs(ref))), np.max(np.abs(x - ref))


def _table_mb(text):
    found = re.findall(r"radial: \d+ pair tables x .* ([0-9.]+) MB", text)
    assert found, text[-2000:]
    return float(found[-1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", PRECISIONS)
def test_pair_grids_are_smaller_and_accurate(program, device, precision, monkeypatch, capfd):
    _need(device)
    _, shared = _run(program, device, precision, monkeypatch, {"TM_PAIR_GRID": "0"})
    mb_shared = _table_mb(capfd.readouterr().err)
    _, pair = _run(program, device, precision, monkeypatch, {})
    err = capfd.readouterr().err
    mb_pair = _table_mb(err)
    assert "per-pair grids" in err
    assert mb_pair < 0.8 * mb_shared, (mb_pair, mb_shared)
    _, exact = _run(program, device, precision, monkeypatch, {}, radial="exact")
    capfd.readouterr()
    tol_e, tol_f = (2e-6, 2e-5) if precision == "fp64" else (2e-5, 2e-4)
    n = np.array([len(a) for a in sample_structures()])
    for ref in (exact, shared):
        _close(pair["energy"] / n, ref["energy"] / n, tol_e)
        _close(np.concatenate(pair["forces"]), np.concatenate(ref["forces"]), tol_f)


@pytest.mark.parametrize("device", DEVICES)
def test_pair_grids_fit_a_budget_the_shared_grid_does_not(program, device, monkeypatch, capfd):
    _need(device)
    _run(program, device, "fp64", monkeypatch, {"TM_PAIR_GRID": "0"}, budget=1 << 34)
    mb_shared = _table_mb(capfd.readouterr().err)
    _run(program, device, "fp64", monkeypatch, {}, budget=1 << 34)
    mb_pair = _table_mb(capfd.readouterr().err)
    budget = int(0.5 * (mb_shared + mb_pair) * 1048576)
    m, _ = _run(program, device, "fp64", monkeypatch, {}, budget=budget)
    assert not any("falling back to the exact radial MLP" in s for s in m.notices), m.notices
    m, _ = _run(program, device, "fp64", monkeypatch, {"TM_PAIR_GRID": "0"}, budget=budget)
    assert any("falling back to the exact radial MLP" in s for s in m.notices), m.notices


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("segs", ["32", "64"])
def test_pair_grid_segment_counts_agree(program, device, segs, monkeypatch, capfd):
    _need(device)
    _, a = _run(program, device, "fp64", monkeypatch, {"TM_PAIR_SEGS": segs, "TM_GRID_STEPS": "0"})
    _, b = _run(program, device, "fp64", monkeypatch, {})
    capfd.readouterr()
    n = np.array([len(x) for x in sample_structures()])
    _close(a["energy"] / n, b["energy"] / n, 2e-6)
    _close(np.concatenate(a["forces"]), np.concatenate(b["forces"]), 2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", PRECISIONS)
def test_zbl_skip_is_bit_identical(device, precision, monkeypatch):
    _need(device)
    prog = export_model(make_model(distance_transform="Agnesi", pair_repulsion=True))
    _, a = _run(prog, device, precision, monkeypatch, {"TM_ZBL_SKIP": "0"})
    _, b = _run(prog, device, precision, monkeypatch, {})
    for k in ("energy", "forces", "stress"):
        x = np.concatenate([np.ravel(v) for v in a[k]]) if isinstance(a[k], list) else np.ravel(a[k])
        y = np.concatenate([np.ravel(v) for v in b[k]]) if isinstance(b[k], list) else np.ravel(b[k])
        assert np.array_equal(x, y), k


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("transform", ["Agnesi", "Soft"])
def test_pairs_with_equal_radii_share_a_table(device, precision, transform, monkeypatch, capfd):
    """Zr and Hf have the same covalent radius (1.75 A): O-Zr/O-Hf and Zr-Zr/Zr-Hf/Hf-Hf share tables
    (TM_PAIR_DEDUP), 3 tables instead of 6, and the results are bit-identical."""
    _need(device)
    zs = (8, 40, 72)
    prog = export_model(make_model(zs=zs, distance_transform=transform, pair_repulsion=True))
    outs, counts = [], []
    for env in ({"TM_PAIR_DEDUP": "0"}, {}):
        monkeypatch.delenv("TM_PAIR_DEDUP", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("TM_DEBUG", "1")
        m = load(prog, device=device, precision=precision)
        outs.append(m.compute(sample_structures(zs=zs), forces=True, stress=True))
        found = re.findall(r"radial: (\d+) pair tables", capfd.readouterr().err)
        assert found
        counts.append(int(found[-1]))
    assert counts == [6, 3], counts
    for k in ("energy", "forces", "stress"):
        x = np.concatenate([np.ravel(v) for v in outs[0][k]]) if isinstance(outs[0][k], list) else np.ravel(outs[0][k])
        y = np.concatenate([np.ravel(v) for v in outs[1][k]]) if isinstance(outs[1][k], list) else np.ravel(outs[1][k])
        assert np.array_equal(x, y), k

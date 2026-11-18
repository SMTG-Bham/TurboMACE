"""One launch per linear layer on Metal (#391, ``TM_METAL_LIN_FUSED``): the linear and element-linear layers as one
``k_lin_fused`` dispatch per layer and pass (every irreps block, element range and path) against the per-block GEMMs
(``TM_METAL_LIN_FUSED=0``), on every synthetic architecture and on a larger mixed-element graph whose blocks span
several partial tiles. The switch is read at every call, so one engine runs both paths; sums are reassociated, so the
comparison is at float32 rounding level."""

import dataclasses

import numpy as np
import pytest
from ase.build import bulk

from support.model_cases import VARIANTS, engine_on_oracle_graph
from turbomace import _core, load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device")]

KEYS = ("energy", "forces", "stress")


def _with(monkeypatch, mode, fn):
    """mode "0" / "1" (TM_METAL_LIN_FUSED), optionally with a forced tile height ("1t64": TM_METAL_LIN_TILE=64)."""
    fused, _, tile = mode.partition("t")
    monkeypatch.setenv("TM_METAL_LIN_FUSED", fused)
    if tile:
        monkeypatch.setenv("TM_METAL_LIN_TILE", tile)
    try:
        return fn()
    finally:
        monkeypatch.delenv("TM_METAL_LIN_FUSED", raising=False)
        monkeypatch.delenv("TM_METAL_LIN_TILE", raising=False)


def _close(a, b, tol=1e-5):
    for k in a:
        if a[k] is None or np.size(a[k]) == 0:
            continue
        x, y = np.asarray(a[k], dtype=np.float64), np.asarray(b[k], dtype=np.float64)
        err = np.abs(x - y).max() / max(1.0, np.abs(x).max())
        assert err < tol, (k, err)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_lin_fused_matches_unfused(name, variant_cases, monkeypatch):
    for prog, o in variant_cases(name):
        tm = load(prog, device="metal", precision="fp32")
        off = _with(monkeypatch, "0", lambda: engine_on_oracle_graph(tm, o))
        on = _with(monkeypatch, "1", lambda: engine_on_oracle_graph(tm, o))
        dflt = engine_on_oracle_graph(tm, o)
        _close({k: off[k] for k in KEYS}, {k: on[k] for k in KEYS})
        for k in KEYS:  # the default takes the fused path at these sizes
            np.testing.assert_array_equal(on[k], dflt[k], err_msg=k)


def _atoms(rep, seed):
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=3.57, cubic=True).repeat((rep, rep, rep))
    at.positions += rng.normal(scale=0.05, size=at.positions.shape)
    z = at.numbers.copy()
    z[::3] = 8
    z[1::4] = 1
    at.numbers = z
    return at


@pytest.mark.parametrize("variant", [{}, dict(hidden="8x0e+8x1o+8x2e", max_ell=2),
                                     dict(correlation=4, hidden="8x0e+8x1o", max_ell=2)])
def test_lin_fused_larger_graphs(variant, monkeypatch):
    """216 and 64 atoms of three elements in uneven counts (element ranges that are not multiples of the tile), the
    graph changing between calls so the launch tables are rebuilt; energy, forces and virial; both tile heights."""
    from support.helpers import make_model

    prog = export_model(make_model(r_max=4.5, **variant))
    tm = load(prog, device="metal", precision="fp32")
    for rep, seed in ((3, 0), (2, 1), (3, 2)):
        graph, _, _ = build_graph([_atoms(rep, seed)], tm.r_max, tm.species_of)
        graph.version = next_graph_version()
        for step in range(2):
            g = dataclasses.replace(graph, positions=graph.positions + 0.01 * step)
            res = {}
            for mode in ("0", "1t32", "1t64", "0", "1t32", "1t64"):
                r = _with(monkeypatch, mode, lambda: tm.compute_graph(g, forces=True, virial=True))
                r = {k: np.array(v, copy=True) for k, v in r.items()}
                if mode in res:  # repeats are bitwise identical
                    for k in r:
                        np.testing.assert_array_equal(res[mode][k], r[k], err_msg=k)
                res[mode] = r
            for fused in ("1t32", "1t64"):  # both tile heights of k_lin_fused
                _close(res["0"], res[fused])
                # the fused path ran (it reassociates the sums: the forces are not bitwise those of the GEMMs)
                assert not np.array_equal(res["0"]["forces"], res[fused]["forces"])

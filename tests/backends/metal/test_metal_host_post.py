"""Float64 host post-processing of the Metal engine (``TM_METAL_HOST_POST``): dE/dvec four edges at a time with
the model's lmax a constant, the forces and the virial chunks in parallel, against the scalar loops
(``TM_METAL_HOST_POST=0``). Same float64 operations in the same order per edge, atom and chunk, so energies, forces
and dE/dstrain are bitwise the same: on every synthetic architecture, on larger multi-system graphs (parallel loops,
several virial chunks, a system boundary inside a chunk, an edge count that is not a multiple of four, lmax 1-4 so
the specialised and the generic branch run) and on polar models (harmonics in the yzx frame, host polar terms)."""

from copy import deepcopy
from functools import cache

import numpy as np
import pytest
from ase.build import bulk

from support.model_cases import VARIANTS, engine_on_oracle_graph
from support.devices import requires_metal
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.metal,
              requires_metal]

KEYS = ("energy", "forces", "dE_dstrain")


def _both(monkeypatch, fn):
    """(scalar loops, default) results of fn()."""
    monkeypatch.setenv("TM_METAL_HOST_POST", "0")
    try:
        old = fn()
    finally:
        monkeypatch.delenv("TM_METAL_HOST_POST", raising=False)
    return old, fn()


def _equal(old, new, keys=KEYS):
    for k in keys:
        np.testing.assert_array_equal(np.asarray(new[k]), np.asarray(old[k]), err_msg=k)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_host_post_matches_scalar(name, variant_cases, monkeypatch):
    for prog, o in variant_cases(name):
        tm = load(prog, device="metal", precision="fp32")
        _equal(*_both(monkeypatch, lambda: engine_on_oracle_graph(tm, o)))


def _atoms(rep, seed, a=3.57):
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=a, cubic=True).repeat((rep, rep, rep))
    at.positions += rng.normal(scale=0.08, size=at.positions.shape)
    z = at.numbers.copy()
    z[::3] = 8
    z[1::4] = 1
    at.numbers = z
    return at


@cache
def _host_program(max_ell):
    from support.helpers import make_model

    return export_model(make_model(r_max=4.5, hidden="8x0e+8x1o", max_ell=max_ell,
                                   correlation=2 if max_ell > 3 else 3))


@pytest.mark.parametrize("max_ell,frame", [(1, "xyz"), (2, "xyz"), (3, "xyz"), (4, "xyz"), (3, "yzx"), (4, "yzx")])
def test_host_post_larger_graphs(max_ell, frame, monkeypatch):
    """Three systems in one graph (216, 64 and 213 atoms; > 8192 edges, so every loop runs in parallel and the virial
    has several chunks with system boundaries inside them), then a single system; the edge count of the batch is not
    a multiple of four. "yzx": the harmonics in the PolarMACE frame (forced on a plain model; both paths alike)."""
    prog = deepcopy(_host_program(max_ell))
    prog.meta["sh_frame"] = frame
    tm = load(prog, device="metal", precision="fp32")
    small = _atoms(3, 5, a=3.62)
    del small[[0, 7, 11]]
    for atoms in ([_atoms(3, 0), _atoms(2, 1), small], [_atoms(3, 2)]):
        graph, _, _ = build_graph(atoms, tm.r_max, tm.species_of)
        graph.version = next_graph_version()
        if len(atoms) > 1:
            assert graph.sender.size > 8192 and graph.sender.size % 4 != 0, graph.sender.size
        old, new = _both(monkeypatch, lambda: tm.compute_graph(graph))
        _equal(old, new)
        assert np.abs(new["forces"]).max() > 0 and np.abs(new["dE_dstrain"]).max() > 0


def test_host_post_polar(monkeypatch):
    """Polar models: spherical harmonics in the (y, z, x) frame and float64 long-range terms added on the host."""
    pytest.importorskip("torch")
    from support.polar_cases import CONFIGS, structures, with_inputs

    try:
        from turbomace._testing import make_polar_model

        model = make_polar_model(**CONFIGS["dipoles"])
    except ImportError as exc:  # mace-torch's PolarMACE (graph_longrange) missing
        pytest.skip(str(exc))
    prog = export_model(model)
    assert prog.meta.get("sh_frame") == "yzx"
    met = load(prog, device="metal", precision="fp32")
    ats = with_inputs(structures())
    old, new = _both(monkeypatch, lambda: met.compute(ats))
    _equal(old, new, ("energy", "forces", "stress", "charges", "dipoles"))


@pytest.mark.parametrize("bad", ["nan_shift", "coincident", "two"])
def test_host_post_parallel_validation(bad, monkeypatch):
    """The geometry checks of a graph above 4096 edges run in parallel and raise the serial check's error: the first
    invalid edge in edge order (here past the first chunks; "two": two invalid edges in different chunks)."""
    tm = load(deepcopy(_host_program(3)), device="metal", precision="fp32")
    graph, _, _ = build_graph([_atoms(3, 0), _atoms(3, 1)], tm.r_max, tm.species_of)
    ne = graph.sender.size
    assert ne > 8192
    rng = np.random.default_rng(0)
    for e in sorted(rng.choice(np.arange(ne // 2, ne), size=2 if bad == "two" else 1, replace=False)):
        if bad == "nan_shift":
            graph.shifts[e, 1] = np.nan
        else:  # receiver on top of the sender's image
            graph.shifts[e] = graph.positions[graph.sender[e]] - graph.positions[graph.receiver[e]]
    msgs = []
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_METAL_HOST_POST", mode)
        graph.version = next_graph_version()
        with pytest.raises(RuntimeError) as exc:
            tm.compute_graph(graph)
        msgs.append(str(exc.value))
    monkeypatch.delenv("TM_METAL_HOST_POST")
    assert msgs[0] == msgs[1] and msgs[1].startswith("Metal backend: geometry:") and "edge" in msgs[1], msgs

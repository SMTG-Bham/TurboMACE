"""Element-pair radial functions on Metal: per-pair spline grids (as the CPU and CUDA engines; TM_PAIR_GRID=0
keeps one grid shared by every pair) and the first attention layer exported as an element-pair radial (TM_ATT_PAIR,
the exporter's default for every backend)."""

import numpy as np
import pytest

from support.devices import requires_metal
from support.helpers import sample_structures
from support.model_cases import variant_export, variant_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal, requires_metal]

_KEYS = ("energy", "forces", "dE_dstrain")


def _close(a, b, rel, keys=_KEYS):
    for k in keys:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(np.asarray(a[k]) - np.asarray(b[k])).max() <= rel * scale, (k, np.abs(a[k] - b[k]).max())


def _resident(tm, g):
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    r = tm.compute_torch(positions=t(g.positions, torch.float32), species=t(g.species, torch.int32),
                         system=t(g.system, torch.int32), sender=t(g.sender, torch.int32),
                         receiver=t(g.receiver, torch.int32), shifts=t(g.shifts, torch.float32),
                         n_systems=g.n_systems, version=-1)
    return {k: r[k].cpu().double().numpy() for k in ("energy", "forces")}


@pytest.mark.parametrize("name", ["agnesi_zbl", "soft_transform", "nonlinear"])
def test_metal_per_pair_grids(name, monkeypatch, capfd):
    """Models with several pair tables (distance transforms, element-pair inputs) get per-pair grids: smaller tables,
    and the host and resident (GPU locate) paths agree with the fp64 exact radial and with the shared grid to fp32
    rounding."""
    prog = variant_export(name)
    ref = load(prog, device="cpu", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), ref.r_max, ref.species_of)
    r0 = ref.compute_graph(g)
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    tm = load(prog, device="metal", precision="fp32")
    a = tm.compute_graph(g)
    err = capfd.readouterr().err
    assert "per-pair grids" in err
    monkeypatch.setenv("TM_PAIR_GRID", "0")
    shared = load(prog, device="metal", precision="fp32")
    b = shared.compute_graph(g)
    assert "per-pair grids" not in capfd.readouterr().err
    monkeypatch.delenv("TM_DEBUG")
    for r in (a, b):
        _close(r, r0, 5e-6)
    _close(a, b, 5e-6)
    if torch.backends.mps.is_available():
        _close(_resident(tm, g), r0, 5e-6, ("energy", "forces"))
        _close(_resident(tm, g), a, 5e-6, ("energy", "forces"))


@pytest.mark.parametrize("jit", ["1", "0"])
@pytest.mark.parametrize("name", ["plain_mace", "agnesi_zbl", "nonlinear"])
def test_metal_quintic_tables(name, jit, monkeypatch):
    """The quintic tables and the cubic ones (TM_METAL_QUINTIC=0) agree with the fp64 exact radial to fp32 rounding, on
    the specialised and the generic kernels, the host and the resident (GPU locate) paths; the quintic ones are
    smaller."""
    prog = variant_export(name)
    ref = load(prog, device="cpu", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), ref.r_max, ref.species_of)
    r0 = ref.compute_graph(g)
    monkeypatch.setenv("TM_JIT", jit)
    size = {}
    for quintic in ("1", "0"):
        monkeypatch.setenv("TM_METAL_QUINTIC", quintic)
        tm = load(prog, device="metal", precision="fp32")
        r = tm.compute_graph(g)
        assert 0 < tm.spline_error < 1.5 * tm.spline_tol  # float32 coefficient rounding included
        size[quintic] = tm.engine.memory_report()["spline_tables"]
        _close(r, r0, 5e-6)
        if torch.backends.mps.is_available():
            _close(_resident(tm, g), r0, 5e-6, ("energy", "forces"))
    assert size["1"] < size["0"]


@pytest.mark.filterwarnings("ignore:the .* spline table")
@pytest.mark.parametrize("name", ["plain_mace", "agnesi_zbl"])
def test_metal_quintic_tables_replace_cubic_over_budget(name, monkeypatch):
    """By default the tables are cubic when they fit the memory budget, else quintic, else the radial is exact: at any
    budget the results are those of the first forced choice that fits, bit for bit."""
    prog = variant_export(name)

    def run(budget, force=None, radial="spline"):
        if force is None:
            monkeypatch.delenv("TM_METAL_QUINTIC", raising=False)
        else:
            monkeypatch.setenv("TM_METAL_QUINTIC", force)
        tm = load(prog, device="metal", precision="fp32", radial=radial, spline_mem_budget=budget)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        return tm.compute_graph(g), tm.engine.memory_report()["spline_tables"]

    def same(a, b):
        return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in _KEYS)

    big = 1 << 30
    cubic, cubic_size = run(big, "0")
    quintic, quintic_size = run(big, "1")
    exact, _ = run(big, radial="exact")
    assert not same(cubic, quintic) and not same(cubic, exact) and not same(quintic, exact)

    def smallest(force, size):  # the smallest budget the forced tables fit
        lo, hi = 0, 2 * size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if run(mid, force)[1] else (mid, hi)
        return hi

    need_cubic, need_quintic = smallest("0", cubic_size), smallest("1", quintic_size)
    # The first budget that works is the live float32 allocation, with no spare capacity or host copy.
    assert 0 < need_quintic == quintic_size < need_cubic == cubic_size
    assert same(run(0)[0], exact)
    assert same(run(need_cubic - 1, "0")[0], exact)
    assert same(run(need_quintic - 1, "1")[0], exact)
    assert same(run(big, "1", radial="exact")[0], exact)
    for budget, want in ((need_cubic, cubic), (need_cubic - 1, quintic), (need_quintic, quintic),
                         (need_quintic - 1, exact)):
        assert same(run(budget)[0], want), (budget, need_cubic, need_quintic)


def test_metal_quintic_tables_new_element(monkeypatch):
    """An engine whose cubic tables stop fitting when an element is added changes to quintic ones, and back when the
    budget is raised: the same results as engines prepared for all the elements at once."""
    monkeypatch.delenv("TM_METAL_QUINTIC", raising=False)
    prog = variant_export("agnesi_zbl")
    structures = sample_structures()
    zs = sorted(set(int(z) for s in structures for z in s.numbers))
    sub = [s.copy() for s in structures]
    for s in sub:  # without the last element
        s.numbers = np.where(s.numbers == zs[-1], zs[0], s.numbers)

    def fresh(frames, budget):
        tm = load(prog, device="metal", precision="fp32", spline_mem_budget=budget)
        return tm, build_graph(frames, tm.r_max, tm.species_of)[0]

    big = 1 << 30
    size = {}
    for key, frames in (("sub", sub), ("all", structures)):
        tm, g = fresh(frames, big)
        size[key] = (tm.compute_graph(g), tm.engine.memory_report()["spline_tables"])[1]
    assert size["sub"] < size["all"]
    budget = (size["sub"] + size["all"]) // 2
    tm, gs = fresh(sub, budget)
    tm.compute_graph(gs)
    assert tm.engine.memory_report()["spline_tables"] == size["sub"]  # cubic
    ref, g = fresh(structures, budget)
    want = ref.compute_graph(g)
    assert 0 < ref.engine.memory_report()["spline_tables"] < size["sub"]  # quintic
    cubic = fresh(structures, big)[0].compute_graph(g)
    same = lambda a, b: all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in _KEYS)  # noqa: E731
    assert not same(want, cubic)
    for _ in range(2):
        assert same(tm.compute_graph(g), want)
        rep = tm.engine.memory_report()
        assert rep["spline_tables"] == ref.engine.memory_report()["spline_tables"]
        assert rep["spline_tables_peak"] == size["sub"] + rep["spline_tables"]
        assert any(k.endswith(" quintic") for k in rep)
    tm.engine.release_workspace()
    assert tm.engine.memory_report()["spline_tables"] == rep["spline_tables"]
    _close(tm.compute_graph(gs), fresh(sub, big)[0].compute_graph(gs), 5e-6)  # the larger set stays prepared
    tm.engine.set_options(True, tm.spline_tol, big)
    assert same(tm.compute_graph(g), cubic)


def test_metal_per_pair_grids_new_element():
    """A graph with a new element extends the prepared tables (the pairs already built are kept): the same results as
    an engine prepared for all elements at once."""
    prog = variant_export("agnesi_zbl")
    structures = sample_structures()
    tm = load(prog, device="metal", precision="fp32")
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    zs = sorted(set(int(z) for s in structures for z in s.numbers))
    assert len(zs) >= 3
    sub = [s.copy() for s in structures]
    for s in sub:  # without the last element
        z = s.numbers.copy()
        z[z == zs[-1]] = zs[0]
        s.numbers = z
    gs, _, _ = build_graph(sub, tm.r_max, tm.species_of)
    tm.compute_graph(gs)  # tables for a subset of the elements first
    old = tm.engine.memory_report()
    assert 0 < old["spline_tables"] == old["spline_tables_peak"]
    a = tm.compute_graph(g)
    fresh = load(prog, device="metal", precision="fp32")
    b = fresh.compute_graph(g)
    _close(a, b, 1e-6)
    new = tm.engine.memory_report()
    assert new["spline_tables"] == fresh.engine.memory_report()["spline_tables"] > old["spline_tables"]
    assert new["spline_tables_peak"] == old["spline_tables"] + new["spline_tables"]


@pytest.mark.parametrize("name", ["att", "att_mixed"])
def test_metal_att_first_layer_pair_radial(name, monkeypatch):
    """The first attention layer as an element-pair radial (the default export) and as a per-edge edge_mlp
    (TM_ATT_PAIR=0) agree on Metal, and both with the fp64 CPU engine on the edge_mlp export, to fp32 rounding."""
    monkeypatch.setenv("TM_ATT_PAIR", "0")
    prog_mlp = export_model(variant_model(name))
    monkeypatch.setenv("TM_ATT_PAIR", "1")
    prog_pair = export_model(variant_model(name))
    kinds = [op.op for op in prog_pair.ops]
    assert "radial" in kinds and kinds.count("edge_mlp") == 1
    ref = load(prog_mlp, device="cpu", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), ref.r_max, ref.species_of)
    r0 = ref.compute_graph(g)
    a = load(prog_pair, device="metal", precision="fp32").compute_graph(g)
    b = load(prog_mlp, device="metal", precision="fp32").compute_graph(g)
    _close(a, r0, 2e-5)
    _close(b, r0, 2e-5)
    _close(a, b, 2e-5)


@pytest.mark.filterwarnings("ignore:the .* spline table")
def test_metal_element_growth_exhausts_quintic_budget(monkeypatch):
    """Grow without changing options, release the exact workspace and then restore both table types."""
    prog = variant_export("agnesi_zbl")
    frames = sample_structures()
    subset = [a.copy() for a in frames]
    for a in subset:
        a.numbers[a.numbers == 8] = 1

    def new(budget, radial="spline"):
        return load(prog, device="metal", precision="fp32", radial=radial, spline_mem_budget=budget)

    def same(actual, reference):
        for key in _KEYS:
            np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)

    ref = load(prog, device="cpu", precision="fp64", radial="exact")
    small, large = [build_graph(cells, ref.r_max, ref.species_of)[0] for cells in (subset, frames)]
    truth = ref.compute_graph(large)
    exact = new(0, "exact").compute_graph(large)
    sizes, expected = {}, {}
    for mode, force, graph in (("subset", "1", small), ("quintic", "1", large), ("cubic", "0", large)):
        monkeypatch.setenv("TM_METAL_QUINTIC", force)
        tm = new(1 << 30)
        expected[mode] = tm.compute_graph(graph)
        sizes[mode] = tm.engine.memory_report()["spline_tables"]
    assert 0 < sizes["subset"] < sizes["quintic"] < sizes["cubic"]

    # The subset fits exactly. Keep both the budget and the automatic policy fixed during growth.
    monkeypatch.delenv("TM_METAL_QUINTIC")
    tm = new(sizes["subset"])
    same(tm.compute_graph(small), expected["subset"])
    old = tm.engine.memory_report()
    assert old["spline_tables"] == old["spline_tables_peak"] == sizes["subset"]
    assert any(key.endswith(" quintic") for key in old)
    grown = tm.compute_graph(large)
    same(grown, exact)
    _close(grown, truth, 5e-6)
    fallback = tm.engine.memory_report()
    assert fallback["spline_tables_peak"] == sizes["subset"] and fallback["spline_tables"] == 0
    assert any(key.endswith(" exact") for key in fallback)
    width = sum(op.attrs["n_out"] for op in prog.ops if op.op == "radial")
    assert width and fallback["op_workspaces"] >= 16 * width * len(large.sender)
    tm.engine.release_workspace()
    released = tm.engine.memory_report()
    assert released["op_workspaces"] == released["spline_tables"] == 0
    same(tm.compute_graph(large), exact)

    previous = 0
    for mode in ("quintic", "cubic"):
        tm.engine.set_options(True, tm.spline_tol, sizes[mode])
        result = tm.compute_graph(large)
        same(result, expected[mode])
        _close(result, truth, 5e-6)
        current = tm.engine.memory_report()
        assert current["spline_tables"] == sizes[mode]
        assert current["spline_tables_peak"] == previous + sizes[mode]
        tm.engine.release_workspace()
        assert tm.engine.memory_report()["spline_tables"] == sizes[mode]
        same(tm.compute_graph(large), result)
        previous = sizes[mode]

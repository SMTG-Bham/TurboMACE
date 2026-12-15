"""Per-edge dE/dH rows for the conv sender pass (TM_CONV_GHBUF, W3).

The NVRTC receiver pass writes each edge's contribution to dE/dH[sender] into an edge-sized buffer and the sender
pass sums those rows per sender in the sender-list order, instead of re-evaluating the weights and harmonics and
gathering dE/dout per edge. Only the summation order changes (per edge over the paths first, then over the
edges), so results must agree with the sender kernels (TM_CONV_GHBUF=0) to rounding in both precisions, for
spline and materialised weights (attention block, exact radial MLP), with CUDA-graph replay, with the sender
pass in receiver blocks and per tile (one tile's rows), and be deterministic. Checkpointed calls never use it.
The switch is read when the engine is made.
"""

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

NAMES = [("residual", ""), ("att", ""), ("residual", "exact")]


def _setup():
    import os

    if os.environ.get("TM_JIT") == "0":  # the rows come from the NVRTC receiver kernel only
        pytest.skip("TM_CONV_GHBUF needs the NVRTC kernels")

    pytest.importorskip("torch")

    skip_unless_cuda()


def _load(name, radial, precision, mode, monkeypatch):
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_CONV_GHBUF", mode)
    kw = dict(radial="exact") if radial else {}
    tm = load(export_model(make_model(**dict(VARIANTS[name]))), device="cuda", precision=precision, **kw)
    monkeypatch.delenv("TM_CONV_GHBUF")
    return tm


def _close(a, b, precision, what):
    rtol = 1e-11 if precision == "fp64" else 2e-5
    for k in b:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (what, k, float(np.abs(a[k] - b[k]).max()))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ghbuf_matches_sender_kernels(precision, monkeypatch):
    _setup()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    for name, radial in NAMES:
        off = _load(name, radial, precision, "0", monkeypatch)
        g, _, _ = build_graph(sample_structures(), off.r_max, off.species_of)
        ref = off.compute_graph(g, node_energy=True)
        assert off.engine.memory_report()["conv_gh_edge"] == 0
        tm = _load(name, radial, precision, "auto", monkeypatch)
        out = tm.compute_graph(g, node_energy=True)
        again = tm.compute_graph(g, node_energy=True)
        rep = tm.engine.memory_report()  # small graph: always fits; in fp64 the fixed-point pass instead (#766)
        assert rep["conv_gh_edge"] > 0 or (precision == "fp64" and rep["conv_gx"] > 0), name
        for k in ref:
            assert np.array_equal(out[k], again[k]), (name, k)
        _close(out, ref, precision, (name, radial))
        # the sender pass in receiver blocks sums the same rows over the chunks' sender lists
        tm.engine.sender_chunk_rows = 7
        _close(tm.compute_graph(g, node_energy=True), ref, precision, (name, radial, "chunks"))


@pytest.mark.parametrize("precision", ["fp64"])
def test_ghbuf_graph_replay_and_fallback(precision, monkeypatch):
    _setup()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_GRAPH", "1")
    off = _load("residual", "", precision, "0", monkeypatch)
    tm = _load("residual", "", precision, "1", monkeypatch)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    ref = off.compute_graph(g, node_energy=True)
    outs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # captured, then replayed
    for out in outs:
        _close(out, ref, precision, "replay")
        for k in ref:
            assert np.array_equal(out[k], outs[0][k]), k
    # tiled calls hold one tile's rows (the largest tile's edges), summed per tile into dE/dH
    tm.engine.tile_rows = 7
    tiled = tm.compute_graph(g, node_energy=True)
    again = tm.compute_graph(g, node_energy=True)
    assert tm.engine.memory_report()["conv_gh_edge"] > 0
    off.engine.tile_rows = 7
    ref_t = off.compute_graph(g, node_energy=True)
    _close(tiled, ref_t, precision, "tiled")
    for k in ref_t:
        assert np.array_equal(tiled[k], again[k]), k
    tm.engine.keep_tiles = 1  # keeping instead of replaying stays bit-identical with the buffer too
    kept = tm.compute_graph(g, node_energy=True)
    for k in ref_t:
        assert np.array_equal(kept[k], tiled[k]), k
    tm.engine.keep_tiles = -1
    tm.engine.tile_rows = 0
    # checkpointed calls run the sender kernels and give back the buffer
    tm.engine.checkpointing = True
    _close(tm.compute_graph(g, node_energy=True), ref, precision, "checkpoint")
    assert tm.engine.memory_report()["conv_gh_edge"] == 0
    tm.engine.checkpointing = False
    _close(tm.compute_graph(g, node_energy=True), ref, precision, "back on")
    assert tm.engine.memory_report()["conv_gh_edge"] > 0


@pytest.mark.parametrize("precision", ["fp32"])
def test_ghbuf_choice_stable_across_calls(precision, monkeypatch, capfd):
    """The chooser must count sender lists retained from the previous call.

    Without that credit the second call on a near-full device lost 1-2 GiB
    of available room and dropped the buffer. Other processes can allocate
    memory on the same GPU between calls, so compare only the engine's
    contribution to the estimate.
    """
    import re

    _setup()
    from ase.build import bulk

    pytest.importorskip("torch")
    tm = _load("residual", "", precision, "auto", monkeypatch)
    rng = np.random.default_rng(0)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (16, 16, 16)
    at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
    at.rattle(0.05, seed=1)
    # Warm both paths so the engine has already allocated its workspaces.
    e = tm.engine
    for rows in (4096, 0):
        e.sender_chunk_rows = rows
        tm.compute(at, forces=True, max_atoms=len(at))
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    credits = []
    for rows in (4096, 8192, 4096, 0):  # block lists: none held, built, rebuilt over the held ones, dropped
        # The chooser runs before this call rebuilds or drops the lists.
        previous_lists = e.memory_report()["tile_lists"]
        e.sender_chunk_rows = rows
        at.positions += 1e-3 * rng.normal(size=at.positions.shape)  # a new neighbour list every call
        tm.compute(at, forces=True, max_atoms=len(at))
        rep = e.memory_report()
        assert rep["conv_gh_edge"] > 0, rows
        # Use the free-memory sample from the choice itself. A later
        # cudaMemGetInfo would also see allocations made after the choice.
        samples = re.findall(r"room\[ghbuf\]: free ([0-9.]+) \+", capfd.readouterr().err)
        assert len(samples) == 1, (rows, samples)
        free = round(float(samples[0]) * (1 << 30))
        credits.append((rep["conv_gh_room"] - free, previous_lists))
    base, initial_lists = credits[0]
    assert initial_lists == 0
    for held, lists in credits[1:]:
        # TM_DEBUG rounds free memory to 0.001 GiB. Even two rounding
        # errors are smaller than a quarter of one list allocation.
        assert lists > 6 << 20
        assert abs(held - base - lists) <= lists // 4, credits
    assert rep["tile_lists"] == 0
    e.sender_chunk_rows = 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ghbuf_tile_receiver_blocks(precision, monkeypatch):
    """Inside a tile the buffer holds one block of receivers at a time (TM_CONV_GHBUF_SUB forces the block rows; the
    planner picks them when a whole tile's rows do not fit): per-block sender lists built from the tile's own list,
    each block's receiver pass followed by its sums. Same values as the sender kernels to rounding, deterministic,
    bit-identical whether the layers are kept or replayed, and equal to rounding with lazily built tile lists."""
    _setup()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    for name, radial in (("three_layers", ""), ("att", "")):
        off = _load(name, radial, precision, "0", monkeypatch)
        tm = _load(name, radial, precision, "1", monkeypatch)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        off.engine.tile_rows = 8
        tm.engine.tile_rows = 8
        ref = off.compute_graph(g, node_energy=True)
        whole = tm.compute_graph(g, node_energy=True)  # a tile's rows at once
        for sub in ("3",):  # 3 does not divide the tile rows: blocks from each tile's first row
            monkeypatch.setenv("TM_CONV_GHBUF_SUB", sub)
            out = tm.compute_graph(g, node_energy=True)
            assert tm.engine.memory_report()["conv_gh_sub"] > 0, (name, sub)
            _close(out, ref, precision, (name, sub, "sender kernels"))
            _close(out, whole, precision, (name, sub, "whole tiles"))
            again = tm.compute_graph(g, node_energy=True)
            for k in out:
                assert np.array_equal(out[k], again[k]), (name, sub, k)
            tm.engine.lazy_tile_lists = 1
            lazy = tm.compute_graph(g, node_energy=True)
            tm.engine.lazy_tile_lists = -1
            tm.engine.keep_tiles = 1
            kept = tm.compute_graph(g, node_energy=True)
            tm.engine.keep_tiles = -1
            _close(lazy, out, precision, (name, sub, "lazy"))  # (lazy lists also sum the virial per system: rounding)
            for k in out:
                assert np.array_equal(out[k], kept[k]), (name, sub, "keep", k)
            monkeypatch.delenv("TM_CONV_GHBUF_SUB")
        tm.engine.tile_rows = 0
        tm.compute_graph(g, node_energy=True)
        assert tm.engine.memory_report()["conv_gh_sub"] == 0  # untiled: the scratch is given back


@pytest.mark.parametrize("precision", ["fp64"])
def test_ghbuf_engine_property(precision, monkeypatch):
    """`engine.conv_ghbuf` (the LAMMPS `ghbuf` keyword) overrides TM_CONV_GHBUF: 0 frees the rows and gives the
    sender kernels' bits, -1/1 use them again (the receiver variant was compiled since the initial mode was auto)."""
    _setup()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    off = _load("residual", "", precision, "0", monkeypatch)
    g, _, _ = build_graph(sample_structures(), off.r_max, off.species_of)
    ref = off.compute_graph(g, node_energy=True)
    tm = _load("residual", "", precision, "auto", monkeypatch)
    assert tm.engine.conv_ghbuf == -1
    tm.compute_graph(g, node_energy=True)
    rep = tm.engine.memory_report()  # the rows, or the fixed-point receiver pass that needs none (fp64, #766)
    rows, fixed = rep["conv_gh_edge"] > 0, rep["conv_gx"] > 0
    assert (tm.engine.conv_ghbuf_active and rows) or (fixed and not rows)
    tm.engine.conv_ghbuf = 0
    out = tm.compute_graph(g, node_energy=True)
    assert tm.engine.conv_ghbuf == 0 and not tm.engine.conv_ghbuf_active
    assert tm.engine.memory_report()["conv_gh_edge"] == 0
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    tm.engine.conv_ghbuf = 1
    _close(tm.compute_graph(g, node_energy=True), ref, precision, "on again")
    assert tm.engine.conv_ghbuf_active
    with pytest.raises(ValueError):
        tm.engine.conv_ghbuf = 2


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ghbuf_skin_edges_past_the_cutoff(precision, monkeypatch):
    """A skin list (pairs out to r_max + 1 A, as LAMMPS and turbomace.md pass them): the receiver writes no dE/dH row
    for an edge past the cutoff and the sender sum skips it (TM_CONV_GHSKIP, with the location buffer); the results
    agree with the sender kernels on the same list and with the exact list, to rounding."""
    _setup()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    for name, radial in [("residual", ""), ("att", ""), ("residual", "exact")]:
        off = _load(name, radial, precision, "0", monkeypatch)
        skin, _, _ = build_graph(sample_structures(), off.r_max + 1.0, off.species_of)
        exact, _, _ = build_graph(sample_structures(), off.r_max, off.species_of)
        assert len(skin.sender) > len(exact.sender)
        ref = off.compute_graph(skin, node_energy=True)
        tm = _load(name, radial, precision, "1", monkeypatch)
        out = tm.compute_graph(skin, node_energy=True)
        assert tm.engine.memory_report()["conv_gh_edge"] > 0, name
        assert np.array_equal(tm.compute_graph(skin, node_energy=True)["forces"], out["forces"]), name
        _close(out, ref, precision, (name, radial, "skin vs sender kernels"))
        _close(out, tm.compute_graph(exact, node_energy=True), precision, (name, radial, "skin vs exact list"))


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_serial_sender_order_across_empty_chunks(precision, monkeypatch):
    """A skin, empty chunks and senders that span many receiver blocks (#786)."""
    _setup()
    from ase import Atoms
    from ase.build import bulk
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_GRAPH", "1")
    model = _load("residual", "", precision, "1", monkeypatch)
    z = int(model.atomic_numbers[0])
    atoms = bulk("Si", "diamond", a=4.8, cubic=True) * 3
    atoms.numbers[:] = z
    atoms.rattle(.03, seed=71)
    systems = [Atoms(numbers=[z], positions=[[0, 0, 0]]) for _ in range(33)] + [atoms]
    g, *_ = build_graph(systems, model.r_max + 1, model.species_of)
    dg = model.device_graph(g)
    reference = []
    for rows in (0, 7, 17, 31):
        model.engine.sender_chunk_rows = rows
        for j, delta in enumerate((0., .001, 0.)):
            dg.positions = g.positions.copy()
            dg.positions[-1, 1] += delta
            result = model.compute_graph(dg, node_energy=True)
            assert model.engine.memory_report()["conv_gh_edge"] > 0
            if rows == 0:
                reference.append({k: v.tobytes() for k, v in result.items()})
            else:
                for key, value in result.items():
                    assert value.tobytes() == reference[j][key], (rows, j, key)

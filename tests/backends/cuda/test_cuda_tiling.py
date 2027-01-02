"""Receiver tiling of interaction layers (-): tiled results match the untiled path, are deterministic,
and keeping the tile values the backward reads gives the same bits as recomputing them per tile."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("name", ["three_layers", "att", "agnesi_zbl", "bias_readout_multihead"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tiled_matches_untiled(name, precision):
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    ref = tm.compute_graph(g, node_energy=True)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for rows in (7, 40):
        tm.engine.tile_rows = rows
        for ckpt in (False, True):
            tm.engine.checkpointing = ckpt
            by_mode = {}
            for keep in (0, 1):
                tm.engine.keep_tiles = keep
                out = tm.compute_graph(g, node_energy=True)
                again = tm.compute_graph(g, node_energy=True)
                for k in ref:
                    assert np.array_equal(out[k], again[k]), (rows, ckpt, keep, k)
                    scale = np.abs(ref[k]).max() + 1e-30
                    assert np.abs(out[k] - ref[k]).max() / scale < tol, (rows, ckpt, keep, k)
                by_mode[keep] = out
            for k in ref:
                assert np.array_equal(by_mode[0][k], by_mode[1][k]), (rows, ckpt, k)


@pytest.mark.parametrize("name", ["three_layers", "att", "agnesi_zbl", "bias_readout_multihead"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_last_layer_runs_once(name, precision, monkeypatch):
    """With gradients the tiles of the last layer run its forward right before its backward, and nothing twice
    (TM_TILE_LAST=0: a forward pass over all tiles, then replays or kept values): the same bits for every trade-off,
    and none of its values among the graph's. Without gradients it is as before."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    prog = export_model(make_model(**VARIANTS[name]))
    got = {}
    for last in ("0", "1"):
        monkeypatch.setenv("TM_TILE_LAST", last)  # read when a call is planned
        for rows in (7, 40):
            for opts in (dict(keep_tiles=0), dict(keep_tiles=1), dict(keep_tiles=0, keep_narrow=0),
                         dict(keep_tiles=0, lazy_tile_lists=1, tile_geometry=1), dict(keep_tiles=0, tile_geometry=0),
                         dict(keep_tiles=0, host_offload=1)):
                tm = load(prog, device="cuda", precision=precision)
                g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
                tm.engine.tile_rows = rows
                for k, v in opts.items():
                    setattr(tm.engine, k, v)
                outs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]
                rep = tm.engine.memory_report()
                assert rep["tile_rows_active"] == rows and rep["tile_layers_once"] == int(last)
                for out in outs[1:]:
                    for k in out:
                        assert np.array_equal(out[k], outs[0][k]), (last, rows, opts, k)
                got[last, rows, str(opts)] = outs[0], rep["node_arena_used"]
                energy = tm.compute_graph(g, forces=False, virial=False)["energy"]
                assert tm.engine.memory_report()["tile_layers_once"] == 0
                np.testing.assert_allclose(energy, outs[0]["energy"], rtol=1e-12 if precision == "fp64" else 1e-5)
    for (last, *case), (out, arena) in got.items():
        if last == "1":
            ref, ref_arena = got["0", case[0], case[1]]
            if case[1] == str(dict(keep_tiles=1)):
                assert arena < ref_arena
            for k in ref:
                assert np.array_equal(out[k], ref[k]), (case, k)


def test_tiling_switch_defaults_and_validation():
    """The defaults of the tiling switches, and the values their setters refuse."""
    skip_unless_cuda()
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    e = load(export_model(make_model()), device="cuda", precision="fp32").engine
    assert (e.keep_tiles, e.tile_geometry, e.sender_chunk_rows, e.node_virial, e.regen_edges, e.host_offload) == (
        -1, -1, 0, -1, -1, -1)
    assert (e.lazy_tile_lists, e.keep_narrow, e.recompute_inputs, e.regrow_tiles) == (-1, 64, True, True)
    e.regen_edges = 1
    assert e.regen_edges == 1
    e.regrow_tiles = False
    assert not e.regrow_tiles
    for name, bad in (("keep_tiles", 2), ("tile_geometry", 2), ("sender_chunk_rows", -1), ("node_virial", 3),
                      ("regen_edges", 2), ("host_offload", 2), ("lazy_tile_lists", 2), ("keep_narrow", -1)):
        with pytest.raises(ValueError):
            setattr(e, name, bad)


@pytest.mark.parametrize("precision", ["fp32"])
def test_tradeoff_switches_keep_results(precision):
    """Each memory/speed trade-off of tiled runs is its own switch and changes only memory and time:
    building tile sender lists on demand, keeping narrow values instead of replaying them, recomputing
    graph-input-derived layer inputs. Same tile size, so every combination must give the same bits."""
    import itertools
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS["three_layers"])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    e = tm.engine
    e.tile_rows = 7
    e.checkpointing = True
    e.keep_tiles = 0
    e.tile_geometry = 1
    e.node_virial = 1  # the per-system virial sums another way (test below)
    ref = None
    for lazy, narrow, rec in itertools.product((0, 1), (0, 64), (False, True)):
        e.lazy_tile_lists, e.keep_narrow, e.recompute_inputs = lazy, narrow, rec
        out = tm.compute_graph(g, node_energy=True)
        assert e.tile_lists_lazy == bool(lazy)
        if ref is None:
            ref = out
        for k in ref:
            assert np.array_equal(ref[k], out[k]), (lazy, narrow, rec, k)


@pytest.mark.parametrize("name", ["agnesi_zbl"])  # an edge op (ZBL) in a layer
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tile_geometry_switch(name, precision):
    """Tiled layers with edge geometry and harmonics graph-sized (computed once) or per tile (recomputed per
    tile and layer) agree with the untiled run, in either order on the same graph."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    e = tm.engine
    ref = tm.compute_graph(g, node_energy=True)
    tol = 1e-12 if precision == "fp64" else 1e-5
    e.tile_rows = 7
    outs, tiled = {}, {}
    for mode in (1, 0, 1, 0, -1):
        e.tile_geometry = mode
        out = tm.compute_graph(g, node_energy=True)
        if mode >= 0:
            assert e.geometry_tiled == (mode == 1) or not e.geometry_tiled, (mode, e.geometry_tiled)
        for k in ref:
            scale = np.abs(ref[k]).max() + 1e-30
            assert np.abs(out[k] - ref[k]).max() / scale < tol, (mode, k)
            if mode in outs:
                assert np.array_equal(outs[mode][k], out[k]), (mode, k)  # deterministic per mode
        outs[mode], tiled[mode] = out, e.geometry_tiled
    assert tiled[-1] == tiled[1]  # automatic: per tile, whatever memory is free
    for k in ref:
        assert np.array_equal(outs[-1][k], outs[1][k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_sender_chunks_match_one_pass(precision):
    """Untiled runs can do the conv sender pass in receiver blocks: the same terms summed per block, so
    results agree to rounding and are deterministic."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS["three_layers"])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    ref = tm.compute_graph(g, node_energy=True)
    tm.engine.sender_chunk_rows = 7
    out = tm.compute_graph(g, node_energy=True)
    again = tm.compute_graph(g, node_energy=True)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ref:
        assert np.array_equal(out[k], again[k]), k
        assert np.abs(out[k] - ref[k]).max() / (np.abs(ref[k]).max() + 1e-30) < tol, k


@pytest.mark.parametrize("policy", ["chunks", "tiles", "lazy", "offload"])
def test_sender_lists_follow_unversioned_topology(monkeypatch, policy):
    """Reusing -1 does not promise the previous sender list, even at identical node and edge counts."""
    skip_unless_cuda()
    from ase import Atoms
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_CONV_GHBUF", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    p = export_model(make_model(num_interactions=3))
    chunked = load(p, device="cuda", precision="fp64")
    reference = load(p, device="cuda", precision="fp64")
    if policy == "chunks":
        chunked.engine.sender_chunk_rows = 3
    else:
        chunked.engine.tile_rows = 3
        chunked.engine.tile_geometry = 1
        chunked.engine.lazy_tile_lists = int(policy == "lazy")
        chunked.engine.host_offload = int(policy == "offload")

    # Same six atoms and six edges, but the first tile goes from four edges to six.
    a = Atoms("C6", positions=[[0, 0, 0], [1.3, 0, 0], [0, 1.4, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]])
    split = a[[0, 3, 1, 4, 2, 5]]
    for atoms in (split, a, split):
        g, _, _ = build_graph([atoms], reference.r_max, reference.species_of)
        assert len(g.sender) == 6 and g.version == -1
        want = reference.compute_graph(g)
        got = chunked.compute_graph(g)
        for key in want:
            np.testing.assert_allclose(got[key], want[key], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_node_virial_switch(precision):
    """Tiled runs can add each tile's virials to per-system sums instead of keeping a per-atom buffer:
    energies and forces unchanged, the virial equal to rounding and deterministic."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    e = tm.engine
    e.tile_rows = 7
    e.node_virial = 1
    per_atom = tm.compute_graph(g, node_energy=True)
    e.node_virial = 0
    per_sys = tm.compute_graph(g, node_energy=True)
    again = tm.compute_graph(g, node_energy=True)
    tol = 1e-12 if precision == "fp64" else 1e-6
    for k in per_atom:
        assert np.array_equal(per_sys[k], again[k]), k
        if k == "dE_dstrain":  # the virial
            assert np.abs(per_sys[k] - per_atom[k]).max() <= tol * (np.abs(per_atom[k]).max() + 1e-30), k
        else:
            assert np.array_equal(per_sys[k], per_atom[k]), k


@pytest.mark.parametrize("n_sys", [63, 96])  # per-system sums (S <= 64) and the per-atom buffer above 64 systems
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_many_system_tiled_virials(n_sys, precision):
    """Per-system virials of a large multi-system tiled batch: tiles of a few rows that span system
    boundaries, systems larger than a tile, and more systems than the per-system virial sums take (S <= 64; above
    that the per-atom buffer and k_sys_virial_nodes). Each system's virial matches the untiled batch and the system
    computed on its own, both node_virial modes agree, and repeated calls give the same bits."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    atoms = []
    for i in range(n_sys // 3):
        diamond, triclinic, molecule = sample_structures(seed=i)
        atoms += [diamond * (1, 1, 1 + i % 3), triclinic * (1 + i % 2, 1, 1), molecule]  # 16-48, 2-4 and 4 atoms
    assert len(atoms) == n_sys
    g, _, _ = build_graph(atoms, tm.r_max, tm.species_of)
    e = tm.engine
    ref = tm.compute_graph(g, node_energy=True)
    assert ref["dE_dstrain"].shape[0] == n_sys
    tol = 1e-12 if precision == "fp64" else 2e-5
    # each system against its own virial (a floor of 1% of the batch's largest: fp32 rounding of a tiny virial)
    vmax = np.abs(ref["dE_dstrain"]).max(axis=(1, 2))
    vscale = np.maximum(vmax, 1e-2 * vmax.max()) + 1e-30
    # each system on its own (untiled): the per-system rows of the batch are in system order
    for s in range(0, n_sys, 7):
        gs, _, _ = build_graph([atoms[s]], tm.r_max, tm.species_of)
        one = tm.compute_graph(gs)["dE_dstrain"][0]
        assert np.abs(one - ref["dE_dstrain"][s]).max() <= tol * vscale[s], s
    e.tile_geometry = 1  # the per-tile force and virial kernels
    outs = {}
    for rows in (7, 40):
        e.tile_rows = rows
        for nv in (1, 0, -1):
            e.node_virial = nv
            out = tm.compute_graph(g, node_energy=True)
            again = tm.compute_graph(g, node_energy=True)
            assert e.geometry_tiled
            for k in ref:
                assert np.array_equal(out[k], again[k]), (rows, nv, k)
            dv = np.abs(out["dE_dstrain"] - ref["dE_dstrain"]).max(axis=(1, 2))
            assert (dv <= tol * vscale).all(), (rows, nv, int(dv.argmax()), float((dv / vscale).max()))
            for k in ("energy", "forces"):
                assert np.abs(out[k] - ref[k]).max() <= tol * (np.abs(ref[k]).max() + 1e-30), (rows, nv, k)
            outs[rows, nv] = out
        if n_sys > 64:  # no per-system sums: every mode takes the per-atom buffer, the same bits
            for nv in (0, -1):
                assert np.array_equal(outs[rows, nv]["dE_dstrain"], outs[rows, 1]["dE_dstrain"]), (rows, nv)


@pytest.mark.parametrize("stream", [False, True])
def test_host_offload_is_bit_identical(stream, monkeypatch):
    """engine.host_offload: tiled layers' conv inputs go to pinned host memory for their backward pass and each tile
    fetches its senders' rows into a device cache. At a fixed tile size the outputs are the same bits as without
    it, with layers replaying or keeping, and repeated calls (CUDA graph replay on small systems) agree."""
    monkeypatch.setenv("TM_H_STREAM_FWD", str(int(stream)))
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model(**VARIANTS["three_layers"])), device="cuda", precision="fp64")
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    e = tm.engine
    assert not e.host_offload_active
    for rows in (7, 40):
        e.tile_rows = rows
        for keep in (0, 1):
            e.keep_tiles = keep
            e.host_offload = 0
            ref = tm.compute_graph(g, node_energy=True)
            assert not e.host_offload_active
            e.host_offload = 1
            outs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]
            assert e.host_offload_active
            assert e.memory_report()["host_offload_pinned"] > 0
            assert (e.memory_report()["host_offload_streamed"] > 0) == stream
            for out in outs:
                for k in ref:
                    assert np.array_equal(out[k], ref[k]), (rows, keep, k)
    e.keep_tiles = -1
    e.host_offload = -1
    tm.compute_graph(g, node_energy=True)
    assert not e.host_offload_active  # automatic: the plan fits without it
    assert e.memory_report()["host_offload_pinned"] == 0  # given back
    e.tile_rows = 0
    e.host_offload = 1
    tm.compute_graph(g, node_energy=True)
    assert not e.host_offload_active  # untiled: nothing to offload


_CHUNKED_CHILD = r"""
import sys
import numpy as np
sys.path.insert(0, "tests")
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for precision in ("fp64", "fp32"):
    tm = load(export_model(make_model(**VARIANTS["three_layers"])), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    e = tm.engine
    e.host_offload = 1
    for rows in (7, 40):
        e.tile_rows = rows
        for c in range(2):
            res = tm.compute_graph(g, node_energy=True)
            assert e.host_offload_active and e.memory_report()["host_offload_pinned"] > 0
            for k, v in res.items():
                out[f"{precision}/{rows}/{c}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
"""


def test_host_offload_chunked_registration_is_bit_identical(tmp_path):
    """TM_H_CHUNKED (default on): the host offload's pinned buffer is registered chunk by chunk beside the
    call, its copies split at the chunk boundaries (64 KB chunks here, so every copy spans several). The same bits as
    one registration before the call (TM_H_CHUNKED=0)."""
    skip_unless_cuda()
    from support.process_helpers import ROOT, python_env, run_python

    res = {}
    for tag, env in (("one", {"TM_H_CHUNKED": "0"}), ("chunked", {"TM_H_CHUNKED": "1", "TM_H_CHUNK_KB": "64"})):
        path = tmp_path / f"{tag}.npz"
        run_python(_CHUNKED_CHILD, path, cwd=ROOT, env=python_env(env), timeout=900)
        res[tag] = dict(np.load(path))
    assert res["one"].keys() == res["chunked"].keys()
    for k in res["one"]:
        assert np.array_equal(res["one"][k], res["chunked"][k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_host_offload_prefetch_is_bit_identical(precision, monkeypatch):
    """The host offload's prefetch (TM_H_PREFETCH, default on) prepares tile t+1's sender lists and edges in a second
    set of tile buffers and copies its rows on a second stream while tile t computes. At a fixed tile size the outputs
    are the same bits as the serial fetch and as no offload: kept lists with CUDA graph replay (small graph, repeated
    calls), and lazy lists with regenerated edges, per-tile geometry and per-system virial sums."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    model = export_model(make_model(**VARIANTS["three_layers"]))
    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]

    def run(prefetch, offload):
        monkeypatch.setenv("TM_H_PREFETCH", prefetch)  # read when the engine is made
        monkeypatch.setenv("TM_REGEN_ONCE", "0")  # per-pass regeneration, as at the capacity limit (default: once)
        tm = load(model, device="cuda", precision=precision)
        g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
        e = tm.engine
        e.host_offload = offload
        small = {}
        for rows in (7, 40):  # 66 atoms: CUDA graph replay from the second call
            e.tile_rows = rows
            e.keep_tiles = 0
            outs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]
            assert e.host_offload_active == bool(offload) and not e.tile_lists_lazy
            for out in outs[1:]:
                for k in out:
                    assert np.array_equal(out[k], outs[0][k]), (prefetch, offload, rows, k)
            small[rows] = outs[0]
        e.tile_rows = 128
        e.tile_geometry = 1
        e.node_virial = 0
        e.lazy_tile_lists = 1
        e.regen_edges = 1
        big = [tm.compute(atoms, forces=True, stress=True) for _ in range(2)]
        assert e.host_offload_active == bool(offload) and e.tile_lists_lazy
        assert e.memory_report()["graph_shifts"] == 0  # edges regenerated per tile
        for k in big[0]:
            assert np.array_equal(np.asarray(big[0][k]), np.asarray(big[1][k])), (prefetch, offload, k)
        return small, big[0]

    ref_small, ref_big = run("1", 0)
    for prefetch in ("0", "1"):
        small, big = run(prefetch, 1)
        for rows in ref_small:
            for k in ref_small[rows]:
                assert np.array_equal(small[rows][k], ref_small[rows][k]), (prefetch, rows, k)
        for k in ref_big:
            assert np.array_equal(np.asarray(big[k]), np.asarray(ref_big[k])), (prefetch, k)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_capacity_limit_configuration(precision, monkeypatch):
    """The switches the engine picks at the capacity limit (replaying layers, per-tile geometry, lazy tile lists,
    regenerated edges, per-system virial sums; W1) at a fixed tile size give the same bits as the same plan with
    stored lists and edges, agree with the untiled run, and keep no per-atom force buffer of their own (tiles add
    forces straight into the caller's array). TM_REGEN_CHECK compares every regenerated tile with the stored graph
    before dropping it (read at the first regeneration of the process)."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_REGEN_CHECK", "1")
    monkeypatch.setenv("TM_REGEN_ONCE", "0")  # the capacity limit has no room to materialise the edges once per call
    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]
    n = sum(len(a) for a in atoms)
    model = export_model(make_model(**VARIANTS["three_layers"]))
    ref = load(model, device="cuda", precision=precision).compute(atoms, forces=True, stress=True)
    outs = []
    for stored in (True, False):
        tm = load(model, device="cuda", precision=precision)
        e = tm.engine
        e.tile_rows = 128
        e.keep_tiles = 0
        e.tile_geometry = 1
        e.node_virial = 0
        e.lazy_tile_lists = 0 if stored else 1
        e.regen_edges = 0 if stored else 1
        out = tm.compute(atoms, forces=True, stress=True)
        again = tm.compute(atoms, forces=True, stress=True)
        rep = e.memory_report()
        assert e.geometry_tiled and e.tile_lists_lazy == (not stored)
        assert (rep["graph_shifts"] == 0) == (not stored)
        assert rep["node_forces"] < 8 * n, rep["node_forces"]  # no 3 doubles per atom
        for k in out:
            assert np.array_equal(np.asarray(out[k]), np.asarray(again[k])), (stored, k)
        outs.append(out)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in outs[0]:
        a, b, r = (np.asarray(x[k]) for x in (outs[0], outs[1], ref))
        assert np.array_equal(a, b), k
        assert np.abs(a - r).max() / (np.abs(r).max() + 1e-30) < tol, k


def test_workspace_kept_when_the_next_list_fits(monkeypatch):
    """compute() and the MD/relax rebuilds release a large engine's workspace before the next neighbour list only when
    the list (64 bytes per edge, estimated from the last graph) would not fit beside it (W2); TM_NL_RELEASE=1 always
    releases (the old rule). Below 2^20 atoms nothing is released."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from turbomace import model as tmodel

    class Fake:
        def __init__(self, edges):
            self.edges, self.released = edges, 0

        def memory_report(self):
            return {"n_nodes": 1 << 21, "n_edges": self.edges}

        def release_workspace(self):
            self.released += 1

    free, _ = torch.cuda.mem_get_info()
    small, huge = Fake(1000), Fake(int(4 * free))  # a list of 4 x free edges cannot fit
    for e in (small, huge):
        tmodel._release_for_list(e, 1 << 21)
    assert (small.released, huge.released) == (0, 1)
    tmodel._release_for_list(huge, 1 << 10)  # small systems: never
    tmodel._release_for_list(huge, 1 << 19)  # nor below a million atoms without large basis products
    assert huge.released == 1
    huge.memory_report = lambda: {"n_nodes": 1 << 18, "n_edges": huge.edges, "conv_basis_large": 5 << 30}
    tmodel._release_for_list(huge, 1 << 19)
    assert huge.released == 2
    monkeypatch.setenv("TM_NL_RELEASE", "1")
    tmodel._release_for_list(small, 1 << 21)
    assert small.released == 1


@pytest.mark.parametrize("name", ["three_layers", "agnesi_zbl"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_host_keep_is_bit_identical(name, precision, monkeypatch):
    """Host keep (W2, TM_TILE_HOST): a replaying tiled layer copies the output of its conv's consumer (the linear
    after the conv) per tile to pinned host memory in the forward pass and back in the backward pass, so those tiles
    skip the conv chain in their replay; with TM_TILE_HOST_FRAC only a share of the tiles does, the others replay.
    At a fixed tile size every variant gives the same bits as replaying everything and as keeping on the device."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    prog = export_model(make_model(**VARIANTS[name]))
    monkeypatch.setenv("TM_TILE_HOST", "0")  # read when the engine is made
    tm0 = load(prog, device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm0.r_max, tm0.species_of)
    e0 = tm0.engine
    e0.tile_geometry = 1
    for frac in ("1", "0.5"):
        monkeypatch.setenv("TM_TILE_HOST", "1")
        monkeypatch.setenv("TM_TILE_HOST_FRAC", frac)
        for rows in (7, 40):
            tm = load(prog, device="cuda", precision=precision)  # a fresh engine: its first call is not captured
            e = tm.engine
            e.tile_geometry = 1
            e.tile_rows = e0.tile_rows = rows
            refs = []
            for keep in (0, 1):
                e0.keep_tiles = keep
                refs.append(tm0.compute_graph(g, node_energy=True))
                assert e0.memory_report()["tile_host_keep_tiles"] == 0
            e.keep_tiles = 0
            outs = [tm.compute_graph(g, node_energy=True)]
            rep = e.memory_report()
            assert rep["tile_host_keep_pinned"] > 0 and rep["tile_host_keep_tiles"] > 0
            outs += [tm.compute_graph(g, node_energy=True) for _ in range(2)]  # (graph capture: every tile replays)
            for out in outs:
                for ref in refs:
                    for k in ref:
                        assert np.array_equal(out[k], ref[k]), (frac, rows, k)
        tm.compute_graph(g, node_energy=True)
        e.tile_rows = 0
        tm.compute_graph(g, node_energy=True)
        assert e.memory_report()["tile_host_keep_pinned"] == 0  # untiled: given back


@pytest.mark.parametrize("precision", ["fp32"])
def test_host_keep_budget(precision, monkeypatch):
    """The automatic host keep copies only as many tiles as its pinned-memory budget holds (TM_TILE_HOST_MB here;
    by default a quarter of the available host memory) and turns off under a quarter of the tiles. Partial or off,
    the results are the same bits as replaying every tile."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    prog = export_model(make_model(**VARIANTS["three_layers"]))
    monkeypatch.delenv("TM_TILE_HOST_FRAC", raising=False)
    monkeypatch.delenv("TM_TILE_HOST_MB", raising=False)

    def run(**env):
        for k in ("TM_TILE_HOST", "TM_TILE_HOST_MB"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)  # read when the engine is made
        tm = load(prog, device="cuda", precision=precision)
        e = tm.engine
        e.tile_geometry = 1
        e.tile_rows = 7
        e.keep_tiles = 0
        g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
        out = tm.compute_graph(g, node_energy=True)  # (a fresh engine's first call is not captured)
        rep = e.memory_report()
        return out, rep["tile_host_keep_pinned"], rep["tile_host_keep_tiles"]

    ref, p0, t0 = run(TM_TILE_HOST="0")
    assert p0 == 0 and t0 == 0
    full, p_all, t_all = run(TM_TILE_HOST="1")
    assert p_all > 0 and t_all > 0
    half, p_half, t_half = run(TM_TILE_HOST_MB=str(0.5 * p_all / 2**20))
    assert 0 < p_half <= 0.5 * p_all and 0 < t_half < t_all
    off, p_off, t_off = run(TM_TILE_HOST_MB=str(0.1 * p_all / 2**20))
    assert p_off == 0 and t_off == 0
    auto, p_auto, t_auto = run()  # the default budget: a quarter of the host's free memory holds this easily
    assert p_auto == p_all and t_auto == t_all
    for out in (full, half, off, auto):
        for k in ref:
            assert np.array_equal(out[k], ref[k]), k


@pytest.mark.parametrize("name", ["three_layers", "agnesi_zbl"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_keep_is_bit_identical(name, precision, monkeypatch):
    """Device keep (TM_TILE_DEV_KEEP, on by default round 2): the tiles of a host-keep layer that the pinned
    budget leaves to replay keep the same values in free device memory instead (written and read in place), and skip
    the conv chain in their replay. With half the tiles kept on the host and the rest on the device, the results are
    the same bits as replaying every tile."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    prog = export_model(make_model(**VARIANTS[name]))
    monkeypatch.setenv("TM_TILE_HOST", "0")  # read when the engine is made
    monkeypatch.delenv("TM_TILE_DEV_KEEP", raising=False)
    tm0 = load(prog, device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm0.r_max, tm0.species_of)
    e0 = tm0.engine
    e0.tile_geometry = 1
    e0.keep_tiles = 0
    monkeypatch.setenv("TM_TILE_HOST", "1")
    monkeypatch.setenv("TM_TILE_HOST_FRAC", "0.5")
    for dev in ("0", "1", None):  # None: the default, on
        if dev is None:
            monkeypatch.delenv("TM_TILE_DEV_KEEP")
        else:
            monkeypatch.setenv("TM_TILE_DEV_KEEP", dev)
        for rows in (7, 40):
            e0.tile_rows = rows
            ref = tm0.compute_graph(g, node_energy=True)
            tm = load(prog, device="cuda", precision=precision)  # a fresh engine: its first call is not captured
            e = tm.engine
            e.tile_geometry = 1
            e.tile_rows = rows
            e.keep_tiles = 0
            outs = [tm.compute_graph(g, node_energy=True)]
            rep = e.memory_report()
            assert rep["tile_host_keep_tiles"] > 0, rep
            if dev != "0":
                assert rep["tile_device_keep_tiles"] > 0 and rep["tile_device_keep"] > 0, rep
            else:
                assert rep["tile_device_keep_tiles"] == 0 and rep["tile_device_keep"] == 0, rep
            outs += [tm.compute_graph(g, node_energy=True) for _ in range(2)]  # (graph capture: every tile replays)
            for out in outs:
                for k in ref:
                    assert np.array_equal(out[k], ref[k]), (dev, rows, k)
            e.tile_rows = 0
            tm.compute_graph(g, node_energy=True)
            assert e.memory_report()["tile_device_keep"] == 0  # untiled: given back


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_regen_once_is_bit_identical(precision, monkeypatch):
    """Regenerate once (TM_REGEN_ONCE round 2): a fully tiled call on a counts-only graph materialises the edges
    once (1 when they fit, the default; 2 always) instead of regenerating them in every pass (0). The same edges in
    the same order, so the results are the same bits; later calls reuse the buffers of the materialised edges."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]
    model = export_model(make_model(**VARIANTS["three_layers"]))
    opts = dict(tile_rows=128, keep_tiles=0, tile_geometry=1, node_virial=0, lazy_tile_lists=1)
    res = {}
    for mode in ("0", "1", "2", None):  # None: the default, as "1"
        if mode is None:
            monkeypatch.delenv("TM_REGEN_ONCE")
        else:
            monkeypatch.setenv("TM_REGEN_ONCE", mode)  # read when the engine is made
        res[mode] = _counts_graph_run(model, atoms, precision, "1", monkeypatch, **opts)
    ref, ref_e, ref_rep = res["0"]
    assert ref_rep["regen_active"] == 1 and ref_rep["graph_counts_only"] == 1, ref_rep
    for mode in ("1", "2", None):
        out, out_e, rep = res[mode]
        assert rep["regen_active"] == 0 and rep["graph_counts_only"] == 0 and rep["graph_shifts"] > 0, (mode, rep)
        for k in ref:
            assert np.array_equal(np.asarray(out[k]), np.asarray(ref[k])), (mode, k)
        for k in ref_e:
            assert np.array_equal(np.asarray(out_e[k]), np.asarray(ref_e[k])), (mode, k)


def _counts_graph_run(model, atoms, precision, counts, monkeypatch, **opts):
    """Two compute() calls and a gradient-free one of a model set up as ``opts``; the memory report of the first."""
    from turbomace import load

    monkeypatch.setenv("TM_COUNTS_GRAPH", counts)
    tm = load(model, device="cuda", precision=precision)
    e = tm.engine
    e.regen_edges = 1
    for k, v in opts.items():
        setattr(e, k, v)
    out = tm.compute(atoms, forces=True, stress=True)
    rep = dict(e.memory_report())
    again = tm.compute(atoms, forces=True, stress=True)
    energy_only = tm.compute(atoms, forces=False, stress=False)
    for k in out:
        assert np.array_equal(np.asarray(out[k]), np.asarray(again[k])), k
    return out, energy_only, rep


@pytest.mark.parametrize("precision", ["fp32"])
@pytest.mark.parametrize("opts", [dict(tile_rows=128, keep_tiles=0, tile_geometry=1, node_virial=1),
                                  dict(tile_rows=128, keep_tiles=0, tile_geometry=1, node_virial=0,
                                       lazy_tile_lists=1),
                                  dict(tile_rows=128, tile_geometry=0),  # graph-sized geometry: not fully tiled
                                  dict(tile_rows=0, auto_tile=False)],  # untiled
                         ids=["tiled", "tiled-lazy", "geometry-untiled", "untiled"])
def test_counts_graph_matches_stored_regen(precision, opts, monkeypatch):
    """A counts-only graph (the search's degrees give row_ptr, no pair arrays and no graph build; round 6) gives the
    same bits as the graph built from the list with the same plan: fully tiled plans regenerate the tiles' edges,
    any other plan materialises them by regeneration first. The gradient-free call (another plan) works too."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]
    model = export_model(make_model(**VARIANTS["three_layers"]))
    monkeypatch.setenv("TM_REGEN_ONCE", "0")  # per-pass regeneration (test_regen_once_is_bit_identical: once per call)
    ref, ref_e, ref_rep = _counts_graph_run(model, atoms, precision, "0", monkeypatch, **opts)
    out, out_e, rep = _counts_graph_run(model, atoms, precision, "1", monkeypatch, **opts)
    for k in ref:
        assert np.array_equal(np.asarray(out[k]), np.asarray(ref[k])), k
    for k in ref_e:
        assert np.array_equal(np.asarray(out_e[k]), np.asarray(ref_e[k])), k
    fully_tiled = opts.get("tile_rows", 0) > 0 and opts.get("tile_geometry", 1) == 1
    assert ref_rep["graph_counts_only"] == 0
    assert rep["graph_counts_only"] == int(fully_tiled), rep["graph_counts_only"]
    if fully_tiled:
        assert rep["regen_active"] == 1 and rep["graph_shifts"] == 0


@pytest.mark.parametrize("regen", [1, -1])
def test_counts_graph_from_the_first_tiled_call(monkeypatch, regen):
    """With engine.tile_rows every call takes the counts-only graph, with the same bits as from the list: with
    regen_edges 1, and by itself from _TILED_LIST_ATOMS atoms. TM_COUNTS_GRAPH=0 never."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace import model as model_module
    from turbomace.export.mace_export import export_model

    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]
    model = export_model(make_model())
    monkeypatch.setattr(model_module, "_TILED_LIST_ATOMS", 256)
    monkeypatch.setenv("TM_REGEN_ONCE", "0")  # (materialised edges would report no counts-only graph)
    monkeypatch.setenv("TM_NL_ENGINE", "0")  # (nor would the engine's own search, which takes up to 4,096 atoms)
    flags, outs = {}, {}
    for env in ("", "0"):
        monkeypatch.setenv("TM_COUNTS_GRAPH", env)
        tm = load(model, device="cuda", precision="fp32")
        e = tm.engine
        e.regen_edges, e.tile_rows, e.tile_geometry = regen, 128, 1
        res = []
        for _ in range(3):
            res.append(tm.compute(atoms, forces=True, stress=True))
            res[-1]["counts_only"] = e.memory_report()["graph_counts_only"]
        flags[env], outs[env] = [r.pop("counts_only") for r in res], res
    assert flags[""] == [1, 1, 1] and flags["0"] == [0, 0, 0], flags
    for a, b in zip(outs[""], outs["0"]):
        for k in a:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


@pytest.mark.parametrize("precision", ["fp32"])
def test_counts_graph_offload_switches_geometry_on_same_graph(precision):
    """Edges materialised for offload and dropped again can be restored without rebuilding the prepared graph."""
    import torch
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import batched_neighbor_list

    diamond, triclinic, _ = sample_structures()
    atoms = [diamond * (4, 4, 4), triclinic * (8, 8, 8)]
    model = export_model(make_model())
    dev = torch.device("cuda")
    pos = torch.as_tensor(np.concatenate([a.positions for a in atoms]), device=dev).contiguous()
    cell = torch.as_tensor(np.stack([np.asarray(a.cell) for a in atoms]), device=dev).contiguous()
    pbc = torch.as_tensor(np.stack([a.pbc for a in atoms]), device=dev)
    system = torch.repeat_interleave(torch.arange(len(atoms), device=dev),
                                    torch.tensor([len(a) for a in atoms], device=dev))
    sys32 = system.to(torch.int32)
    outs, reports = {}, {}
    for counts in (False, True):
        tm = load(model, device="cuda", precision=precision)
        e = tm.engine
        e.regen_edges, e.tile_rows, e.tile_geometry, e.keep_tiles, e.node_virial = -1, 128, 1, 0, 0
        # The dry offload plan materialises counts-only edges before the first regeneration decision.
        e.host_offload, e.lazy_tile_lists, e.reserve_external = -1, 0, 1 << 40
        species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in atoms])), device=dev)
        cells = {}
        snd, rcv, _, shifts = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, len(atoms),
                                                    compact=True, cells=cells, counts_only=counts)
        version = next_graph_version()
        if counts:
            tm.prepare_graph_counts(species, sys32, cells, len(atoms), version)
        else:
            tm.prepare_graph(species, sys32, snd, rcv, shifts, len(atoms), version)
            tm.set_cell_list(cells)
        outs[counts], reports[counts] = [], []
        # Keep the graph version fixed: compute() would rebuild it and hide the missing-edge state.
        # The host-memory guard may decline the actual offload; its dry plan still materialises the edges.
        for mode in (1, 0, 1, 0):
            e.tile_geometry = mode
            out = tm.compute_torch(pos, species, sys32, None, None, None, len(atoms), version, cells=cell)
            outs[counts].append({k: v.cpu().numpy() for k, v in out.items()})
            reports[counts].append(dict(e.memory_report()))
    for counts, reps in reports.items():
        for mode, rep in zip((1, 0, 1, 0), reps):
            assert rep["graph_counts_only"] == int(counts and mode), rep
            assert rep["regen_active"] == int(counts and mode), rep
            assert (rep["graph_shifts"] == 0) == bool(counts and mode), rep
    for a, b in zip(outs[True], outs[False]):
        for k in a:
            assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_made_edges_stay_for_the_calls_on_one_graph(precision, monkeypatch):
    """The edges made once for a counts-only graph serve its later calls (the MD steps between two lists), with the bits
    of edges regenerated in every pass, also around a call without gradients, which may free them."""
    import torch
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import batched_neighbor_list

    atoms = sample_structures()[0] * (6, 6, 6)
    model = export_model(make_model())
    dev = torch.device("cuda")
    pos = torch.as_tensor(atoms.positions, device=dev).contiguous()
    cell = torch.as_tensor(np.asarray(atoms.cell)[None], device=dev).contiguous()
    system = torch.zeros(len(atoms), dtype=torch.int64, device=dev)
    grads = [True, True, True, False, True, True]
    outs = {}
    for once in ("0", ""):
        monkeypatch.setenv("TM_REGEN_ONCE", once)  # read when the engine is made
        tm = load(model, device="cuda", precision=precision)
        e = tm.engine
        e.tile_rows, e.tile_geometry, e.keep_tiles = 256, 1, 0
        species = torch.as_tensor(tm.species_of(atoms.numbers), device=dev)
        cells, version = {}, next_graph_version()
        batched_neighbor_list(pos, cell, torch.tensor([[True] * 3], device=dev), tm.r_max, system, 1, compact=True,
                              cells=cells, counts_only=True)
        tm.prepare_graph_counts(species, system.to(torch.int32), cells, 1, version)
        outs[once] = []
        for step, grad in enumerate(grads):
            out = tm.compute_torch(pos + 1e-3 * step, species, system.to(torch.int32), None, None, None, 1, version,
                                   forces=grad, virial=grad, cells=cell)
            outs[once].append({k: v.cpu().numpy() for k, v in out.items()})
            rep = e.memory_report()
            if grad:
                want = (1, 1) if once == "0" else (0, 0)
                assert (rep["regen_active"], rep["graph_counts_only"]) == want, (once, step, rep)
    for a, b in zip(outs["0"], outs[""]):
        for k in a:
            assert np.array_equal(a[k], b[k]), k


_HK_CHILD = """
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
tm = load(export_model(make_model()), device="cuda", precision={precision!r})
g, _, _ = build_graph([sample_structures()[0] * (10, 10, 10)], tm.r_max, tm.species_of)
e = tm.engine
e.tile_geometry, e.keep_tiles, e.tile_rows = 1, 0, 384
outs = [tm.compute_graph(g, node_energy=True) for _ in range(2)]
rep = e.memory_report()
assert rep["tile_host_keep_tiles"] > 0, rep
np.savez({out!r}, pinned=rep["tile_host_keep_pinned"],
         **{{f"{{i}}_{{k}}": np.asarray(v) for i, o in enumerate(outs) for k, v in o.items()}})
"""


@pytest.mark.parametrize("precision", ["fp32"])
def test_host_keep_prepared_beside_the_call_is_bit_identical(precision, tmp_path):
    """The host keep's pinned buffer is reserved at once and touched and registered chunk by chunk beside the
    call (TM_HK_CHUNK_MB, here 1 MiB so a 16k-atom graph takes that path); each copy waits for its slice. 384-row tiles
    put slices across chunk boundaries (512 rows filled the chunks exactly; across a boundary the copy is split per
    registration, or it fails with an invalid argument). Same bits
    as preparing the whole buffer first (TM_HK_PROGRESSIVE=0), on the first and the second call."""
    import os

    skip_unless_cuda()
    from support.process_helpers import python_env, run_python

    tests = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    res = {}
    for mode, env in (("chunked", {"TM_HK_CHUNK_MB": "1"}), ("whole", {"TM_HK_PROGRESSIVE": "0"})):
        out = str(tmp_path / f"{mode}.npz")
        r = run_python(_HK_CHILD.format(tests=tests, precision=precision, out=out),
                       env=python_env({"TM_TILE_HOST": "1", "TM_TILE_HOST_FRAC": "1", "TM_DEBUG": "1", **env}),
                       options=("-W", "ignore"))
        assert ("prepared beside the call" in r.stderr) == (mode == "chunked"), r.stderr[-2000:]
        res[mode] = dict(np.load(out))
    assert res["chunked"]["pinned"] > 2 << 20  # more than two chunks: the progressive path
    for k in res["whole"]:
        assert np.array_equal(res["chunked"][k], res["whole"][k]), k

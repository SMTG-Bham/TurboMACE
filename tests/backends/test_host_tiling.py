"""A structure cut into host tiles (turbomace._host_tiling): their sums are the results of the whole structure, and only
a structure that does not fit on the device takes this path."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from support.devices import skip_unless_cuda
from support.helpers import make_model
from support.process_helpers import python_env, run_python
from turbomace import _host_tiling, _core
from turbomace.export.mace_export import export_model
from turbomace.model import Graph, TurboMACE
from turbomace.neighbors import batched_neighbor_list

ROOT = Path(__file__).resolve().parents[2]
SHAPES = {  # atoms along the axes, shear, periodic axes
    "crystal": ((6, 5, 5), 0.0, (1, 1, 1)),
    "sheared": ((6, 5, 5), 0.3, (1, 1, 1)),
    "slab": ((6, 6, 2), 0.0, (1, 1, 0)),
    "wire": ((9, 2, 2), 0.2, (1, 0, 0)),
    "cluster": ((7, 5, 4), 0.0, (0, 0, 0)),
    "thin": ((1, 2, 11), 0.0, (1, 1, 1)),  # the halo holds many images of an atom
}


def structure(numbers, shape, seed=0):
    dims, shear, pbc = SHAPES.get(shape, shape)
    rng = np.random.default_rng(seed)
    x = (np.stack(np.meshgrid(*map(np.arange, dims), indexing="ij"), -1).reshape(-1, 3) + 0.5) * 2.4
    cell = np.diag(np.array(dims) * 2.4)
    skew = np.array([[1.0, 0, 0], [shear, 1.0, 0], [-shear, shear, 1.0]])
    x, cell = (x + rng.normal(size=x.shape) * 0.1) @ skew, cell @ skew
    x += (rng.integers(-1, 2, size=x.shape) * np.array(pbc)) @ cell  # outside the cell too
    order = rng.permutation(len(x))
    if 0 in pbc:
        cell[pbc.index(0)] = 0.0  # no vector along an open axis
    return Atoms(numbers=rng.choice(numbers, len(x)), positions=x[order], cell=cell, pbc=pbc)


def whole(model, atoms):
    zero = torch.zeros(len(atoms), dtype=torch.int64)
    s, r, _, images = batched_neighbor_list(torch.from_numpy(atoms.positions), torch.from_numpy(atoms.cell.array[None]),
                                            torch.from_numpy(atoms.pbc[None]), model.r_max, zero, 1)
    g = Graph(atoms.positions, model.species_of(atoms.numbers), zero.numpy().astype(np.int32), s.numpy(), r.numpy(),
              images.numpy() @ atoms.cell.array, 1)
    return model.compute_graph(g, node_energy=True)


def assert_same(got, ref, n, tol):
    scale = max(1.0, np.abs(ref["forces"]).max())
    assert abs(got["energy"][0] - ref["energy"][0]) < tol * scale * n
    assert np.abs(got["forces"] - ref["forces"]).max() < tol * scale * 10
    assert np.abs(got["dE_dstrain"] - ref["dE_dstrain"]).max() < tol * scale * n
    assert np.abs(got["node_energy"] - ref["node_energy"]).max() < tol * scale * 10


# a pair term, density scaling, three message-passing layers, weights of an edge network, a gate, one layer
@pytest.mark.parametrize("name,precision", [("agnesi_zbl", "fp64"), ("density", "fp64"), ("three_layers", "fp64"),
                                            ("att", "fp64"), ("nonlinear", "fp64"), ("one_layer", "fp64"),
                                            ("agnesi_zbl", "fp32")])
def test_host_tiles_match_the_whole_structure(name, precision, variant_cases):
    model = TurboMACE(variant_cases(name)[0][0], device="cpu", precision=precision)
    run = _host_tiling.HostTileRun(model)
    assert run.layers == {"three_layers": 3, "one_layer": 1}.get(name, 2)
    shapes = ("sheared", "slab") if name != "agnesi_zbl" or precision == "fp32" else SHAPES
    for shape in shapes:
        atoms = structure(model.atomic_numbers, shape)
        ref = whole(model, atoms)
        counts = []
        for rows in (1 << 20, 400, 1):
            got = run.evaluate(atoms.positions, model.species_of(atoms.numbers), atoms.cell.array, atoms.pbc,
                               node_energy=True, max_rows=rows)
            counts.append(run.stats["tiles"])
            assert_same(got, ref, len(atoms), 1e-13 if precision == "fp64" else 1e-6)
        assert 1 == counts[0] <= counts[1] <= counts[2] > 1, (shape, counts)


def test_host_tiles_hold_every_atom_once_and_a_complete_halo():
    rng = np.random.default_rng(3)
    lattice = np.array([[21.0, 0, 0], [4.0, 17.0, 0], [-3.0, 2.0, 25.0]])
    x, species = rng.random((900, 3)) @ lattice, rng.integers(0, 5, 900).astype(np.int32)
    tiles = _core.HostTiles(x, lattice, [True, True, False], 3.0, 3.0, 2)
    assert not tiles.cut(100) and tiles.cut(700) and len(tiles) > 1
    owned = np.zeros(len(x), dtype=int)
    for b in range(len(tiles)):
        rows = tiles.rows(b)
        assert rows == sorted(rows) and rows[-1] <= tiles.max_rows <= 700
        pos, spec, ids = np.empty((rows[-1], 3)), np.empty(rows[-1], dtype=np.int32), np.empty(rows[-1], dtype=np.int64)
        tiles.gather(b, x, species, pos, spec, ids)
        owned[ids[:rows[0]]] += 1
        assert np.array_equal(spec, species[ids])
        moved = np.linalg.solve(lattice.T, (pos - x[ids]).T).T  # whole lattice vectors, none along the open axis
        np.testing.assert_allclose(moved, np.round(moved), atol=1e-10)
        assert np.abs(moved[:, 2]).max() < 1e-10 and len({(*i,) for i in np.c_[ids, np.round(moved)].astype(int)}) == rows[-1]
        for k in (1, 2):  # the neighbours of shell k - 1 are in the rows up to shell k
            for shift in np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [0]), -1).reshape(-1, 3) @ lattice:
                near = np.linalg.norm(pos[:rows[k - 1], None] - (x + shift)[None], axis=-1) < 3.0
                want = {(*np.round(p, 6),) for p in (x + shift)[near.any(0)]}
                assert want <= {(*np.round(p, 6),) for p in pos[:rows[k]]}
    assert (owned == 1).all()
    with pytest.raises(ValueError, match="finite"):
        _core.HostTiles(np.full((2, 3), np.nan), lattice, [True] * 3, 3.0, 3.0, 1)


def test_the_setting_and_the_models_it_refuses(variant_cases):
    from turbomace.ase import TurboMACECalculator

    model = TurboMACE(variant_cases("residual")[0][0], device="cpu")
    atoms = structure(model.atomic_numbers, "crystal")
    ref = model.compute([atoms, atoms[:40]], node_energy=True)
    assert model.host_tiling == "auto" and model._host_tile_run is None
    for bad in (-1, 1.5, True, "always"):
        with pytest.raises(ValueError, match="host.tiling"):
            model.host_tiling = bad
    model.host_tiling = 300
    got = model.compute([atoms, atoms[:40]], node_energy=True)
    assert model._host_tile_run.stats["tiles"] > 1
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], atol=1e-12, rtol=1e-12)
    atoms.calc = TurboMACECalculator(model)
    np.testing.assert_allclose(atoms.get_forces(), ref["forces"][:len(atoms)], atol=1e-12)
    model.host_tiling = 0
    assert model._host_tile_run is None and not _host_tiling.starts_cut(model, 1 << 40)
    with pytest.raises(NotImplementedError, match="heads|not known"):
        TurboMACE(variant_cases("embedding")[0][0], device="cpu").host_tiling = 300
    forces = np.full((len(atoms), 3), 7.0)  # the caller's array: set, not added to
    got = _host_tiling.HostTileRun(model).evaluate(atoms.positions, model.species_of(atoms.numbers), atoms.cell.array,
                                                   atoms.pbc, out=forces, max_rows=300)
    assert got["forces"] is forces
    np.testing.assert_allclose(forces, ref["forces"][:len(atoms)], atol=1e-12)


def test_when_a_call_starts_in_host_tiles(variant_cases, monkeypatch):
    program, memory = variant_cases("residual")[0][0], 1 << 36
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (memory // 2, memory))
    model = SimpleNamespace(is_cuda=True, device="cuda:0", precision="fp32", program=program, dispersion=None,
                            takes_system_inputs=False, _hx_id=None, _head_id=None, _host_tiling="auto",
                            _host_tile_atoms=None)
    # the input of the widest convolution for all atoms is the least that tiles keep on the device
    widest = max(sum(n * (2 * l + 1) for n, l, _ in op.attrs["irreps_in"]) for op in program.ops if op.op == "conv")
    most = memory // (4 * widest)
    assert _host_tiling.may_cut(model, most)
    assert not _host_tiling.starts_cut(model, most) and _host_tiling.starts_cut(model, most + 1)
    model.precision = "fp64"
    assert not _host_tiling.starts_cut(model, most // 2) and _host_tiling.starts_cut(model, most // 2 + 1)
    model._host_tile_atoms = 200_000  # a cell of this size did not fit
    assert not _host_tiling.starts_cut(model, 199_999) and _host_tiling.starts_cut(model, 200_000)
    assert not _host_tiling.may_cut(model, 131_071)
    model.engine = SimpleNamespace(_refuse_offload=False)
    for atoms, refuses in ((200_000, True), (131_071, False)):
        with pytest.raises(MemoryError), _host_tiling.before_offload(model, atoms):  # they come before the host offload
            assert model.engine._refuse_offload == refuses
            raise MemoryError
        assert not model.engine._refuse_offload
    unknown = SimpleNamespace(ops=[SimpleNamespace(op="attention")])
    for change, reason in ((dict(dispersion="d3"), "dispersion"), (dict(takes_system_inputs=True), "long-range"),
                           (dict(_head_id=3), "heads"), (dict(program=unknown), "not known .attention")):
        other = SimpleNamespace(**{**vars(model), **change})
        assert not _host_tiling.may_cut(other, 1 << 30) and not _host_tiling.starts_cut(other, 1 << 30)
        with pytest.raises(NotImplementedError, match=reason):
            _host_tiling.HostTileRun(other)


def _device_stand_in(monkeypatch, free, used_per_row, slow_above=1 << 60):
    """A CUDA model whose host tiles take ``used_per_row`` bytes per row of ``free``: its calls and the sizes."""
    sizes = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free, free))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    engine = SimpleNamespace(_release_graph=lambda: None, checkpoint_active=False, reserve_external=0)
    run = object.__new__(_host_tiling.HostTileRun)
    run.model = SimpleNamespace(is_cuda=True, device="cuda:0", precision="fp32", engine=engine,
                                _discard_cuda_graph=lambda: None)
    run.rows, run.stats, run._low, run._staging = None, {}, None, None

    def one_pass(*args):
        rows, calibrate = (*args[8:], None)[:2]
        sizes.append(rows)
        run.stats = dict(tiles=100, max_rows=rows, fits=rows > 1000)
        if rows * used_per_row > free:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        engine.checkpoint_active = rows > slow_above
        if calibrate is not None:
            run._low = free - engine.reserve_external - rows * used_per_row
            run._resize(rows, calibrate)
        return {"rows": rows}

    run._pass = one_pass
    return run, sizes


def test_host_tile_sizes_follow_the_device_memory(monkeypatch):
    evaluate = lambda run, **kw: run.evaluate(None, None, None, None, **kw)["rows"]  # noqa: E731
    free = 40 * 2**30
    run, sizes = _device_stand_in(monkeypatch, free, 6e4)
    run.model.engine.reserve_external = free // 2  # the caller's
    assert evaluate(run) == pytest.approx(0.4 * free / 6e4, rel=0.01) and len(sizes) == 1
    run, sizes = _device_stand_in(monkeypatch, free, 6e4)
    run.model.engine.reserve_external = 2 * free  # more than there is: the first guess stays
    assert evaluate(run) == 4096 and len(sizes) == 1
    run, sizes = _device_stand_in(monkeypatch, free, 2e4)  # a small model: larger host tiles than the first guess
    assert evaluate(run) == pytest.approx(0.8 * free / 2e4, rel=0.01) and len(sizes) == 2
    assert evaluate(run) == sizes[1] and len(sizes) == 3  # kept
    assert evaluate(run, max_rows=5000) == 5000
    run, sizes = _device_stand_in(monkeypatch, free, 3e5)  # a large one: the first host tile does not fit
    rows = evaluate(run)
    assert 0.4 * free < rows * 3e5 < free and sizes == sorted(sizes, reverse=True)
    run, sizes = _device_stand_in(monkeypatch, free, 5e4, slow_above=300_000)  # stays below the layers' second forward pass
    assert evaluate(run) <= 300_000
    run, sizes = _device_stand_in(monkeypatch, free, 1e9)  # not even the smallest boxes
    with pytest.raises(torch.cuda.OutOfMemoryError):
        evaluate(run)
    assert sizes[-1] <= 1000

    def broken(*args):
        raise RuntimeError("another error")

    run._pass = broken  # raised at once, and the size that was only a guess is forgotten
    with pytest.raises(RuntimeError, match="another error"):
        evaluate(run)
    assert run.rows is None


def _on_cuda(variant_cases, monkeypatch, precision):
    skip_unless_cuda()
    monkeypatch.setattr(_host_tiling, "_FEWEST_ATOMS", 1)
    return TurboMACE(variant_cases("agnesi_zbl")[0][0], device="cuda", precision=precision)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_cuda_host_tiles_match_one_call(precision, variant_cases, monkeypatch):
    """Against the whole structure on the same device: its radial tables are not those of the CPU, and the two differ by
    1e-9 eV/A, less than either does from the exact radial functions."""
    model = _on_cuda(variant_cases, monkeypatch, precision)
    run = _host_tiling.HostTileRun(model)
    for shape in SHAPES:
        atoms = structure(model.atomic_numbers, shape)
        ref = whole(model, atoms)
        for rows in (1 << 20, 400, None):
            got = run.evaluate(atoms.positions, model.species_of(atoms.numbers), atoms.cell.array, atoms.pbc,
                               node_energy=True, max_rows=rows)
            assert_same(got, ref, len(atoms), 1e-12 if precision == "fp64" else 2e-6)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_host_tiles_come_before_the_host_offload(precision, variant_cases, monkeypatch):
    model = _on_cuda(variant_cases, monkeypatch, precision)
    atoms = structure(model.atomic_numbers, ((60, 60, 40), 0.0, (1, 1, 0)))
    ref, engine = whole(model, atoms), model.engine
    tol = (1e-11 if precision == "fp64" else 2e-5) * max(1.0, np.abs(ref["forces"]).max())  # as assert_same

    def first_call(**kw):
        engine.release_workspace()
        torch.cuda.empty_cache()
        return model.compute(atoms, **kw)

    model.host_tiling = 0
    low, high = 0, torch.cuda.mem_get_info()[1]  # what the plan may not use: the least with which no tiles fit
    while high - low > 1 << 20:
        engine.reserve_external = (low + high) // 2
        first_call()
        low, high = (low, (low + high) // 2) if engine.host_offload_active else ((low + high) // 2, high)
    engine.reserve_external, graph = high + (8 << 20), engine.memory_report()["graph"]
    for tiling, offloads in ((0, True), ("auto", False), (0, True)):
        model.host_tiling = tiling
        for call in (first_call, lambda **kw: model.compute(atoms, **kw)):  # (the second keeps the choice)
            got = call(node_energy=True)
            what = tiling, high >> 20, getattr(model._host_tile_run, "stats", None), engine.memory_report()
            assert engine.host_offload_active == offloads == (model._host_tile_run is None), what
            np.testing.assert_allclose(got["forces"], ref["forces"], atol=tol)
            # (in fp32 ordinary tiles are 3e-8 from one call too, on an A100)
            np.testing.assert_allclose(got["energy"], ref["energy"], rtol=1e-9 if precision == "fp64" else 1e-7)
        assert offloads or engine.memory_report()["graph"] < graph / 2  # the whole structure's was given back
        assert model._host_tile_atoms == (None if offloads else len(atoms)) and not engine._refuse_offload


_CORE = r"""
import os
import sys
from backends.test_host_tiling import assert_same, structure, whole
from turbomace import _host_tiling, load

reaches = sys.argv[2] == "1"
for precision in ("fp64", "fp32", "mixed"):
    model = load(sys.argv[1], device="cuda", precision=precision)
    atoms = structure(model.atomic_numbers, ((22, 22, 22), 0.0, (1, 1, 0)))
    args = atoms.positions, model.species_of(atoms.numbers), atoms.cell.array, atoms.pbc
    ref = whole(model, atoms)
    for blocks, last in (("", "1"), ("", "0"), ("7", "1"), ("7", "0"), ("", "1")):
        os.environ["TM_CONV_BLOCKS"], os.environ["TM_LAST_BLOCKS"] = blocks, last
        run = _host_tiling.HostTileRun(model)
        got = run.evaluate(*args, node_energy=True, max_rows=8000)
        report = model.engine.memory_report()
        what = precision, blocks, last, run.stats, report["core_rows"], report["last_blocks"]
        assert run.stats["tiles"] > 1 and run.stats["max_rows"] > 4096, what
        assert run.stats["skips"] == (last == "1" and reaches), what
        assert report["last_blocks"] == (0 if not run.stats["skips"] else 7 if blocks else 1), what
        assert_same(got, ref, len(atoms), 1e-12 if precision == "fp64" else 2e-6)
    del os.environ["TM_CONV_BLOCKS"], os.environ["TM_LAST_BLOCKS"]
    graph = whole(model, atoms)  # a whole graph afterwards keeps nothing of the host tiles
    assert_same(graph, ref, len(atoms), 1e-13 if precision == "fp64" else 1e-6)
"""


@pytest.mark.cuda
@pytest.mark.parametrize("variant, deterministic", [
    *((v, "0") for v in ("residual", "density", "agnesi_zbl", "hidden_l2", "nonlinear", "three_layers", "one_layer", "wide")),
    ("residual", "1")])
def test_cuda_last_layer_leaves_out_the_surroundings(tmp_path, variant_cases, variant, deterministic):
    """The last layer of a host tile runs for the tile's own atoms only: in one block of them, or in those of
    TM_CONV_BLOCKS. Elsewhere (one layer, the fixed-point sums of deterministic runs) all rows run with weights. "wide"
    has the channels and the cutoff of the published medium models. On SM80 in fp32 its last layer sets the gradients of
    its edges instead of adding to zeros, and the edges of the other rows must get theirs zeroed."""
    skip_unless_cuda()
    if variant == "wide":
        program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(8, 22, 38), r_max=6.0,
                                          radial_MLP=(64, 64, 64)))
    else:
        program = variant_cases(variant)[0][0]
    program.save(str(tmp_path / "model.tmace"))
    reaches = variant != "one_layer" and deterministic == "0"
    log = run_python(_CORE, tmp_path / "model.tmace", int(reaches), cwd=ROOT, timeout=900,
                     env=python_env({"TM_DETERMINISTIC": deterministic, "TM_DEBUG": "1" if variant == "wide" else "0"},
                                    remove=["TM_CONV_BLOCKS", "TM_LAST_BLOCKS", "TM_CONV_ATOMIC", "TM_CONV_FIXED"])).stderr
    if variant == "wide" and torch.cuda.get_device_capability() == (8, 0):
        assert "compact joint gradient (block)" in log, log[-2000:]


@pytest.mark.cuda
def test_cuda_call_that_does_not_fit_runs_in_host_tiles(variant_cases, monkeypatch):
    from turbomace.md import MD, NVE

    model = _on_cuda(variant_cases, monkeypatch, "fp64")
    atoms = structure(model.atomic_numbers, "crystal")
    ref = model.compute(atoms)
    calls = []

    def full(atoms_list, *args):
        calls.append(len(atoms_list[0]))
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(model, "_compute_chunk_cuda", full)
    for _ in range(2):
        got = model.compute(atoms, skin=0.0)
        for k in ref:
            np.testing.assert_allclose(got[k], ref[k], atol=1e-11, rtol=1e-11)
    assert calls == [len(atoms)]  # the second call knows
    model.host_tiling = 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        model.compute(atoms, skin=0.0)
    # the same model in dynamics: state on the host, each step in host tiles
    plain = MD(model, ensemble=NVE(), timestep=1.0, seed=1).run(atoms, temperature=300, steps=5)
    model.host_tiling = 400
    cut = MD(model, ensemble=NVE(), timestep=1.0, seed=1).run(atoms, temperature=300, steps=5)
    np.testing.assert_allclose(cut.atoms.positions, plain.atoms.positions, atol=1e-11)

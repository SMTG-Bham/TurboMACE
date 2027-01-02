"""The CUDA engine's domain halo (CudaEngine.set_halo -) across model variants, in one process (V3).

The CUDA twin of tests/backends/cpu/test_cpu_halo.py: one domain holding a whole periodic cell, its periodic
images within the cutoff as explicit ghost atoms (no shifts), only owned atoms receiving edges, the ghosts sorted
last and skipped by tiled layers (set_owned_rows). Before every interaction layer after the first, the ghosts' layer
inputs (the conv input and, for attention blocks, edge_mlp's sender term) come from their owners through the halo
buffers (here a device copy, as the LAMMPS library does for images of a rank's own atoms), and their gradients go
back after the layer's backward. Energy, forces (ghost forces added to their owners), per-atom energies and virial
must equal the same engine on the periodic graph, untiled and with receiver tiles, in fp64 and fp32. The
multi-process path (tests/domain_decomposition/test_domain_decomposition.py) uses the default model only.
"""

import json
import os

import numpy as np
import pytest

from support.halo_helpers import _cell, _graphs
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]

CASES_HALO = ([(name, precision, tile_rows) for name in ("three_layers", "att") for precision in ("fp64", "fp32")
               for tile_rows in (0, 32)]
              + [(name, "fp64", 32) for name in ("density", "agnesi_zbl", "nonlinear", "one_layer",
                                                 "bias_readout_multihead")])


def _run(tm, g, version, halo=None):
    import torch

    dev = torch.device(tm.device)
    N = g["N"]
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    pos = t(g["pos"], torch.float64)
    species = t(g["species"], torch.int32)
    system = torch.zeros(N, dtype=torch.int32, device=dev)
    snd, rcv = t(g["sender"], torch.int32), t(g["receiver"], torch.int32)
    shifts = t(g["shifts"], torch.float64)
    calls = []
    edges = (snd, rcv, shifts)
    cells = None
    if halo is not None:  # as DomainSystem: the engine owns the graph (prepare_graph), ghosts after the owned
        tm.engine.set_owned_rows(g["n_own"], N)
        tm.prepare_graph(species, system, snd, rcv, torch.zeros((len(g["sender"]), 3), dtype=torch.int32,
                                                                 device=dev), 1, version)
        edges = (None, None, None)
        cells = torch.eye(3, dtype=torch.float64, device=dev)[None].contiguous()
        width = int(tm.engine.halo_width)
        rows = max(int(g["off"][-1]), 1)
        dtype = torch.float32 if type(tm.engine).__name__.endswith("F32") else torch.float64
        sendbuf = torch.empty(rows * width, dtype=dtype, device=dev)
        recvbuf = torch.empty(rows * width, dtype=dtype, device=dev)
        send_idx, recv_idx = t(g["send_rows"], torch.int32), t(g["recv_rows"], torch.int32)

        def exchange(kind, w):  # every peer's rows are images of own rows: send layout = recv layout
            calls.append((kind, w))
            n = int(g["off"][-1]) * w
            recvbuf[:n].copy_(sendbuf[:n])
            torch.cuda.synchronize(dev)

        tm.engine.set_halo(list(g["off"]), send_idx.data_ptr(), list(g["off"]), recv_idx.data_ptr(),
                           sendbuf.data_ptr(), recvbuf.data_ptr(), int(sendbuf.numel()), exchange)
    try:
        res = tm.compute_torch(pos, species, system, *edges, 1, version, forces=True, virial=True,
                               node_energy=True, cells=cells)
        torch.cuda.synchronize(dev)
    finally:
        if halo is not None:
            tm.engine.clear_halo()
            tm.engine.set_owned_rows(-1, -1)
    out = {k: (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)) for k, v in res.items()}
    return out, calls


def _check(prog, precision, tile_rows, radial="spline", reps=2, engines=None, repeat=1, keep=-1):
    from turbomace import load

    ref_tm = load(prog, device="cuda", precision=precision, radial=radial)
    periodic, dom = _graphs(_cell(reps=reps), ref_tm.r_max, ref_tm.species_of)
    periodic["n_own"] = periodic["N"]
    ref, _ = _run(ref_tm, periodic, 1)

    tm = load(prog, device="cuda", precision=precision, radial=radial)
    tm.engine.tile_rows, tm.engine.keep_tiles = tile_rows, keep
    for version in range(1, repeat + 1):
        got, calls = _run(tm, dom, version, halo=True)
    if engines is not None:
        engines.append(tm.engine)
    n = dom["n_own"]
    e_own = got["node_energy"][:n].sum()
    f_own = got["forces"][:n].copy()
    np.add.at(f_own, dom["owner"], got["forces"][n:])
    tol = 1e-10 if precision == "fp64" else 2e-5
    ref_e = float(np.asarray(ref["energy"]).sum())
    assert abs(e_own - ref_e) <= tol * max(1.0, abs(ref_e)), (e_own, ref_e)
    np.testing.assert_allclose(got["node_energy"][:n], ref["node_energy"],
                               atol=tol * max(1.0, np.abs(ref["node_energy"]).max()))
    np.testing.assert_allclose(f_own, ref["forces"], atol=tol * max(1.0, np.abs(ref["forces"]).max()))
    np.testing.assert_allclose(got["dE_dstrain"], ref["dE_dstrain"],
                               atol=tol * max(1.0, np.abs(ref["dE_dstrain"]).max()))
    n_layers = sum(1 for o in prog.ops if o.op == "conv")
    if n_layers > 1:  # inputs before every later layer, gradients back after its backward
        assert {k for k, _ in calls} == {0, 1}
    else:
        assert not calls
    return calls


@pytest.mark.parametrize("name,precision,tile_rows", CASES_HALO)
def test_cuda_halo_matches_periodic(name, precision, tile_rows, variant_cases):
    calls = _check(variant_cases(name)[0][0], precision, tile_rows)
    if name == "att":  # the sender term of edge_mlp travels with the conv input: two values per later layer
        assert sum(1 for k, _ in calls if k == 0) == 2


_WHOLE = r"""
import sys
from turbomace.program import Program
from test_cuda_halo import _check

prog = Program.load(sys.argv[1])
for precision in ("fp64", "fp32"):
    engines = []
    _check(prog, precision, 0, reps=4, engines=engines)
    print("tile lists", precision, engines[0].memory_report()["tile_lists"])
"""


@pytest.mark.parametrize("name", ["three_layers", "density", "agnesi_zbl"])
def test_cuda_halo_owned_rows_as_whole_graph(tmp_path, name, variant_cases):
    """Untiled, a domain's layers run as one tile of its owned rows, on which the convs use their whole-graph kernels
    (TM_HALO_WHOLE; the default path, so not under the suite's TM_DETERMINISTIC=1). 512 atoms: past the size from which
    fp32 uses the basis form of the first conv. No conv reads the tile's sender lists then, so none are built."""
    variant_cases(name)[0][0].save(str(tmp_path / "model.tmace"))
    for whole in ("1", "0"):
        env = python_env({"TM_DETERMINISTIC": "0", "TM_HALO_WHOLE": whole})
        env["PYTHONPATH"] = os.path.dirname(__file__) + os.pathsep + env["PYTHONPATH"]
        out = run_python(_WHOLE, tmp_path / "model.tmace", cwd=ROOT, env=env).stdout
        lists = [int(line.split()[-1]) for line in out.splitlines() if line.startswith("tile lists")]
        assert len(lists) == 2 and all((n == 0) == (whole == "1") for n in lists), out


@pytest.mark.parametrize("name", ["att", "density"])
def test_cuda_halo_with_exact_radial(name, variant_cases):
    """The exact radial MLP under the halo: graph-sized geometry, ghost rows skipped by the tiled convs."""
    _check(variant_cases(name)[0][0], "fp64", 32, radial="exact")


@pytest.mark.parametrize("precision,keep", [(p, k) for p in ("fp64", "fp32") for k in (0, 1)])
def test_cuda_halo_with_host_offload(precision, keep, variant_cases):
    """Host offload under the halo: a tiled layer's conv input goes to pinned host memory once its ghost rows
    have arrived (the copy waits for the layer's forward exchange), and the backward fetches the tiles' sender rows,
    ghosts included, from there. Bit-identical to the same halo run without the offload, at the same tile size."""
    from turbomace import load

    prog = variant_cases("three_layers")[0][0]  # layers 2 and 3 exchange their conv inputs
    ref_tm = load(prog, device="cuda", precision=precision)
    _, dom = _graphs(_cell(), ref_tm.r_max, ref_tm.species_of)
    runs = {}
    for off in (0, 1):
        tm = load(prog, device="cuda", precision=precision)
        tm.engine.tile_rows = 32
        tm.engine.keep_tiles = keep
        tm.engine.host_offload = off
        runs[off], calls = _run(tm, dom, 1, halo=True)
        assert bool(tm.engine.host_offload_active) == bool(off)
        if off:
            assert tm.engine.memory_report()["host_offload_pinned"] > 0
        assert {k for k, _ in calls} == {0, 1}
    for k in ("energy", "node_energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(runs[1][k], runs[0][k], err_msg=k)
    _check(prog, precision, 32)  # (and the halo itself still matches the periodic graph)


_TILES = r"""
import json
import sys
from turbomace.program import Program
from test_cuda_halo import _check

prog = Program.load(sys.argv[1])
for precision in ("fp64", "fp32", "mixed"):
    for rows, keep in ((0, -1), (200, -1), (200, 0), (300, 0)):
        engines = []
        _check(prog, precision, rows, reps=4, engines=engines, repeat=3, keep=keep)  # (the second call on may overlap)
        report = engines[0].memory_report()
        keys = "tile_rows_active", "tile_basis", "tile_layers_again", "tile_layers_once", "halo_overlap_fwd"
        print("tiles", json.dumps([rows, keep, *(int(report[k]) for k in keys)]))
"""


@pytest.mark.parametrize("env", [{}, {"TM_TILE_ATOMIC": "0"}, {"TM_TILE_BASIS": "0", "TM_TILE_LAST": "0"},
                                 {"TM_HALO_OVERLAP": "1"}], ids=["default", "lists", "off", "overlap"])
@pytest.mark.parametrize("name", ["three_layers", "density", "residual"])
def test_cuda_halo_in_tiles(tmp_path, name, env, variant_cases):
    """A domain of 512 owned atoms in tiles of 200 and 300: the first layer takes the radial basis, and the last layer
    runs once, after the exchange of its input or beside it, as in a cell without ghosts. One tile of all owned rows
    runs as an untiled graph and takes neither."""
    if env and name != "three_layers":
        pytest.skip("the other ways are the same code for every model")
    variant_cases(name)[0][0].save(str(tmp_path / "model.tmace"))
    env = python_env({"TM_DETERMINISTIC": "0", **env}, remove=["TM_CONV_ATOMIC", "TM_CONV_GHBUF"])
    env["PYTHONPATH"] = os.path.dirname(__file__) + os.pathsep + env["PYTHONPATH"]
    out = run_python(_TILES, tmp_path / "model.tmace", cwd=ROOT, env=env, timeout=1500).stdout
    lines = [json.loads(line[6:]) for line in out.splitlines() if line.startswith("tiles ")]
    assert len(lines) == 12, out
    overlap = env.get("TM_HALO_OVERLAP") == "1"
    for rows, keep, active, basis, again, once, hidden in lines:
        first = int(rows > 0 and env.get("TM_TILE_BASIS") != "0")
        last = int(rows > 0 and env.get("TM_TILE_LAST") != "0")
        assert (basis, again, once) == (first, first * (keep == 0), last), lines
        assert active == rows if rows else overlap or active == 512, lines
        assert overlap or not hidden, lines

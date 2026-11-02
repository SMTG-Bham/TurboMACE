"""The CUDA engine's domain halo (CudaEngine.set_halo, #38-#40) across model variants, in one process (#23 V3).

The CUDA twin of tests/test_cpu_halo.py: one domain holding a whole periodic cell, its periodic images within the
cutoff as explicit ghost atoms (no shifts), only owned atoms receiving edges, the ghosts sorted last and skipped by
tiled layers (set_owned_rows). Before every interaction layer after the first, the ghosts' layer inputs (the conv
input and, for attention blocks, edge_mlp's sender term) come from their owners through the halo buffers (here a
device copy, as the LAMMPS library does for images of a rank's own atoms), and their gradients go back after the
layer's backward. Energy, forces (ghost forces added to their owners), per-atom energies and virial must equal
the same engine on the periodic graph, untiled and with receiver tiles, in fp64 and fp32. The multi-process
paths (tests/test_domain.py, tests/test_dd.py) use the default model only.
"""

import numpy as np
import pytest

from test_cpu_halo import _cell, _graphs

pytestmark = pytest.mark.cuda

VARIANTS_HALO = ["residual", "density", "agnesi_zbl", "three_layers", "one_layer", "nonlinear", "att", "corr4",
                 "per_layer_corr", "bias_readout_multihead", "hidden_l2"]


@pytest.fixture(scope="module", autouse=True)
def _gpu():
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")


_progs = {}


def _program(name):
    from helpers import make_model
    from model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    if name not in _progs:
        kw = VARIANTS[name]
        _progs[name] = export_model(make_model(**kw), head=(kw.get("heads") or [None])[0])
    return _progs[name]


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
    if halo is not None:  # as turbomace.domain: the engine owns the graph (prepare_graph), ghosts after the owned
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


def _check(name, precision, tile_rows, radial="spline"):
    from turbomace import load

    prog = _program(name)
    ref_tm = load(prog, device="cuda", precision=precision, radial=radial)
    periodic, dom = _graphs(_cell(), ref_tm.r_max, ref_tm.species_of)
    periodic["n_own"] = periodic["N"]
    ref, _ = _run(ref_tm, periodic, 1)

    tm = load(prog, device="cuda", precision=precision, radial=radial)
    tm.engine.tile_rows = tile_rows
    got, calls = _run(tm, dom, 1, halo=True)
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


@pytest.mark.parametrize("tile_rows", [0, 32])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", VARIANTS_HALO)
def test_cuda_halo_matches_periodic(name, precision, tile_rows):
    calls = _check(name, precision, tile_rows)
    if name == "att":  # the sender term of edge_mlp travels with the conv input: two values per later layer
        assert sum(1 for k, _ in calls if k == 0) == 2


@pytest.mark.parametrize("name", ["att", "density"])
def test_cuda_halo_with_exact_radial(name):
    """The exact radial MLP (#23) under the halo: graph-sized geometry, ghost rows skipped by the tiled convs."""
    _check(name, "fp64", 32, radial="exact")

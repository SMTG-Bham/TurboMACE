"""CUDA engine-owned graph, integer image shifts, the device graph build and automatic tiling (#19, W1/W2 close-out).

The CUDA twin of ``tests/backends/cpu/test_cpu_owned_graph.py`` plus the checks that were scripts outside the
repository: ``TM_DEVICE_GRAPH_EDGES=1`` (graph built on the device) gives the same bits as the host build,
tiled runs under NVRTC and ``TM_JIT=0`` agree and are deterministic, and the tile chooser tiles a call that
does not fit untiled with the same results (to rounding)."""

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


def _need_cuda():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")


def _close(a, b, rel):
    for k in ("energy", "forces", "dE_dstrain"):
        x, y = a[k].cpu().numpy(), b[k].cpu().numpy()
        assert np.abs(x - y).max() <= rel * max(1.0, np.abs(x).max()), k


def _batch(tm, atoms, cutoff):
    import torch
    from turbomace.neighbors import batched_neighbor_list

    dev = torch.device("cuda")
    pos = torch.as_tensor(np.concatenate([a.positions for a in atoms]), device=dev).contiguous()
    cell = torch.as_tensor(np.stack([np.asarray(a.cell) for a in atoms]), device=dev).contiguous()
    pbc = torch.as_tensor(np.stack([a.pbc for a in atoms]), device=dev)
    counts = [len(a) for a in atoms]
    system = torch.repeat_interleave(torch.arange(len(atoms), device=dev), torch.as_tensor(counts, device=dev))
    species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in atoms])), device=dev)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, cutoff, system, len(atoms), compact=True)
    return pos, cell, system.to(torch.int32), species, snd, rcv, esys, sh


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "att"])
def test_owned_graph_matches_cartesian_shifts(variant_cases, precision, name):
    """Int32 image indices with cells, and the engine-owned graph with no edge arrays at all, match the Cartesian
    shifts to rounding; the owned graph is bit-identical to the image-index path, also for a strained cell."""
    import torch
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.neighbors import image_shifts

    _need_cuda()
    (prog, _), *_ = variant_cases(name)
    tm = load(prog, device="cuda", precision=precision)
    atoms = __import__("support.helpers", fromlist=["x"]).sample_structures()
    pos, cell, sys32, species, snd, rcv, esys, sh = _batch(tm, atoms, tm.r_max + 0.5)
    S = len(atoms)
    tol = 1e-10 if precision == "fp64" else 1e-5
    ref = tm.compute_torch(pos, species, sys32, snd, rcv, image_shifts(sh, cell, esys), S, next_graph_version())
    ish = sh.to(torch.int32).contiguous()
    via_images = tm.compute_torch(pos, species, sys32, snd, rcv, ish, S, next_graph_version(), cells=cell)
    _close(ref, via_images, tol)
    v2 = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, ish, S, v2)
    assert tm._prepared[0] == v2
    owned = tm.compute_torch(pos, species, sys32, None, None, None, S, v2, cells=cell)
    _close(ref, owned, tol)
    for k in ("energy", "forces", "dE_dstrain"):
        assert torch.equal(owned[k], via_images[k]), k
    strain = torch.eye(3, dtype=torch.float64, device="cuda") + 0.01 * torch.tensor(
        [[1.0, 0.2, 0.0], [0.0, -0.5, 0.1], [0.0, 0.0, 0.7]], dtype=torch.float64, device="cuda")
    cell2, pos2 = (cell @ strain).contiguous(), (pos @ strain).contiguous()
    ref2 = tm.compute_torch(pos2, species, sys32, snd, rcv, image_shifts(sh, cell2, esys), S, next_graph_version())
    tm.prepare_graph(species, sys32, snd, rcv, ish, S, v2)  # the call above replaced the owned graph
    owned2 = tm.compute_torch(pos2, species, sys32, None, None, None, S, v2, cells=cell2)
    _close(ref2, owned2, tol)


def test_owned_graph_packing_modes():
    """Image indices beyond [-1, 1] (int8) and beyond int8 (int32) on a tiny cell, and the bytes kept for them."""
    import torch
    from support.helpers import make_model
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.export.mace_export import export_model

    _need_cuda()
    dev = torch.device("cuda")
    tm = load(export_model(make_model()), device="cuda")
    rng = np.random.default_rng(1)
    N, E = 6, 40
    pos = torch.as_tensor(rng.uniform(0, 3, size=(N, 3)), device=dev)
    cell = torch.as_tensor(np.eye(3) * 0.01 + 0.001 * rng.normal(size=(3, 3)), device=dev)[None].contiguous()
    species = torch.zeros(N, dtype=torch.int32, device=dev)
    sys32 = torch.zeros(N, dtype=torch.int32, device=dev)
    snd = torch.as_tensor(rng.integers(0, N, E), dtype=torch.int32, device=dev)
    rcv = torch.as_tensor((snd.cpu().numpy() + rng.integers(1, N, E)) % N, dtype=torch.int32, device=dev)
    for span in (1, 100, 400):  # packed bytes, int8, int32
        ish = torch.as_tensor(rng.integers(-span, span + 1, size=(E, 3)), dtype=torch.int32, device=dev)
        shifts = (ish.to(torch.float64) @ cell[0]).contiguous()
        ref = tm.compute_torch(pos, species, sys32, snd, rcv, shifts, 1, next_graph_version())
        v = next_graph_version()
        tm.prepare_graph(species, sys32, snd, rcv, ish, 1, v)
        assert tm.engine.memory_report()["graph_shifts"] >= (1 if span == 1 else 3 if span == 100 else 12) * E
        owned = tm.compute_torch(pos, species, sys32, None, None, None, 1, v, cells=cell)
        _close(ref, owned, 1e-10)
        owned_images = tm.compute_torch(pos, species, sys32, snd, rcv, ish, 1, next_graph_version(), cells=cell)
        _close(ref, owned_images, 1e-10)


def test_owned_graph_packing_modes_device_build():
    """#118: on the device build (>= 4096 edges) the graph check reads the image indices' width, so the packing needs
    no flag of its own, and edge_perm's buffer is kept between rebuilds. Every width, in an order that grows and
    shrinks them, against explicit shift vectors."""
    import torch
    from support.helpers import make_model
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.export.mace_export import export_model

    _need_cuda()
    dev = torch.device("cuda")
    tm = load(export_model(make_model()), device="cuda")
    rng = np.random.default_rng(2)
    N, E = 80, 6000
    pos = torch.as_tensor(rng.uniform(0, 3, size=(N, 3)), device=dev)
    cell = torch.as_tensor(np.eye(3) * 0.01 + 0.001 * rng.normal(size=(3, 3)), device=dev)[None].contiguous()
    species = torch.zeros(N, dtype=torch.int32, device=dev)
    sys32 = torch.zeros(N, dtype=torch.int32, device=dev)
    snd = torch.as_tensor(rng.integers(0, N, E), dtype=torch.int32, device=dev)
    rcv = torch.as_tensor((snd.cpu().numpy() + rng.integers(1, N, E)) % N, dtype=torch.int32, device=dev)
    for span in (1, 400, 1, 100, 400, 100, 1):  # packed bytes, int8, int32, and back
        ish = torch.as_tensor(rng.integers(-span, span + 1, size=(E, 3)), dtype=torch.int32, device=dev)
        shifts = (ish.to(torch.float64) @ cell[0]).contiguous()
        ref = tm.compute_torch(pos, species, sys32, snd, rcv, shifts, 1, next_graph_version())
        v = next_graph_version()
        tm.prepare_graph(species, sys32, snd, rcv, ish, 1, v)
        rep = tm.engine.memory_report()
        assert rep["graph_shifts"] >= (1 if span == 1 else 3 if span == 100 else 12) * E
        owned = tm.compute_torch(pos, species, sys32, None, None, None, 1, v, cells=cell)
        _close(ref, owned, 1e-10)
        again = tm.compute_torch(pos, species, sys32, None, None, None, 1, v, cells=cell)
        for k in ("energy", "forces", "dE_dstrain"):
            assert torch.equal(owned[k], again[k]), k


def test_owned_graph_contract(variant_cases):
    """None edge arrays are accepted only for the prepared version, atom and system counts; bad inputs are errors;
    a call with edge arrays replaces the owned graph."""
    import torch
    from turbomace import load
    from turbomace._graph_version import next_graph_version
    from turbomace.neighbors import image_shifts

    _need_cuda()
    (prog, _), = variant_cases()
    tm = load(prog, device="cuda")
    atoms = __import__("support.helpers", fromlist=["x"]).sample_structures()
    pos, cell, sys32, species, snd, rcv, esys, sh = _batch(tm, atoms, tm.r_max)
    S = len(atoms)
    with pytest.raises(ValueError, match="prepare_graph"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, 5, cells=cell)
    v = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, sh.to(torch.int32).contiguous(), S, v)
    with pytest.raises(ValueError, match="prepare_graph"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v + 1, cells=cell)
    with pytest.raises(ValueError, match="cells"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v)
    with pytest.raises(ValueError, match="int32"):
        tm.prepare_graph(species, sys32, snd, rcv, sh.to(torch.float64), S, v)  # float64 indices
    with pytest.raises(ValueError, match="contiguous int32"):
        tm.prepare_graph(species.cpu(), sys32, snd, rcv, sh.to(torch.int32).contiguous(), S, v)  # wrong device
    tm.compute_torch(pos, species, sys32, snd, rcv, image_shifts(sh, cell, esys), S, next_graph_version())
    assert tm._prepared is None
    with pytest.raises(ValueError, match="prepare_graph"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v, cells=cell)


GRAPH_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
atoms = sample_structures()
for name in ("residual", "three_layers", "att"):
    for precision in ("fp64", "fp32"):
        tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
        g, _, _ = build_graph(atoms * 3, tm.r_max, tm.species_of)
        for rows in (0, 40):
            tm.engine.tile_rows = rows
            for k, v in tm.compute_graph(g, node_energy=True).items():
                out[f"{name}/{precision}/{rows}/{k}"] = v
            for k, v in tm.compute_graph(g, node_energy=True).items():  # second call: the kept graph and plan
                assert np.array_equal(out[f"{name}/{precision}/{rows}/{k}"], v), (name, precision, rows, k)
np.savez(sys.argv[1], **out)
'''


def _run_graph_script(tmp_path, tag, overrides):
    from support.process_helpers import ROOT, python_env, run_python

    path = tmp_path / f"{tag}.npz"
    run_python(GRAPH_SCRIPT, path, cwd=ROOT, env=python_env(overrides), timeout=900)
    return dict(np.load(path))


def test_device_graph_build_is_bit_identical_to_host_build(tmp_path):
    """``TM_DEVICE_GRAPH_EDGES=1`` builds every graph on the device, a huge value on the host: same bits, untiled and
    tiled."""
    _need_cuda()
    dev = _run_graph_script(tmp_path, "dev", {"TM_DEVICE_GRAPH_EDGES": "1"})
    host = _run_graph_script(tmp_path, "host", {"TM_DEVICE_GRAPH_EDGES": str(1 << 40)})
    assert dev.keys() == host.keys()
    for k in dev:
        assert np.array_equal(dev[k], host[k]), k


def test_tiled_runs_agree_under_nvrtc_and_the_generic_path(tmp_path):
    """NVRTC kernels and ``TM_JIT=0`` (precompiled generic kernels), tiled and untiled, are each deterministic
    (checked inside the script) and agree to rounding."""
    _need_cuda()
    jit = _run_graph_script(tmp_path, "jit", {"TM_JIT": "1"})
    gen = _run_graph_script(tmp_path, "gen", {"TM_JIT": "0"})
    assert jit.keys() == gen.keys()
    for k in jit:
        tol = 1e-12 if "/fp64/" in k else 1e-4
        scale = np.abs(jit[k]).max() + 1e-30
        assert np.abs(jit[k] - gen[k]).max() / scale < tol, k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_auto_tiling_matches_untiled_when_the_call_does_not_fit(precision):
    """With too little free memory for the untiled plan the engine tiles by itself (no ``tile_rows``), recovers
    and agrees with the untiled run to rounding (squeezed until the chooser's estimate no longer fits the untiled plan)."""
    import torch
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from ase.build import bulk

    _need_cuda()
    dev = torch.device("cuda")
    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=3.5, num_interactions=2, hidden="128x0e+128x1o")),
              device="cuda",
              precision=precision)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (12, 12, 12)
    at.rattle(0.05, seed=0)
    e = tm.engine
    e.auto_tile, e.tile_rows, e.auto_checkpoint = False, 0, 0
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info()
    ref = tm.compute(at, forces=True, stress=True, max_atoms=10**9)
    assert e.memory_report()["tile_rows_active"] == 0
    torch.cuda.synchronize()
    held = torch.cuda.mem_get_info()[0]  # (free0 - held: workspace, graph and cached blocks)
    e.release_workspace()
    need = torch.cuda.mem_get_info()[0] - held  # what the untiled plan holds on the device
    torch.cuda.empty_cache()
    free1, _ = torch.cuda.mem_get_info()
    base = (free0 - held) - need  # the graph and the neighbour list's blocks: not part of the workspace
    out = None
    for frac in (0.9, 0.7, 0.55, 0.4):  # squeeze until the chooser's estimate (15% margin) no longer fits the untiled plan
        e.release_workspace()
        torch.cuda.empty_cache()
        free1, _ = torch.cuda.mem_get_info()
        hog = torch.empty(int(free1 - frac * (base + need)), dtype=torch.uint8, device=dev)
        try:
            e.auto_tile = True
            try:
                out = tm.compute(at, forces=True, stress=True, max_atoms=10**9)
            except torch.cuda.OutOfMemoryError:  # squeezed too far: the earlier fraction tiled or none did
                out = None
                break
            if e.memory_report()["tile_rows_active"] > 0:
                again = tm.compute(at, forces=True, stress=True, max_atoms=10**9)
                break
            out = None
        finally:
            del hog
            torch.cuda.empty_cache()
    if out is None:
        pytest.skip(f"the chooser never tiled (workspace {need >> 20} MB, rest {base >> 20} MB)")
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ref:
        a, b, r = (np.asarray(x[k]) for x in (out, again, ref))
        assert np.array_equal(a, b), k
        assert np.abs(a - r).max() / (np.abs(r).max() + 1e-30) < tol, k


@pytest.mark.slow
def test_indexing_above_two_to_the_31_flat_feature_elements():
    """A perfect SrTiO3 crystal of 4.5M atoms (MACE-OMAT-0 medium, fp32, tiled with the host offload where needed): its
    layer features are 4.5M x 512 = 2.3e9 elements, beyond int32. Every atom of a species must get the same energy (to
    fp32 rounding) and the forces must vanish by symmetry: an overflowing or mis-addressed row breaks both (W1 audit;
    the same check passed at 25.0M fp32 and 12.5M fp64 atoms, 12.8e9 and 6.4e9 elements)."""
    import os

    import torch

    _need_cuda()
    model = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"
    if not os.path.exists(model):
        pytest.skip("needs MACE-OMAT-0 medium")
    from ase import Atoms
    from turbomace import load

    nx = 97  # 5 * 97 * 97 * 96 = 4.5M atoms
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * a, pbc=True)
    at = unit * (nx, nx, 96)
    assert len(at) * 512 > 2**31
    free, _ = torch.cuda.mem_get_info()
    if free < 40 << 30:
        pytest.skip("needs a GPU with 40 GB free")
    tm = load(model, device="cuda", precision="fp32", spline_tol=1e-7)
    res = tm.compute(at, forces=True, stress=True, node_energy=True, max_atoms=len(at))
    ne, f = np.asarray(res["node_energy"]), np.asarray(res["forces"])
    assert np.abs(f).max() < 1e-4
    for z in np.unique(at.numbers):
        v = ne[at.numbers == z]
        assert v.max() - v.min() < 1e-4, z


@pytest.mark.slow
@pytest.mark.parametrize("precision,reps,tol_f,tol_e", [("fp32", 32, 2e-5, 2e-5), ("fp64", 20, 1e-10, 1e-10)])
def test_rattled_replica_matches_the_small_cell(precision, reps, tol_f, tol_e):
    """Coordinates far from the origin (#111): a rattled SrTiO3 cell of 135 atoms replicated reps^3 times (fp32 4.4M
    atoms in a 375 A cube, fp64 1.1M in 234 A) gives every replica atom the environment of its original, so its
    per-atom energy and force must equal the small cell's to rounding, and the atoms farthest from the origin must be
    no worse than the nearest. A precision loss of absolute coordinates (fp32 positions or edge vectors formed from
    them) would grow with |r|. Measured to 25.0M fp32 atoms (668 A): largest force deviation 4.0e-6 eV/A at 1.1M,
    4.4M, 10.7M and 25.0M atoms, per-atom energy 3.7e-6 eV, nearest and farthest 1% alike; fp64 1e-13 -> 1.9e-12
    eV/A from 1k to 10.7M atoms (the rounding of the float64 positions)."""
    import os

    import torch

    _need_cuda()
    model = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"
    if not os.path.exists(model):
        pytest.skip("needs MACE-OMAT-0 medium")
    free, _ = torch.cuda.mem_get_info()
    if free < 40 << 30:
        pytest.skip("needs a GPU with 40 GB free")
    from ase.spacegroup import crystal
    from turbomace import load

    small = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                    spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat((3, 3, 3))
    small.rattle(0.05, seed=11)
    tm = load(model, device="cuda", precision=precision)
    ref = tm.compute(small, forces=True, stress=False, node_energy=True)
    big = small.repeat((reps, reps, reps))
    res = tm.compute(big, forces=True, stress=False, node_energy=True)
    n0 = len(small)
    df = np.abs(np.asarray(res["forces"]).reshape(-1, n0, 3) - np.asarray(ref["forces"])[None]).max(axis=2).ravel()
    de = np.abs(np.asarray(res["node_energy"]).reshape(-1, n0) - np.asarray(ref["node_energy"])[None]).ravel()
    assert df.max() < tol_f and de.max() < tol_e, (df.max(), de.max())
    order = np.argsort(np.linalg.norm(big.positions, axis=1))
    k = len(big) // 100
    near, far = df[order[:k]].max(), df[order[-k:]].max()
    assert far <= 2 * near + tol_f / 10, (near, far)

"""FourierD3 on CUDA: the torch class on CUDA tensors against the CPU, and the native CUDA kernels against the
torch reference and inside a CUDA model (the opt-in ``load(..., dispersion=FourierD3(...))``)."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from turbomace import FourierD3, _core, load
from turbomace.fourier_d3 import _decompose

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (getattr(_core, "has_host_dispersion", False) and torch.cuda.is_available()),
    reason="needs the dispersion component and a CUDA device")]

PBE = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}
E_TOL, F_TOL, S_TOL = 1e-10, 1e-9, 1e-10  # CONTRIBUTING section 3 (per atom, eV/Angstrom, eV/Angstrom^3)
native_cuda = pytest.mark.skipif(not getattr(_core, "has_cuda_fourier_d3", False),
                                 reason="needs the CUDA FourierD3 (CUDA build with dispersion)")


def _small():
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]])
    return Atoms(numbers=[8, 1, 1, 6, 7, 1], cell=cell, pbc=True, positions=np.array(
        [[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5], [2.1, 5.1, 0.9]]))


@pytest.mark.parametrize("kwargs", [dict(mesh=24), dict(summation="direct", k_cut=8.0)], ids=["mesh", "direct"])
def test_cuda_matches_cpu(kwargs):
    atoms = _small()
    cpu = FourierD3(parameters=PBE, **kwargs).compute(atoms)
    gpu = FourierD3(parameters=PBE, device="cuda", **kwargs).compute(atoms)
    assert gpu["energy"] == pytest.approx(cpu["energy"], rel=1e-11)
    np.testing.assert_allclose(gpu["forces"], cpu["forces"], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(gpu["stress"], cpu["stress"], rtol=1e-8, atol=1e-13)


def _rocksalt():
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    at.set_cell(at.cell.array @ np.array([[1, 0.05, 0], [0, 1, 0.03], [0.02, 0, 1]]), scale_atoms=True)
    at.rattle(0.05, seed=3)
    return at


@native_cuda
@pytest.mark.parametrize("atoms,kwargs", [(_small(), dict(mesh=12)), (_small(), dict(mesh=(8, 9, 10))),
                                          (_small(), dict(mesh=(7, 11, 13), order=4)), (_rocksalt(), dict())],
                         ids=["mesh12", "nyquist", "odd-order4", "rocksalt"])
def test_native_cuda_matches_torch_reference(atoms, kwargs):
    ref = FourierD3(parameters=PBE, **kwargs).compute(atoms)
    model = FourierD3(parameters=PBE, backend="native", device="cuda", **kwargs)
    n = len(atoms)
    for decomposition in (_decompose(tuple(int(z) for z in np.unique(atoms.numbers)), 1e-4, 0), None):
        ctx = model.create_context(atoms.numbers, 0)
        if decomposition is not None:
            ctx.set_decomposition(list(decomposition[1]), list(np.asarray(decomposition[2]).ravel()))
        pos = torch.as_tensor(atoms.positions, device="cuda")
        out = torch.zeros(1 + 3 * n + 9 + n, dtype=torch.float64, device="cuda")
        p = out.data_ptr()
        ctx.compute_ptr(pos.data_ptr(), np.ascontiguousarray(atoms.cell.array), [True] * 3, p, p + 8,
                        p + 8 * (1 + 3 * n), p + 8 * (10 + 3 * n), 0, torch.cuda.current_stream().cuda_stream, False)
        host = out.cpu().numpy()
        energy, forces = host[0], host[1:1 + 3 * n].reshape(n, 3)
        stress = host[1 + 3 * n:10 + 3 * n].reshape(3, 3) / abs(np.linalg.det(atoms.cell.array))
        assert abs(energy - ref["energy"]) / n < E_TOL
        np.testing.assert_allclose(forces, ref["forces"], rtol=0, atol=F_TOL)
        np.testing.assert_allclose(stress, ref["stress"], rtol=0, atol=S_TOL)
        assert host[10 + 3 * n:].sum() == pytest.approx(energy, rel=1e-12)
    standalone = model.compute(atoms)
    assert abs(standalone["energy"] - ref["energy"]) / n < E_TOL


@native_cuda
def test_cuda_model_adds_native_fourier_d3():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    program = export_model(make_model(zs=(1, 6, 8)))
    tm = load(program, device="cuda", dispersion=FourierD3(parameters=PBE, mesh=16))
    base = load(program, device="cuda")
    rng = np.random.default_rng(0)
    batch = []
    for seed in range(3):  # 192 atoms in all: compute takes the GPU neighbour list
        at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
        at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
        at.rattle(0.05, seed=seed)
        batch.append(at)
    with_fd3, without = tm.compute(batch), base.compute(batch)
    offset = 0
    for s, at in enumerate(batch):
        ref = FourierD3(parameters=PBE, mesh=16).compute(at)
        n = len(at)
        assert abs(with_fd3["energy"][s] - without["energy"][s] - ref["energy"]) / n < 1e-9
        np.testing.assert_allclose(with_fd3["forces"][offset:offset + n] - without["forces"][offset:offset + n],
                                   ref["forces"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(with_fd3["stress"][s] - without["stress"][s], ref["stress"], rtol=0, atol=1e-9)
        offset += n


@native_cuda
@pytest.mark.parametrize("in_run", [False, True], ids=["single", "run"])
def test_native_cuda_follows_a_changing_cell(in_run):
    """One context whose cell grows past the next mesh size and back. Single calculations change the mesh and its FFT
    plans between calls. A run keeps the mesh of its first cell. Both equal the host context at every cell."""
    start = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 4)  # 22.56 Angstrom: 30 points at most 0.8 apart
    start.rattle(0.05, seed=3)
    model = FourierD3(parameters=PBE, backend="native", device="cuda")
    gpu, cpu = model.create_context(start.numbers, 0), model.create_context(start.numbers, "cpu")
    for context in (gpu, cpu):
        context.set_start_cell(np.ascontiguousarray(start.cell.array) if in_run else None)
    n, meshes = len(start), []
    for scale in (1.0, 1.1, 1.0, 1.4, 1.1):
        atoms = start.copy()
        atoms.set_cell(scale * start.cell.array, scale_atoms=True)
        cell, host = np.ascontiguousarray(atoms.cell.array), np.zeros(1 + 3 * n + 9)
        x, p = np.ascontiguousarray(atoms.positions), host.ctypes.data
        cpu.compute_ptr(x.ctypes.data, cell, [True] * 3, p, p + 8, p + 8 * (1 + 3 * n), 0, 0, 0, False)
        pos, out = torch.as_tensor(x, device="cuda"), torch.zeros(1 + 3 * n + 9, dtype=torch.float64, device="cuda")
        q = out.data_ptr()
        gpu.compute_ptr(pos.data_ptr(), cell, [True] * 3, q, q + 8, q + 8 * (1 + 3 * n), 0, 0,
                        torch.cuda.current_stream().cuda_stream, False)
        got = out.cpu().numpy()
        assert abs(got[0] - host[0]) / n < E_TOL
        np.testing.assert_allclose(got[1:1 + 3 * n], host[1:1 + 3 * n], rtol=0, atol=F_TOL)
        np.testing.assert_allclose(got[1 + 3 * n:], host[1 + 3 * n:], rtol=0, atol=S_TOL * atoms.get_volume())
        meshes.append(int(gpu.info["mesh2"]))
        assert meshes[-1] == int(cpu.info["mesh2"])
    assert meshes == ([30, 30, 30, 40, 30] if in_run else [30, 32, 30, 40, 32])

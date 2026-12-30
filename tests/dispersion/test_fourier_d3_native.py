"""Native FourierD3 on the host: the FFT, the decomposition, parity with the torch reference
(``turbomace.FourierD3``, backend="torch") to the float64 accuracy targets, and the opt-in model correction."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from turbomace import FourierD3, _core, load
from turbomace.dispersion import _host_module
from turbomace.fourier_d3 import _decompose

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

PBE = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}
# CONTRIBUTING section 3, exact mode: energy per atom, forces (eV/Angstrom), stress (eV/Angstrom^3)
E_TOL, F_TOL, S_TOL = 1e-10, 1e-9, 1e-10


def _small():
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]])
    positions = np.array([[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5],
                          [2.1, 5.1, 0.9]])
    return Atoms(numbers=[8, 1, 1, 6, 7, 1], positions=positions, cell=cell, pbc=True)


def _rocksalt():
    at = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    at.set_cell(at.cell.array @ np.array([[1, 0.05, 0], [0, 1, 0.03], [0.02, 0, 1]]), scale_atoms=True)
    at.rattle(0.05, seed=3)
    return at


def _native(atoms, model, decomposition=None, node_energy=False):
    """One host-context evaluation; with ``decomposition`` the torch reference's own eigenvectors."""
    ctx = model.create_context(atoms.numbers, "cpu")
    if decomposition is not None:
        ctx.set_decomposition(list(decomposition[1]), list(np.asarray(decomposition[2]).ravel()))
    n = len(atoms)
    e, f, w, ne = np.zeros(1), np.zeros((n, 3)), np.zeros((3, 3)), np.zeros(n)
    pos = np.ascontiguousarray(atoms.positions)
    ctx.compute_ptr(pos.ctypes.data, np.ascontiguousarray(atoms.cell.array), [True] * 3, e.ctypes.data,
                    f.ctypes.data, w.ctypes.data, ne.ctypes.data if node_energy else 0, 0, 0, False)
    return {"energy": e[0], "forces": f, "stress": w / abs(np.linalg.det(atoms.cell.array)), "node_energy": ne,
            "info": ctx.info}


def _assert_parity(ref, got, n):
    assert abs(ref["energy"] - got["energy"]) / n < E_TOL
    np.testing.assert_allclose(got["forces"], ref["forces"], rtol=0, atol=F_TOL)
    np.testing.assert_allclose(got["stress"], ref["stress"], rtol=0, atol=S_TOL)


# ----------------------------------------------------------------------------------------------- the FFT
@pytest.mark.parametrize("dims", [(8, 9, 10), (7, 11, 13), (4, 6, 5), (12, 20, 14)])
def test_host_fft_matches_numpy(dims):
    host = _host_module()
    x = np.random.default_rng(1).normal(size=dims)
    got = np.asarray(host._fourier_d3_rfft3(x)).view(np.complex128).reshape(dims[0], dims[1], dims[2] // 2 + 1)
    ref = np.fft.rfftn(x)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())
    back = np.asarray(host._fourier_d3_irfft3(np.ascontiguousarray(ref).view(np.float64).ravel(), list(dims)))
    np.testing.assert_allclose(back.reshape(dims) / np.prod(dims), x, rtol=0, atol=1e-13)


# ----------------------------------------------------------------------------------------------- decomposition
@pytest.mark.parametrize("numbers", [(1, 6, 7, 8), (11, 17), (29,)])
def test_native_decomposition_matches_numpy(numbers):
    _, lam, v, error = _decompose(numbers, 1e-4, 0)
    native = _host_module()._fourier_d3_setup(np.asarray(numbers, dtype=np.int32), 1e-4, 0)
    assert native["rank"] == len(lam)
    assert native["rank_error"] == pytest.approx(error, rel=1e-6, abs=1e-14)
    vn = np.asarray(native["v"]).reshape(len(numbers), 7, native["rank"])
    expected = np.einsum("xpl,l,yql->xpyq", v, lam, v)  # basis-independent: eigenvectors may differ in sign
    got = np.einsum("xpl,l,yql->xpyq", vn, np.asarray(native["lam"]), vn)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


# ----------------------------------------------------------------------------------------------- parity
@pytest.mark.parametrize("atoms,kwargs", [
    (_small(), dict(mesh=12)),                       # four elements, triclinic, even mesh
    (_small(), dict(mesh=(7, 11, 13), order=4)),     # odd axes (no Nyquist planes), generic radices, order 4
    (_small(), dict(mesh=(8, 9, 10))),               # Nyquist planes on two axes of a triclinic cell
    (_small(), dict(mesh_spacing=0.4)),
    (_rocksalt(), dict()),                           # the paper's mesh table, two elements
], ids=["mesh12", "odd-order4", "nyquist", "spacing", "rocksalt"])
def test_host_matches_torch_reference(atoms, kwargs):
    ref = FourierD3(parameters=PBE, **kwargs).compute(atoms)
    model = FourierD3(parameters=PBE, backend="native", **kwargs)
    decomposition = _decompose(tuple(int(z) for z in np.unique(atoms.numbers)), 1e-4, 0)
    got = _native(atoms, model, decomposition, node_energy=True)
    _assert_parity(ref, got, len(atoms))
    assert got["node_energy"].sum() == pytest.approx(got["energy"], rel=1e-12)
    # the native eigensolver: the same truncated C6 to rounding
    _assert_parity(ref, _native(atoms, model), len(atoms))
    # the standalone native backend
    standalone = model.compute(atoms)
    _assert_parity(ref, standalone, len(atoms))
    assert model.info["mesh"] == FourierD3(parameters=PBE, **kwargs)._mesh_for(len(atoms), atoms.cell.array)


def test_host_table_is_cached_and_results_repeat():
    """The k-space table of a cell is built once; repeated calls agree bit for bit."""
    atoms = _rocksalt()
    model = FourierD3(parameters=PBE, backend="native")
    first = model.compute(atoms)
    second = model.compute(atoms)
    assert model.info["native"]["table_builds"] == 1
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(first[key], second[key])


def test_native_refusals():
    model = FourierD3(parameters=PBE, backend="native", mesh=8)
    slab = _small()
    slab.pbc = [True, True, False]
    with pytest.raises(ValueError, match="fully periodic"):
        model.compute(slab)
    oxygen = Atoms("O2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[5., 6., 7.], pbc=True)
    with pytest.raises(ValueError, match="cn_cutoff=.*must exceed"):
        FourierD3(parameters=PBE, backend="native", cn_cutoff=1.4, mesh=8).compute(oxygen)
    with pytest.raises(ValueError, match="mesh summation"):
        FourierD3(parameters=PBE, backend="native", summation="direct").compute(_small())
    with pytest.raises(ValueError, match="backend"):
        FourierD3(parameters=PBE, backend="jax")


# ----------------------------------------------------------------------------------------------- the model correction
@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(zs=(1, 6, 8)))


def _crystal(seed):
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
    at.rattle(0.05, seed=seed)
    return at


def test_load_adds_native_fourier_d3_on_the_cpu(program):
    fd3 = FourierD3(parameters=PBE, mesh=16)
    tm, base = load(program, device="cpu", dispersion=fd3), load(program, device="cpu")
    batch = [_crystal(0), _crystal(1)]
    with_fd3, without = tm.compute(batch, node_energy=True), base.compute(batch, node_energy=True)
    offset = 0
    for s, at in enumerate(batch):
        ref = FourierD3(parameters=PBE, mesh=16).compute(at)  # the torch reference
        n = len(at)
        assert abs(with_fd3["energy"][s] - without["energy"][s] - ref["energy"]) / n < E_TOL
        np.testing.assert_allclose(with_fd3["forces"][offset:offset + n] - without["forces"][offset:offset + n],
                                   ref["forces"], rtol=0, atol=F_TOL)
        np.testing.assert_allclose(with_fd3["stress"][s] - without["stress"][s], ref["stress"], rtol=0, atol=S_TOL)
        nodes = with_fd3["node_energy"][offset:offset + n] - without["node_energy"][offset:offset + n]
        assert nodes.sum() == pytest.approx(ref["energy"], rel=1e-10)
        offset += n
    slab = _crystal(2)
    slab.pbc = [True, True, False]
    with pytest.raises(ValueError, match="fully periodic"):
        tm.compute(slab)


def test_relax_and_md_take_the_native_correction(program):
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet

    from turbomace.ase import TurboMACECalculator
    from turbomace.md import MD, NVE

    tm = load(program, device="cpu", dispersion=FourierD3(parameters=PBE, mesh=16))
    at = _crystal(4)
    MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(0))
    Stationary(at)
    result = MD(tm, ensemble=NVE(), timestep=0.5).run([at], steps=5)[0]
    ref = at.copy()
    ref.calc = TurboMACECalculator(tm)
    VelocityVerlet(ref, timestep=0.5 * units.fs).run(5)
    np.testing.assert_allclose(result.atoms.positions, ref.positions, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.energy, ref.get_potential_energy(), rtol=0, atol=1e-8)


@pytest.mark.parametrize("driver", ["montecarlo", "barostat", "relaxation"])
def test_a_run_keeps_its_default_mesh_as_the_cell_changes(program, driver):
    """The default mesh of a run is that of its first cell, so the energy has no jumps: a run whose cell grows past the
    next mesh size equals one with that mesh set explicitly. A single calculation of the final cell takes its own."""
    from turbomace.md import MD, NPT, CRescale, Langevin, MonteCarloBarostat
    from turbomace.relax import ExpCell, Relaxation

    atoms = bulk("C", "diamond", a=3.58, cubic=True) * (1, 1, 4)
    atoms.set_atomic_numbers(np.random.default_rng(1).choice((1, 6, 8), size=len(atoms)))
    atoms.rattle(0.02, seed=1)
    results = []
    for options in (dict(), dict(mesh=(16, 16, 18))):
        fd3 = FourierD3(parameters=PBE, **options)
        tm = load(program, device="cpu", dispersion=fd3)
        assert fd3._mesh_for(len(atoms), atoms.cell.array) == (16, 16, 18)
        if driver == "relaxation":
            final = Relaxation(tm, cell=ExpCell(pressure=-1.0)).run([atoms], fmax=1e-3, steps=8)[0]
            trace = [final.energy]
        else:
            barostat = (MonteCarloBarostat(pressure=-200.0, interval=1, max_dv=0.02, adapt=False)
                        if driver == "montecarlo" else CRescale(pressure=-200.0, tau=2000.0))
            final = MD(tm, ensemble=NPT(Langevin(0.01), barostat), timestep=0.5, seed=1, log_interval=1).run(
                [atoms], steps=20, temperature=300.0)[0]
            trace = final.log["energy"]
        results.append((np.asarray(trace), final.atoms.positions, final.atoms.cell.array))
        mesh = tm._dispersion_state.contexts[0].info
        assert [mesh[f"mesh{a}"] for a in range(3)] == [16, 16, 18]
    for got, expected in zip(*results):
        np.testing.assert_array_equal(got, expected)
    tm = load(program, device="cpu", dispersion=FourierD3(parameters=PBE))
    assert FourierD3(parameters=PBE)._mesh_for(len(atoms), final.atoms.cell.array)[2] > 18  # the cell grew that far
    tm.compute(final.atoms)
    assert tm._dispersion_state.contexts[0].info["mesh2"] > 18


def test_a_run_refines_a_mesh_that_becomes_too_coarse(program):
    """The start cell's mesh holds up to 1 Angstrom between points. Then the axis gets a quarter more. An explicit
    ``mesh`` or ``mesh_spacing`` does not read the start cell, and neither does the next single calculation."""
    mesh = _host_module()._fourier_d3_mesh
    default = FourierD3(parameters=PBE)._native_options()
    start = np.diag([12.0, 12.8, 25.6])
    for scale, expected in ((0.7, (16, 16, 32)), (1.0, (16, 16, 32)), (1.24, (16, 16, 32)), (1.26, (16, 20, 40)),
                            (1.6, (20, 30, 50))):
        assert tuple(mesh(default, 100, scale * start, start)) == expected
    spacing = FourierD3(parameters=PBE, mesh_spacing=0.5)._native_options()
    assert mesh(spacing, 100, 1.1 * start, start) == mesh(spacing, 100, 1.1 * start)
    at = _crystal(0)
    tm = load(program, device="cpu", dispersion=FourierD3(parameters=PBE))
    first = tm.compute(at)
    context = tm._dispersion_state.contexts[0]
    context.set_start_cell(4.0 * at.cell.array)
    np.testing.assert_array_equal(tm.compute(at)["forces"], first["forces"])
    with pytest.raises(ValueError, match="cell must be"):
        context.set_start_cell(np.zeros((2, 3)))


def test_compute_torch_takes_the_start_cell_of_each_structure(program):
    """``start_cells`` fixes the mesh of each structure of a batch by its own first cell; other shapes are refused."""
    from turbomace.neighbors import build_graph

    atoms = _crystal(0)
    tm = load(program, device="cpu", dispersion=FourierD3(parameters=PBE))
    g, cells, pbc = build_graph([atoms, atoms], tm.r_max, tm.species_of)
    args = [torch.as_tensor(np.ascontiguousarray(a)) for a in
            (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]

    def run(start_cells):
        return tm.compute_torch(*args, 2, cells=np.stack(cells), pbc=np.stack(pbc), start_cells=start_cells)["energy"]

    first = atoms.cell.array.copy()
    first[2] *= 20.0 / np.linalg.norm(first[2])
    energy = run(np.stack([atoms.cell.array, first]))
    meshes = [[int(c.info[f"mesh{a}"]) for a in range(3)] for c in tm._dispersion_state.contexts]
    assert meshes == [[16, 16, 16], [16, 16, 30]]
    assert energy[0] != energy[1]
    for bad in (atoms.cell.array, np.full((2, 3, 3), np.nan)):
        with pytest.raises(ValueError, match="start_cells must be finite with shape"):
            run(bad)

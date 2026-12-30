"""FourierD3, the reciprocal-space D3(BJ) of arXiv:2607.15103.

No reference code was used: the checks are an independent real-space lattice sum with a continuum tail (exact C6 of
the paper's Eq. 13, no decomposition, no mesh), numerical quadrature of the Fourier transform of the potential, the
paper's stated error of its modified counting function, convergence in the mesh, and finite differences."""

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace import FourierD3, _core
from turbomace.dispersion import _host_module
from turbomace.fourier_d3 import _decompose, fourier_potential

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

BOHR = 0.5291772105638411
HARTREE = 27.211386024367243
PBE = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}  # D3(BJ) PBE, atomic units
K_REF = 12.0  # direct-sum cutoff (1 / Angstrom): the potential's transform is ~1e-8 there


def _atoms(scale=1.0):
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]]) * scale
    positions = np.array([[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5],
                          [2.1, 5.1, 0.9]]) * scale
    return Atoms(numbers=[8, 1, 1, 6, 7, 1], positions=positions, cell=cell, pbc=True)


# -------------------------------------------------------------------------------------------------- the transform
@pytest.mark.parametrize("power", [6, 8])
@pytest.mark.parametrize("radius", [3.0, 6.5])
def test_fourier_potential_matches_quadrature(power, radius):
    from scipy.integrate import quad

    for k in (0.02, 0.3, 1.1, 2.7):
        integral, _ = quad(lambda r: r / (r ** power + radius ** power), 0, np.inf, weight="sin", wvar=k, limlst=200)
        expected = 4 * np.pi / k * integral
        got = float(fourier_potential(torch.tensor(k, dtype=torch.float64), radius, power))
        assert got == pytest.approx(expected, rel=1e-6, abs=1e-9)  # scipy's oscillatory quadrature: ~1e-7
    volume_integral, _ = quad(lambda r: 4 * np.pi * r * r / (r ** power + radius ** power), 0, np.inf)
    assert float(fourier_potential(torch.tensor(0.0, dtype=torch.float64), radius, power)) == pytest.approx(
        volume_integral, rel=1e-8)
    near = float(fourier_potential(torch.tensor(1e-6, dtype=torch.float64), radius, power))
    assert near == pytest.approx(volume_integral, rel=1e-6)


# -------------------------------------------------------------------------------------------- coordination numbers
def test_modified_counting_function_has_the_error_the_paper_states():
    """The paper (II.3): for the median covalent radius (1.31 Angstrom, so a pair radius of 2.62) and R_cut = 6
    Angstrom, the modified function differs from the standard one by at most 0.0025 and its derivative by at most
    0.0020 (the standard function without cutoff)."""
    every = _host_module()._d3_reference_tables(np.arange(1, 95, dtype=np.int32))
    # D3 stores 4/3 of the unscaled covalent radii; their median over H to Pu is close to the paper's 1.31 Angstrom
    assert np.median(np.asarray(every["rcov"]) * 0.75 * BOHR) == pytest.approx(1.31, abs=0.08)
    median = 1.31
    tables = {"rcov": np.array([median / (0.75 * BOHR)])}  # one species with exactly the median radius (bohr, scaled)
    model = FourierD3(parameters=PBE, cn_cutoff=6.0)
    r_grid = np.linspace(1.5, 5.999, 6000)
    pos = torch.zeros(2 * len(r_grid), 3, dtype=torch.float64)
    pos[1::2, 0] = torch.as_tensor(r_grid)
    pos[::2, 0] = torch.arange(len(r_grid)) * 100.0  # far apart pairs: one dimer per r
    pos[1::2, 0] += torch.arange(len(r_grid)) * 100.0
    index = torch.arange(len(r_grid)) * 2
    graph = (torch.stack((index, index + 1), 1).flatten(), torch.stack((index + 1, index), 1).flatten(),
             torch.zeros(2 * len(r_grid), 3, dtype=torch.float64))
    theta = model.coordination_numbers(pos, torch.zeros(3, 3, dtype=torch.float64),
                                       torch.zeros(2 * len(r_grid)).long(), graph, tables)[::2].numpy()
    standard = 1 / (1 + np.exp(-16 * (4 * 2 * median / (3 * r_grid) - 1)))
    assert np.abs(theta - standard).max() == pytest.approx(0.0025, abs=0.0004)
    # the derivative error of the paper is per bohr (0.0037 per Angstrom)
    r_bohr = r_grid / BOHR
    assert np.abs(np.gradient(theta, r_bohr) - np.gradient(standard, r_bohr)).max() == pytest.approx(0.0020, abs=0.0004)
    assert theta[-1] < 1e-6  # smooth vanishing at the cutoff

# ------------------------------------------------------------------------------------------------ decomposition
def test_low_rank_decomposition_meets_its_tolerance_and_is_small():
    for numbers in ((1, 6, 7, 8), (1, 8), (6,)):
        tables, lam, v, error = _decompose(numbers, 1e-4, 0)
        assert error <= 1e-4
        assert len(lam) <= 14
        assert v.shape == (len(numbers), 7, len(lam))
    exact = _decompose((1, 6, 7, 8), 1e-12, 0)
    assert exact[3] <= 1e-12 and len(exact[1]) > len(_decompose((1, 6, 7, 8), 1e-4, 0)[1])
    capped = _decompose((1, 6, 7, 8), 1e-12, 3)
    assert len(capped[1]) == 3 and capped[3] > 1e-4


# ------------------------------------------------------------------------------------- independent lattice sum
def _reference_energy(atoms, rank_tol, rmax_bohr=60.0):
    """Eq. 15 of the paper by direct real-space summation to ``rmax`` plus the continuum tail of the potential, with
    the exact (non-decomposed) C6 of Eq. 13 and the modified coordination numbers: no Fourier transform, no mesh."""
    from scipy.integrate import quad

    numbers = np.asarray(atoms.numbers)
    unique = np.unique(numbers)
    tables = _decompose(tuple(int(z) for z in unique), rank_tol, 0)[0]
    index = np.searchsorted(unique, numbers)
    pos = atoms.positions / BOHR
    cell = np.asarray(atoms.cell) / BOHR
    volume = abs(np.linalg.det(cell))
    rcov = tables["rcov"]
    q = tables["r4r2"]
    nref = tables["nref"].astype(int)
    cn_ref = tables["ref_cn"]
    c6ref = tables["c6"]
    rcut = 6.0 / BOHR
    lengths = np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    n_images = np.ceil(rmax_bohr * lengths).astype(int) + 1
    grid = np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in n_images], indexing="ij")).reshape(3, -1).T
    shifts = grid @ cell
    # modified coordination numbers (Eq. 18)
    n = len(numbers)
    theta = np.zeros(n)
    for i in range(n):
        for j in range(n):
            vec = pos[j] + shifts - pos[i]
            r = np.linalg.norm(vec, axis=1)
            keep = (r > 1e-8) & (r < rcut)
            r = r[keep]
            rc = rcov[index[i]] + rcov[index[j]]
            mid = 0.5 * (0.75 * rc + rcut)
            t = np.where(r > mid, 16 + ((r - mid) / (rcut - r)) ** 2, 16.0)
            theta[i] += (1 / (1 + np.exp(-t * (rc / r - 1)))).sum()

    def c6(i, j):  # Eq. 13
        x, y = index[i], index[j]
        li = np.exp(-4 * (theta[i] - cn_ref[x, :nref[x]]) ** 2)
        lj = np.exp(-4 * (theta[j] - cn_ref[y, :nref[y]]) ** 2)
        return (li[:, None] * lj[None, :] * c6ref[x, y, :nref[x], :nref[y]]).sum() / (li.sum() * lj.sum())

    s6, s8, a1, a2 = PBE["s6"], PBE["s8"], PBE["a1"], PBE["a2"]
    energy = 0.0
    for i in range(n):
        for j in range(n):
            kappa = 3 * q[index[i]] * q[index[j]]
            radius = a1 * np.sqrt(kappa) + a2
            vec = pos[j] + shifts - pos[i]
            r = np.linalg.norm(vec, axis=1)
            r = r[(r > 1e-8) & (r <= rmax_bohr)]
            phi = s6 / (r ** 6 + radius ** 6) + s8 * kappa / (r ** 8 + radius ** 8)
            tail = quad(lambda x: 4 * np.pi * x * x * (s6 / (x ** 6 + radius ** 6) + s8 * kappa / (x ** 8 + radius ** 8)),
                        rmax_bohr, np.inf)[0] / volume
            energy += -0.5 * c6(i, j) * (phi.sum() + tail)
    return energy * HARTREE


def test_direct_sum_matches_an_independent_real_space_sum():
    atoms = _atoms()
    model = FourierD3(parameters=PBE, summation="direct", k_cut=K_REF, rank_tol=1e-12)
    energy = model.compute(atoms, forces=False, stress=False)["energy"]
    assert model.info["rank_error"] <= 1e-12
    # the lattice sum to 60 bohr plus a continuum tail is itself good to a few 1e-6
    assert energy == pytest.approx(_reference_energy(atoms, 1e-12), rel=2e-5)


def test_default_low_rank_error_is_the_decomposition_error():
    atoms = _atoms()
    tight = FourierD3(parameters=PBE, summation="direct", k_cut=K_REF, rank_tol=1e-12).compute(atoms, False, False)
    loose = FourierD3(parameters=PBE, summation="direct", k_cut=K_REF).compute(atoms, False, False)
    assert abs(loose["energy"] - tight["energy"]) < 1e-3 * abs(tight["energy"])


# ------------------------------------------------------------------------------------------- mesh convergence
def test_mesh_converges_to_the_direct_sum():
    atoms = _atoms()
    reference = FourierD3(parameters=PBE, summation="direct", k_cut=K_REF).compute(atoms)
    errors = []
    for mesh in (12, 20, 32, 48):
        result = FourierD3(parameters=PBE, mesh=mesh, order=6).compute(atoms)
        errors.append((abs(result["energy"] - reference["energy"]),
                       np.abs(result["forces"] - reference["forces"]).max(),
                       np.abs(result["stress"] - reference["stress"]).max()))
    errors = np.array(errors)
    # algebraic convergence down to the direct sum's own cutoff error (~1e-9 eV): 12 -> 20 -> 32 improve every quantity
    assert (np.diff(errors[:3], axis=0) < 0).all(), errors
    assert errors[0, 0] > 100 * errors[2, 0] and errors[0, 1] > 100 * errors[2, 1]
    assert errors[-1, 0] < 1e-5 * abs(reference["energy"])
    assert errors[-1, 1] < 1e-5 * np.abs(reference["forces"]).max()
    assert errors[-1, 2] < 1e-4 * np.abs(reference["stress"]).max()


@pytest.mark.parametrize("backend", ["torch", "native"])
def test_default_mesh_resolves_a_stack_of_cells(backend):
    """Eight graphite cells along c have eight times the energy of one, and its stress. With 16 points along the
    53.6 Angstrom axis they differed by 3.8 meV/atom and 0.5 GPa."""
    a, c = 2.46, 6.7
    unit = Atoms("C4", scaled_positions=[[0, 0, 0.25], [0, 0, 0.75], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]],
                 cell=[[a, 0, 0], [-a / 2, a * 3 ** 0.5 / 2, 0], [0, 0, c]], pbc=True)
    model = FourierD3(parameters=PBE, backend=backend)
    one, eight = model.compute(unit), model.compute(unit * (1, 1, 8))
    assert model.info["mesh"] == (16, 16, 72)
    assert eight["energy"] / 32 == pytest.approx(one["energy"] / 4, abs=1e-4)
    np.testing.assert_allclose(eight["stress"], one["stress"], rtol=0, atol=1e-4)  # 0.016 GPa


def test_mesh_spreading_keeps_at_most_one_rank_vector_per_atom_and_site():
    atoms = _atoms()  # four elements, with overlapping stencils and repeated hydrogen sites
    model = FourierD3(parameters=PBE, mesh=(8, 9, 10), order=6)
    sites_per_atom = model.order ** 3
    spread_rows = len(atoms) * sites_per_atom
    saved_sizes = []

    def record(tensor):
        if tensor.is_floating_point() and (tensor.shape[:1] == (spread_rows,)
                                           or tensor.shape[:2] == (len(atoms), sites_per_atom)):
            saved_sizes.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        model.compute(atoms, forces=True, stress=True)
    assert max(saved_sizes, default=0) <= spread_rows * model.info["rank"]


def test_fft_input_is_contiguous(monkeypatch):
    """A permuted grid corrupted the heap in PyTorch's CPU FFT (2.8.0 and 2.15.0, mesh 13 x 13 x 201). Whether that
    aborts the process depends on the run, so check the layout."""
    layouts = []
    fftn = torch.fft.fftn

    def record(grid, **kwargs):
        layouts.append(grid.is_contiguous())
        return fftn(grid, **kwargs)

    monkeypatch.setattr(torch.fft, "fftn", record)
    FourierD3(parameters=PBE, mesh=(8, 9, 10)).compute(_atoms())
    assert layouts == [True]


# ------------------------------------------------------------------------------------- finite differences
@pytest.mark.parametrize("kwargs", [dict(summation="direct", k_cut=K_REF), dict(mesh=24, order=6)],
                         ids=["direct", "mesh"])
def test_forces_and_stress_match_finite_differences(kwargs):
    atoms = _atoms()
    model = FourierD3(parameters=PBE, **kwargs)
    result = model.compute(atoms)
    h = 1e-4
    fd = np.zeros_like(atoms.positions)
    for i in (0, 3, 5):
        for k in range(3):
            e = []
            for sign in (1, -1):
                moved = atoms.copy()
                moved.positions[i, k] += sign * h
                e.append(model.compute(moved, forces=False, stress=False)["energy"])
            fd[i, k] = -(e[0] - e[1]) / (2 * h)
    for i in (0, 3, 5):
        np.testing.assert_allclose(result["forces"][i], fd[i], atol=2e-7, rtol=2e-5)
    volume = abs(np.linalg.det(atoms.cell.array))
    fd_stress = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            e = []
            for sign in (1, -1):
                eps = np.zeros((3, 3))
                eps[a, b] = eps[b, a] = sign * 1e-5 / (1 if a == b else 2)
                strained = atoms.copy()
                strained.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
                e.append(model.compute(strained, forces=False, stress=False)["energy"])
            fd_stress[a, b] = fd_stress[b, a] = (e[0] - e[1]) / (2e-5) / volume
    np.testing.assert_allclose(result["stress"], fd_stress, atol=2e-7, rtol=2e-4)


# ------------------------------------------------------------------------------------- configuration and refusals
def test_mesh_spacing_configuration():
    model = FourierD3(parameters=PBE, mesh_spacing=1.65)
    cell = np.array([[6.1, 0, 0], [4.1, 5.3, 0], [1, 3.5, 8.2]])
    assert model._mesh_for(6, cell) == (4, 5, 6)
    assert model._mesh_for(6, 0.5 * cell) == (4, 4, 4)
    for options in (dict(mesh=8, mesh_spacing=1), dict(summation="direct", mesh_spacing=1),
                    dict(mesh_spacing=0), dict(mesh_spacing=np.nan)):
        with pytest.raises(ValueError, match="mesh_spacing"):
            FourierD3(parameters=PBE, **options)


def test_default_mesh_follows_long_axes():
    """At least the paper's points for the atom count, and at most 0.8 Angstrom between points along any vector."""
    native = _host_module()._fourier_d3_mesh
    model = FourierD3(parameters=PBE)
    for count, lengths, mesh in ((100, (5.0, 12.7, 12.9), (16, 16, 18)), (100, (2.46, 30.0, 53.6), (16, 40, 72)),
                                 (1000, (25.0, 26.0, 100.0), (32, 36, 128)), (50000, (90.0, 100.0, 103.0), (128, 128, 144))):
        cell = np.diag(lengths)
        assert model._mesh_for(count, cell) == mesh
        assert tuple(native(model._native_options(), count, cell)) == mesh
    sheared = np.array([[2.46, 0.0, 0.0], [0.0, 2.46, 0.0], [30.0, 0.0, 40.0]])  # the length of the vector counts
    assert model._mesh_for(4, sheared) == tuple(native(model._native_options(), 4, sheared)) == (16, 16, 64)


def test_mesh_spacing_matches_an_explicit_mesh():
    atoms = _atoms()
    atoms.set_cell([[6.1, 0, 0], [4.1, 5.3, 0], [1, 3.5, 8.2]], scale_atoms=True)
    model = FourierD3(parameters=PBE, mesh_spacing=1.65)
    resolved = model.compute(atoms)
    assert model.info["mesh"] == (4, 5, 6)
    fixed = FourierD3(parameters=PBE, mesh=(4, 5, 6)).compute(atoms)
    for quantity in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(resolved[quantity], fixed[quantity])


def test_coordination_skin_matches_fresh_graph_through_motion_and_strain():
    atoms = Atoms("OHN", positions=[[0, 0, 0], [5.9375, 0, 0], [4., .5, 0]], cell=[8., 7., 6.], pbc=True)
    options = dict(parameters=PBE, cn_cutoff=2., mesh=(8, 8, 8))
    cached, fresh = FourierD3(**options, skin=.5), FourierD3(**options)

    def compare(rebuild):
        a, b = cached.compute(atoms), fresh.compute(atoms)
        assert cached.info["cn_rebuilt"] == rebuild
        for key in ("energy", "forces", "stress"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-11, atol=1e-12)

    compare(True)
    atoms.positions[1, 0] = 6.  # the periodic O-H distance is exactly the cutoff
    compare(False)
    atoms.positions[1, 0] += .0625
    compare(False)
    atoms.set_cell([[8., .04, 0], [0., 7., 0], [0., 0., 6.]], scale_atoms=True)
    compare(False)
    atoms.positions[1, 0] += .5
    compare(True)
    atoms.numbers[2] = 9
    compare(True)


def test_coordination_cutoff_must_exceed_scaled_oxygen_pair_radius():
    tables = _decompose((8,), 1e-4, 0)[0]
    pair_radius = 2 * float(np.asarray(tables["rcov"])[0]) * BOHR
    atoms = Atoms("O2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[5., 6., 7.], pbc=True)
    for cutoff in (1.4, pair_radius):
        model = FourierD3(parameters=PBE, cn_cutoff=cutoff, mesh=8)
        with pytest.raises(ValueError, match="cn_cutoff=.*must exceed the largest D3-scaled pair radius"):
            model.compute(atoms)

    # Retain both directed edges across the cutoff as if they were stored in a skin.
    cutoff = pair_radius + 0.1
    model = FourierD3(parameters=PBE, cn_cutoff=cutoff)
    graph = (torch.tensor([0, 1]), torch.tensor([1, 0]), torch.zeros((2, 3), dtype=torch.float64))
    for r in (cutoff - 1e-5, cutoff, cutoff + 1e-5):
        pos = torch.tensor([[0., 0., 0.], [r, 0., 0.]], dtype=torch.float64, requires_grad=True)
        cn = model.coordination_numbers(pos, torch.zeros((3, 3), dtype=pos.dtype),
                                        torch.zeros(2, dtype=torch.long), graph, tables)
        grad, = torch.autograd.grad(cn.sum(), pos)
        torch.testing.assert_close(cn, torch.zeros_like(cn), rtol=0, atol=1e-12)
        torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", ["torch", "native"])
def test_damping_radii_must_be_positive(backend):
    """The transform assumes ``a1 sqrt(3 Q_X Q_Y) + a2 > 0``. With a2 = -5 the energy of diamond was -4e26 eV."""
    diamond = Atoms("C2", scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
                    cell=1.785 * (1 - np.eye(3)), pbc=True)
    for a1, a2 in ((0.0, -5.0), (0.0, 0.0), (-1.0, 1.0)):
        with pytest.raises(ValueError, match="positive damping radii.* elements 6 and 6"):
            FourierD3(parameters=dict(PBE, a1=a1, a2=a2), backend=backend).compute(diamond)
    # one positive term can outweigh a negative one, and only the elements of the structure count
    mixed = FourierD3(parameters=dict(PBE, a1=1.0, a2=-3.5), backend=backend)
    assert np.isfinite(mixed.compute(diamond)["energy"])
    hydride = Atoms("CH", positions=[[0, 0, 0], [1.1, 0, 0]], cell=[6.0, 6.0, 6.0], pbc=True)
    with pytest.raises(ValueError, match="positive damping radii.* elements 1 and 1"):
        mixed.compute(hydride)


def test_refusals_options_and_diagnostics():
    atoms = _atoms()
    model = FourierD3(method="pbe", mesh=16)
    assert model.parameters == {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}
    model.compute(atoms, forces=False, stress=False)
    assert model.info["mesh"] == (16, 16, 16) and model.info["rank"] >= 1 and model.info["rank_error"] <= 1e-4
    assert model.info["cn_edges"] > 0 and model.info["order"] == 6
    slab = atoms.copy()
    slab.pbc = [True, True, False]
    with pytest.raises(ValueError, match="fully periodic"):
        model.compute(slab)
    singular = atoms.copy()
    singular.cell = np.zeros((3, 3))
    with pytest.raises(ValueError, match="nonsingular"):
        model.compute(singular)
    for bad in (dict(), dict(method="nope"), dict(method="pbe", parameters=PBE), dict(parameters={"s6": 1.0}),
                dict(method="pbe", summation="x"), dict(method="pbe", order=5), dict(method="pbe", mesh=2),
                dict(method="pbe", cn_cutoff=0), dict(method="pbe", device="mps"), dict(method="pbe", k_cut=-1.0)):
        with pytest.raises(ValueError):
            FourierD3(**bad)
    for count, size in ((100, 16), (1000, 32), (10000, 64), (50000, 128)):
        assert FourierD3(method="pbe")._mesh_for(count, atoms.cell.array) == (size,) * 3

"""Force constants at any wave vector from the primitive-cell graph (turbomace.bloch, #783)."""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.data import covalent_radii

from support.helpers import make_model
from support.model_cases import VARIANTS, variant_export
from turbomace import load
from turbomace.bloch import BlochHessian, dynamical_matrices, force_constants, gamma_limit
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.phonons import Phonons
from turbomace.reference.executor import ReferenceExecutor


def triclinic():
    """Three atoms of three elements in a skewed cell shorter than the cutoff (4.5 A): many images of each pair."""
    return Atoms("HCO", positions=[[0.1, 0.2, 0.0], [1.3, 0.4, 0.9], [0.6, 1.6, 1.8]],
                 cell=[[2.9, 0.1, 0.2], [0.4, 3.1, -0.1], [0.3, 0.2, 2.7]], pbc=True)


def graph(program, atoms):
    numbers = [int(z) for z in program.meta["atomic_numbers"]]
    return build_graph([atoms], float(program.meta["r_max"]),
                       lambda zs: np.array([numbers.index(int(z)) for z in zs], np.int32))[0]


def supercell_hessian(program, sc):
    g = graph(program, sc)
    ex = ReferenceExecutor(program, dtype=torch.float64)
    x = torch.tensor(g.positions, dtype=torch.float64, requires_grad=True)
    edges = torch.stack([torch.as_tensor(g.sender, dtype=torch.long), torch.as_tensor(g.receiver, dtype=torch.long)])
    e = ex.energy(x, torch.as_tensor(g.species, dtype=torch.long), edges, torch.as_tensor(g.shifts), 
                  torch.zeros(len(sc), dtype=torch.long), 1).sum()
    grad, = torch.autograd.grad(e, x, create_graph=True)
    m = 3 * len(sc)
    rows = [torch.autograd.grad(grad.reshape(-1), x, grad_outputs=torch.eye(m, dtype=torch.float64)[j],
                                retain_graph=True)[0].reshape(-1) for j in range(m)]
    return torch.stack(rows, 1).numpy()


def fourier(H, prim, sc, q, sign=1):
    """``sum_R Phi(a 0, b R) exp(sign 2 pi i q.R)`` from a commensurate supercell's Hessian."""
    n = len(prim)
    inv = np.linalg.inv(prim.cell.array)
    out = np.zeros((3 * n, 3 * n), complex)
    for b2 in range(len(sc)):
        b = b2 % n
        phase = np.exp(sign * 2j * np.pi * q @ np.rint((sc.positions[b2] - prim.positions[b]) @ inv))
        out[:, 3 * b:3 * b + 3] += H[: 3 * n, 3 * b2:3 * b2 + 3] * phase
    return out


@pytest.mark.parametrize("variant", ["residual", "density", "agnesi_zbl", "att_mixed", "nonlinear_mixed"])
def test_force_constants_equal_the_fourier_sum_of_a_supercell_hessian(variant):
    """At commensurate wave vectors Phi(q) equals the Fourier sum of the supercell Hessian, for a three-element
    triclinic cell with many images per pair; the opposite phase convention does not."""
    program = variant_export(variant)
    prim = triclinic()
    qs = np.array([[0.5, 1 / 3, 0.0], [0.0, 2 / 3, 0.5], [0.5, 0.0, 0.5]])
    sc = prim.repeat((2, 3, 2))
    H = supercell_hessian(program, sc)
    phi = force_constants(program, prim, qs, method="copies")
    # The tangent path uses one primal, no copies per q. Check complex
    # directions across batches that split both the seed and wave-vector axes.
    op = BlochHessian(program, prim, qs, method="tangent", batch_size=4)
    assert op._positions.shape == (len(prim), 3)
    rng = np.random.default_rng(54)
    v = rng.normal(size=(3, 9, 2)) + 1j * rng.normal(size=(3, 9, 2))
    np.testing.assert_allclose(op.matvec(v), phi @ v, rtol=1.e-11, atol=1.e-11)
    for q, p in zip(qs, phi):
        ref = fourier(H, prim, sc, q)
        scale = np.abs(ref).max()
        assert np.abs(p - ref).max() <= 1e-11 * scale, variant
    assert np.abs(phi[0] - fourier(H, prim, sc, qs[0], sign=-1)).max() > 1e-3 * scale


def test_symmetries_relabelling_and_matrix_action():
    """Hermitian, Phi(-q) = conj Phi(q), the acoustic sum rule at Gamma; relabelling the basis permutes the blocks;
    the matrix action on complex vectors (one set or per q-point) equals the matrices; float32 agrees."""
    program = variant_export("residual")
    prim = triclinic()
    qs = np.array([[0.0, 0.0, 0.0], [0.13, -0.27, 0.41], [-0.13, 0.27, -0.41]])
    bh = BlochHessian(program, prim, qs)
    phi = bh.matrices()
    scale = np.abs(phi).max()
    np.testing.assert_allclose(phi[2], phi[1].conj(), atol=1e-12 * scale)
    gamma = phi[0].reshape(3, 3, 3, 3)
    assert np.abs(gamma.sum(axis=2)).max() < 1e-11 * scale  # rigid translation costs nothing
    assert np.abs(phi[0].imag).max() < 1e-12 * scale
    order = [2, 0, 1]
    moved = force_constants(program, prim[order], qs[1:2])[0]
    perm = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in order])
    np.testing.assert_allclose(moved, phi[1][np.ix_(perm, perm)], atol=1e-12 * scale)
    rng = np.random.default_rng(0)
    v = rng.normal(size=(9, 2)) + 1j * rng.normal(size=(9, 2))
    np.testing.assert_allclose(bh.matvec(v), phi @ v, atol=1e-11 * scale)
    per_q = rng.normal(size=(3, 9)) + 1j * rng.normal(size=(3, 9))
    np.testing.assert_allclose(bh.matvec(per_q)[..., 0], np.einsum("qab,qb->qa", phi, per_q), atol=1e-11 * scale)
    phi32 = BlochHessian(program, prim, qs, dtype=torch.float32).matrices()
    assert np.abs(phi32 - phi).max() < 1e-3 * scale


def test_square_wavevector_batch_still_builds_all_columns():
    """When nq == 3n a 2-D input means one vector per q. The identity needs an explicit q axis."""
    at = Atoms("C", positions=[[0., 0., 0.]], cell=[2.6, 2.8, 3.2], pbc=True)
    qs = [[.12, 0., 0.], [.1, .22, -.3], [0., .25, .31]]
    hessian = BlochHessian(variant_export("residual"), at, qs)
    columns = hessian.matvec(np.eye(3)[None])
    assert columns.shape == (3, 3, 3) and np.linalg.norm(columns) > 1.e-8
    np.testing.assert_allclose(hessian.matrices(), columns, rtol=0, atol=1.e-11)
    np.testing.assert_allclose(hessian.matvec(np.eye(3))[..., 0], columns[np.arange(3), :, np.arange(3)],
                               rtol=0, atol=1.e-11)


def test_tangent_reuses_the_force_graph_for_different_directions():
    at = triclinic()
    qs = np.array([[.123, .45, .1], [.4, .25, .1]])
    program = variant_export("residual")
    ref = BlochHessian(program, at, qs, method="copies")
    bh = BlochHessian(program, at, qs, method="tangent", batch_size=3)
    assert bh.energy == pytest.approx(ref.energy, abs=1.e-12)
    phi = ref.matrices()
    v = np.eye(9, 2) + 1j * np.eye(9, 2)[::-1]
    np.testing.assert_allclose(bh.matvec(v), phi @ v, atol=1.e-11)
    np.testing.assert_array_equal(bh.matvec(np.zeros(9)), np.zeros((2, 9, 1)))
    np.testing.assert_allclose(bh.matrices(), phi, atol=1.e-11)
    np.testing.assert_allclose(bh.matvec(v[:, 0])[..., 0], phi @ v[:, 0], atol=1.e-11)
    op32 = BlochHessian(program, at, qs, method="tangent", dtype=torch.float32, batch_size=1)
    np.testing.assert_allclose(op32.matvec(v), phi @ v, atol=1.e-4 * np.abs(phi).max())
    for opts, key in [({"method": "other"}, "method"), ({"batch_size": 0}, "batch_size")]:
        with pytest.raises(ValueError, match=key):
            BlochHessian(program, at, qs, **opts)


def test_dynamical_matrices_and_refusals():
    """Mass weighting and phonon energies (three zero modes at Gamma, negative for an unstable mode); structures and
    programs the method does not cover are refused."""
    program = variant_export("residual")
    prim = triclinic()
    qs = [[0, 0, 0], [0.25, 0.1, -0.3]]
    D, energies = dynamical_matrices(program, prim, qs)
    phi = force_constants(program, prim, qs)
    w = np.repeat(prim.get_masses() ** -0.5, 3)
    np.testing.assert_allclose(D, phi * np.outer(w, w)[None], atol=1e-12 * np.abs(D).max())
    eig = np.linalg.eigvalsh(D)
    np.testing.assert_allclose(np.sign(energies) * energies ** 2,
                               eig * (energies[np.abs(eig) > 0].ravel()[0] ** 2 /
                                      np.abs(eig[np.abs(eig) > 0]).ravel()[0]), rtol=1e-9, atol=1e-12)
    assert np.sort(np.abs(energies[0]))[:3].max() < 1e-6 * np.abs(energies).max()
    D2, _ = dynamical_matrices(program, prim, qs, masses=2 * prim.get_masses(), method="tangent")
    for masses in ([1.], [1., 2., 0.], [1., np.nan, 2.]):
        with pytest.raises(ValueError, match="masses"):
            dynamical_matrices(program, prim, qs, masses=masses)
    np.testing.assert_allclose(D2, D / 2, atol=1e-12 * np.abs(D).max())
    with pytest.raises(ValueError, match="periodic"):
        BlochHessian(program, Atoms("HC", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=[1, 1, 0]), qs)
    with pytest.raises(ValueError, match="qpoints"):
        BlochHessian(program, prim, [[0, 0]])
    with pytest.raises(ValueError, match="elements"):
        BlochHessian(program, Atoms("Si2", positions=[[0, 0, 0], [1, 1, 1]], cell=[3, 3, 3], pbc=True), qs)
    with pytest.raises(NotImplementedError, match="head"):
        BlochHessian(variant_export("bias_readout_multihead", heads="all"), prim, qs)
    with pytest.raises(NotImplementedError, match="ops"):
        BlochHessian(variant_export("embedding"), prim, qs)
    with pytest.raises(ValueError, match="vectors"):
        BlochHessian(program, prim, qs).matvec(np.ones(4))


def nonlinear(apply_cutoff):
    return export_model(make_model(**VARIANTS["nonlinear"], apply_cutoff=apply_cutoff))


@pytest.mark.parametrize("variant, cutoff", [("residual", "r_max"), ("density", "r_max"), ("agnesi_zbl", "r_max"),
                                             ("agnesi_zbl", "ZBL"), ("att_mixed", "r_max"), ("nonlinear", "r_max")])
def test_force_constants_are_continuous_at_the_cutoffs(variant, cutoff):
    """Scaling the cell takes a pair across the cutoff of the messages or of the pair repulsion. Phi(q) then changes by
    as much as over the same step inside it."""
    program = nonlinear(False) if variant == "nonlinear" else variant_export(variant)
    a, b, image, r = (0, 1, [1, 0, 0], 4.5) if cutoff == "r_max" else (1, 2, [0, 0, 0], sum(covalent_radii[[6, 8]]))

    def phi(program, eps):
        prim = triclinic()
        distance = np.linalg.norm(prim.positions[b] + image @ prim.cell.array - prim.positions[a])
        prim.set_cell(prim.cell.array * r * (1 + eps) / distance, scale_atoms=True)
        return len(graph(program, prim).sender), force_constants(program, prim, [[0.13, -0.27, 0.41]])[0]

    def steps(program):
        (n, first), (inside, before), (outside, after) = (phi(program, eps) for eps in (-3e-6, -1e-6, 1e-6))
        assert n == inside == outside + (2 if cutoff == "r_max" else 0)
        return np.abs(before - first).max(), np.abs(after - before).max()

    within, across = steps(program)
    assert 0.8 * within < across < 1.2 * within
    if variant == "nonlinear":  # with apply_cutoff=True mace-torch lets this block's weights and energy step there
        within, across = steps(nonlinear(True))
        assert across > 100 * within


@pytest.mark.parametrize("variant", ["residual", "density", "agnesi_zbl"])
def test_finite_differences_of_the_engine_converge_to_these(variant):
    """With exact radial functions the gap falls with delta^2. Splines leave a floor that falls with their tolerance,
    however small the displacements: their knots make no step in the forces."""
    program, prim = variant_export(variant), triclinic()
    ref = force_constants(program, prim, [[0, 0, 0]])[0].real

    def gap(delta, **options):
        out = Phonons(load(program, precision="fp64", **options), supercell=(1, 1, 1), delta=delta, method="standard",
                      symmetrize=0, acoustic=False).run(prim)
        return np.abs(out.get_force_constants()[0] - ref).max() / np.abs(ref).max()

    coarse, fine = gap(1e-3, radial="exact"), gap(1e-4, radial="exact")
    assert fine < 3e-7 and coarse == pytest.approx(100 * fine, rel=0.02)
    assert max(gap(delta) for delta in (1e-3, 1e-4, 1e-5)) < 1e-4
    assert gap(1e-5, spline_tol=1e-11) < 3e-7


def test_polar_limit_at_gamma():
    """The dipole-dipole term of q -> 0 in SI units, added to Phi(0); the engine's phonons have the same limit."""
    program, prim = variant_export("residual"), triclinic()
    prim.set_masses([2.0, 12.0, 18.0])
    direction = np.array([1.0, 2.0, -1.0])
    becs = np.random.default_rng(1).normal(size=(3, 3, 3))
    becs -= becs.mean(axis=0)
    eps = np.array([[3.1, 0.3, -0.6], [0.3, 2.1, 0.2], [-0.6, 0.2, 4.2]])
    response = dict(becs=becs, dielectric=eps)
    energies, modes = gamma_limit(program, prim, direction, modes=True, method="tangent", **response)
    projected = np.einsum("a,iab->ib", direction, becs).ravel()
    phi = force_constants(program, prim, [[0, 0, 0]])[0].real
    dipole = units._e * 1e10 / (units._eps0 * prim.get_volume() * (direction @ eps @ direction))  # eV/A^2/e^2
    phi += dipole * np.outer(projected, projected)
    w = np.repeat(prim.get_masses() ** -0.5, 3)
    squared, scale = np.linalg.eigvalsh(phi * np.outer(w, w)), units._hbar * 1e10 / np.sqrt(units._e * units._amu)

    def compare(values, reference, tolerance):  # squared: the zero modes are those of a sum of rounded forces
        np.testing.assert_allclose(values * np.abs(values) / scale ** 2, reference,
                                   atol=tolerance * np.abs(reference).max(), rtol=0)

    compare(energies, squared, 1e-9)
    u = modes.reshape(9, 9).T
    np.testing.assert_allclose(phi @ u, u / w[:, None] ** 2 * squared, atol=1e-9 * np.abs(phi @ u).max())
    np.testing.assert_allclose((u / w[:, None]).T @ (u / w[:, None]), np.eye(9), atol=1e-12)
    compare(gamma_limit(program, prim, -7 * direction, **response), squared, 1e-9)
    D, bare = dynamical_matrices(program, prim, [[0, 0, 0]])
    assert np.abs(energies - bare[0]).max() > 0.01  # eV
    compare(gamma_limit(program, prim, direction, becs=0 * becs, dielectric=eps), np.linalg.eigvalsh(D[0]), 1e-9)
    out = Phonons(load(program, radial="exact", precision="fp64"), supercell=(1, 1, 1), delta=1e-3).run(prim)
    compare(out.gamma_limit(direction, **response), squared, 1e-5)
    with pytest.raises(ValueError, match="sum rule"):
        gamma_limit(program, prim, direction, becs=becs + 0.1, dielectric=eps)
    with pytest.raises(ValueError, match="nonzero"):
        gamma_limit(program, prim, [0, 0, 0], **response)
    prim.info["charge"] = 1.0
    with pytest.raises(ValueError, match="neutral"):
        gamma_limit(program, prim, direction, **response)



@pytest.mark.parametrize("method", ["copies", "tangent"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reciprocal_lattice_equivalence(method, dtype):
    """The same physical wave vector in a different zone must give the same product."""
    q = np.array([.125, -.25, .375])
    # Exactly representable fractions, even in the last zone in fp64.
    qs = [q + [i, -3*i, 2*i] for i in (0, 1, 4096, 2**20, 2**35)]
    v = np.arange(1, 10) * (.05 + .1j)
    hessian = BlochHessian(variant_export("residual"), triclinic(), qs, dtype=dtype, method=method)
    result = hessian.matvec(v)
    assert np.linalg.norm(result[0]) > 1.e-6
    tol = 3.e-6 if dtype == torch.float32 else 2.e-12
    assert np.abs(result[1:] - result[0]).max() <= tol * np.abs(result[0]).max()


@pytest.mark.parametrize("method", ["copies", "tangent"])
def test_image_choice_changes_only_the_basis_phase(method):
    p, cell = variant_export("residual"), triclinic()
    q = np.array([[.13, -.32, .5], [0., .5, -.5]])
    old = force_constants(p, cell, q, method=method)
    translations = np.array([[1, -2, 3], [0, 0, 0], [-3, 4, 1]])
    cell.positions += translations @ cell.cell.array
    new = force_constants(p, cell, q, method=method)
    phase = np.repeat(np.exp(2j*np.pi * (q @ translations.T)), 3, axis=1)
    np.testing.assert_allclose(new, phase[:, :, None] * old * phase[:, None, :].conj(), atol=1.e-11)
    assert np.abs(new[1].imag).max() < 1.e-12



@pytest.mark.parametrize("method", ["copies", "tangent"])
def test_shared_rectangular_directions_when_wave_and_coordinate_counts_match(method):
    a = Atoms("C", positions=[[0., 0., 0.]], cell=[2.6, 2.8, 3.2], pbc=True)
    q = [[.12, 0., 0.], [.1, .22, -.3], [0., .25, .31]]
    hessian = BlochHessian(variant_export("residual"), a, q, method=method)
    phi = hessian.matrices()
    for k in (1, 2, 5):
        directions = np.arange(3*k).reshape(3, k) + .25j
        np.testing.assert_allclose(hessian.matvec(directions), phi @ directions, atol=1.e-11)
    # An actual square input keeps the existing per-q convention.
    np.testing.assert_allclose(hessian.matvec(np.eye(3)), phi @ np.eye(3)[:, :, None], atol=1.e-11)


@pytest.mark.parametrize("method", ["copies", "tangent"])
def test_derivatives_inside_inference_and_no_grad(tmp_path, method):
    program = variant_export("residual")
    path = tmp_path / "local.tmace"
    program.save(str(path))
    v = np.arange(9) + .25j
    args = (triclinic(), [[.5, .25, .125]])
    expected = BlochHessian(program, *args, method=method).matvec(v)
    for mode in (torch.no_grad, torch.inference_mode):
        with mode():
            hessian = BlochHessian(path, *args, method=method)
            np.testing.assert_allclose(hessian.matvec(v), expected, atol=1.e-11)
            assert not torch.is_grad_enabled()
        np.testing.assert_allclose(hessian.matvec(v), expected, atol=1.e-11)

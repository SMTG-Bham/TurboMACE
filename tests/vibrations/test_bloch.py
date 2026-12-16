"""Force constants at any wave vector from the primitive-cell graph (turbomace.bloch, #783)."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.model_cases import variant_export
from turbomace.bloch import BlochHessian, dynamical_matrices, force_constants
from turbomace.neighbors import build_graph
from turbomace.reference.executor import ReferenceExecutor


def triclinic():
    """Three atoms of three elements in a skewed cell shorter than the cutoff (4.5 A): many images of each pair."""
    return Atoms("HCO", positions=[[0.1, 0.2, 0.0], [1.3, 0.4, 0.9], [0.6, 1.6, 1.8]],
                 cell=[[2.9, 0.1, 0.2], [0.4, 3.1, -0.1], [0.3, 0.2, 2.7]], pbc=True)


def supercell_hessian(program, sc):
    numbers = [int(z) for z in program.meta["atomic_numbers"]]
    g, _, _ = build_graph([sc], float(program.meta["r_max"]),
                          lambda zs: np.array([numbers.index(int(z)) for z in zs], np.int32))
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
    phi = force_constants(program, prim, qs)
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
    D2, _ = dynamical_matrices(program, prim, qs, masses=2 * prim.get_masses())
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

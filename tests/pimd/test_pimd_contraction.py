"""Ring-polymer contraction operator (#137): ``contraction``, ``contract`` and ``expand_forces``.

Contraction is trigonometric interpolation of the bead path by its ``P2`` lowest normal modes, evaluated at the
contracted beads (Markland and Manolopoulos, J. Chem. Phys. 129, 024105 (2008)). Checked here: identity at
``P2 = P``, the centroid at ``P2 = 1``, exact reproduction of a path made of the kept modes only, the kept modes
in normal-mode space, the centroid kept at every ``P2``, and the force map as the exact gradient of the contracted
potential.
"""

import numpy as np
import pytest
import torch

from turbomace.pimd.normal_modes import contract, contraction, expand_forces, transform

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("P", [1, 2, 3, 4, 5, 8, 16, 32])
def test_contraction_to_all_beads_is_the_identity(P):
    np.testing.assert_allclose(contraction(P, P), np.eye(P), atol=1e-13)


@pytest.mark.parametrize("P", [1, 4, 7, 32])
def test_contraction_to_one_bead_is_the_centroid(P):
    rng = np.random.default_rng(P)
    q = torch.as_tensor(rng.normal(size=(P, 5, 3)))
    T = torch.as_tensor(contraction(P, 1))
    torch.testing.assert_close(contract(T, q)[0], q.mean(0), rtol=0, atol=1e-13)
    f = torch.as_tensor(rng.normal(size=(1, 5, 3)))
    F = expand_forces(T, f)
    assert F.shape == (P, 5, 3)
    torch.testing.assert_close(F, f.expand(P, 5, 3), rtol=0, atol=1e-13)  # every bead feels the centroid force


@pytest.mark.parametrize("P,P2", [(32, 1), (32, 2), (32, 4), (32, 5), (32, 8), (32, 16), (12, 6), (9, 4), (9, 3)])
def test_band_limited_path_is_reproduced_at_the_contracted_beads(P, P2):
    """A path made only of the modes contraction keeps is sampled exactly at the contracted beads' times."""
    rng = np.random.default_rng(10 * P + P2)

    def path(tau):  # [len(tau), 4, 3]
        out = np.zeros((len(tau), 4, 3)) + a0
        for f, (b, c) in enumerate(zip(bs, cs), start=1):
            out += b * np.cos(2 * np.pi * f * tau)[:, None, None]
            if 2 * f < P2:
                out += c * np.sin(2 * np.pi * f * tau)[:, None, None]
        return out

    a0 = rng.normal(size=(4, 3))
    nf = P2 // 2  # frequencies 1 .. P2/2 (the cosine only at P2/2 for even P2)
    bs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    cs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    q = torch.as_tensor(path(np.arange(P) / P))
    q2 = contract(torch.as_tensor(contraction(P, P2)), q)
    np.testing.assert_allclose(q2.numpy(), path(np.arange(P2) / P2), atol=1e-12)


@pytest.mark.parametrize("P,P2", [(32, 4), (32, 7), (16, 8), (9, 4)])
def test_contraction_keeps_the_lowest_modes_and_the_centroid(P, P2):
    T = contraction(P, P2)
    C = transform(P)
    TC = T @ C  # the contracted beads' dependence on each normal mode of the full ring
    f = np.minimum(np.arange(P), P - np.arange(P))
    sine = np.arange(P) * 2 > P
    kept = (2 * f < P2) | ((2 * f == P2) & ~sine)
    assert kept.sum() == P2
    np.testing.assert_allclose(TC[:, ~kept], 0.0, atol=1e-13)
    assert np.linalg.matrix_rank(TC[:, kept]) == P2
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-13)  # rigid translations pass through: centroid kept
    np.testing.assert_allclose(T.mean(0), 1.0 / P, atol=1e-13)  # the contracted beads' mean is the full centroid


@pytest.mark.parametrize("P,P2", [(8, 8), (16, 4), (16, 3), (32, 1), (6, 4)])
def test_expanded_forces_are_the_gradient_of_the_contracted_potential(P, P2):
    """``expand_forces`` is ``-d/dq`` of ``(P/P2) sum_s' V(T q)_s'`` for a smooth anharmonic ``V``."""
    rng = np.random.default_rng(P * P2)
    T = torch.as_tensor(contraction(P, P2))
    w = torch.as_tensor(rng.normal(size=(3,)))

    def V(x):  # per contracted bead, summed over atoms
        return (torch.sin(x @ w) + 0.3 * (x * x).sum(-1) ** 2).sum(-1)

    q = torch.tensor(rng.normal(size=(P, 6, 3)), requires_grad=True)
    E = (P / P2) * V(contract(T, q)).sum()
    (grad,) = torch.autograd.grad(E, q)
    q2 = contract(T, q.detach()).requires_grad_(True)
    (g2,) = torch.autograd.grad(V(q2).sum(), q2)
    torch.testing.assert_close(expand_forces(T, -g2), -grad, rtol=1e-12, atol=1e-12)


def test_contraction_rejects_more_beads_than_the_ring():
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 5)
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 0)

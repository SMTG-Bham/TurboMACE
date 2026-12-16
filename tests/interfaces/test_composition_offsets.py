"""Train-only, rank-aware per-element energy offsets (turbomace.training.CompositionOffsets, #805)."""

import numpy as np
import pytest
import torch

from turbomace.training import CompositionOffsets, composition_counts


def test_one_composition_is_the_mean_residual():
    """One composition: rank 1, and the offset of every structure is the mean training residual."""
    rng = np.random.default_rng(0)
    N = np.tile([2.0, 6.0, 1.0], (20, 1))
    r = 3.7 + 0.01 * rng.normal(size=20)
    fit = CompositionOffsets(N, r)
    assert fit.rank == 1
    np.testing.assert_allclose(fit(N[:3]), r.mean(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fit.rms, r.std(), rtol=1e-12)
    with pytest.raises(ValueError, match="outside the span"):
        fit([[2.0, 6.0, 2.0]])  # another composition: its offset is not identified by one composition


def test_mixed_compositions_recover_element_offsets_and_keep_reaction_energies():
    """Full-rank compositions recover the per-element offsets exactly; a rank-deficient set (every structure AB2
    multiples plus C) fits its identified directions, leaves the rest at zero (least norm) and refuses compositions
    outside its span; atom-conserving energy differences are unchanged by the correction."""
    rng = np.random.default_rng(1)
    w = np.array([-1.5, 0.25, 3.0])
    N = rng.integers(1, 9, size=(40, 3)).astype(float)
    r = N @ w + 1e-3 * rng.normal(size=40)
    fit = CompositionOffsets(N, r)
    assert fit.rank == 3
    np.testing.assert_allclose(fit.weights, w, atol=1e-3)
    # rank 2: A and B always in ratio 1:2
    k = rng.integers(1, 5, size=30).astype(float)
    c = rng.integers(0, 4, size=30).astype(float)
    N2 = np.stack([k, 2 * k, c], axis=1)
    r2 = N2 @ w
    fit2 = CompositionOffsets(N2, r2)
    assert fit2.rank == 2
    np.testing.assert_allclose(fit2(N2), r2, atol=1e-10)
    np.testing.assert_allclose(fit2.weights @ np.array([2.0, -1.0, 0.0]), 0.0, atol=1e-12)  # least norm
    np.testing.assert_allclose(fit2([[3.0, 6.0, 5.0]]), [[3.0, 6.0, 5.0]] @ w, atol=1e-10)
    with pytest.raises(ValueError, match="outside the span"):
        fit2([[1.0, 1.0, 0.0]])
    # a reaction A + 2 B -> AB2 conserves atoms: its energy is unchanged by the per-element correction
    reactants, product = np.array([[1.0, 0, 0], [0, 2.0, 0]]), np.array([[1.0, 2.0, 0]])
    e_react, e_prod = np.array([-3.0, -5.0]), np.array([-9.0])
    fit3 = CompositionOffsets(np.vstack([reactants, product, N]), rng.normal(size=43))
    before = e_prod.sum() - e_react.sum()
    after = (e_prod + fit3(product)).sum() - (e_react + fit3(reactants)).sum()
    np.testing.assert_allclose(after, before, atol=1e-12)


def test_counts_from_a_batch_graph_and_refusals():
    species = torch.tensor([0, 1, 1, 2, 0, 0, 1])
    system = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(composition_counts(species, system, 2, 4), [[1, 2, 1, 0], [2, 1, 0, 0]])
    with pytest.raises(ValueError, match="expected counts"):
        CompositionOffsets(np.ones((3, 2)), np.ones(2))
    fit = CompositionOffsets(np.ones((3, 2)), np.ones(3))
    with pytest.raises(ValueError, match="columns"):
        fit(np.ones((1, 3)))
    zero = CompositionOffsets(np.zeros((2, 2)), np.ones(2))
    assert zero.rank == 0 and not zero.weights.any()

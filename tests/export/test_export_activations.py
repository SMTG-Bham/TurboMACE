"""The exporter's numpy check of activations (``_np_mlp``, ``_np_gate``) evaluates them as the joint embedding does."""

import numpy as np
import pytest

from turbomace.export import mace_export

X = np.random.default_rng(0).normal(size=(5, 4)) * 3.0
EXPECTED = {
    "silu": lambda v: v / (1 + np.exp(-v)),
    "tanh": np.tanh,
    "abs": np.abs,
    "sigmoid": lambda v: 1 / (1 + np.exp(-v)),
    "identity": lambda v: v,
}


@pytest.mark.parametrize("fn", sorted(EXPECTED))
def test_known_activations_are_unchanged(fn):
    spec = {"fn": fn, "cst": 1.25}
    got = mace_export._np_mlp(X, [{"w": np.eye(4), "act": spec}])
    assert np.array_equal(got, 1.25 * EXPECTED[fn](X @ np.eye(4)))



def test_unknown_activation_raises_at_export():
    """An activation name the evaluator does not know fails instead of being taken as the identity."""
    with pytest.raises(KeyError):
        mace_export._np_mlp(X, [{"w": np.eye(4), "act": {"fn": "gelu", "cst": 1.0}}])

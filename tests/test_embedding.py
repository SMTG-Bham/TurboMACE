"""Input contracts for graph and atom embeddings, independent of model weights."""

import numpy as np
import pytest
from ase import Atoms

from turbomace.embedding import features_from_atoms, joint_embedding
from turbomace.program import Program


@pytest.fixture
def program():
    identity = {"fn": "identity", "cst": 1.0}
    return Program(
        meta={"embedding": {
            "features": [
                {"name": "total_charge", "type": "categorical", "per": "graph",
                 "offset": 5.0, "table": "charge"},
                {"name": "total_spin", "type": "continuous", "per": "graph",
                 "w1": "spin_w1", "w2": "spin_w2", "act": identity},
            ],
            "proj": "proj", "proj_act": identity,
        }},
        ops=[],
        tensors={"charge": np.arange(11.0).reshape(11, 1),
                 "spin_w1": np.array([[2.0]]), "spin_w2": np.array([[3.0]]),
                 "proj": np.eye(2)},
    )


@pytest.mark.parametrize("columns", [False, True])
def test_graph_features_follow_ragged_reordered_systems(program, columns):
    charge, spin = np.array([-5.0, 0.0, 5.0]), np.array([2.0, 3.0, 4.0])
    if columns:
        charge, spin = charge[:, None], spin[:, None]
    result = joint_embedding(program, np.array([2, 0, 2, 1, 0]), 3,
                             {"total_charge": charge, "total_spin": spin})
    np.testing.assert_array_equal(result, [[10, 24], [0, 12], [10, 24], [5, 18], [0, 12]])


def test_defaults_and_single_row_scalars(program):
    expected = [[5.0, 6.0], [5.0, 6.0]]
    np.testing.assert_array_equal(joint_embedding(program, np.array([0, 0]), 1), expected)
    np.testing.assert_array_equal(joint_embedding(program, np.array([0, 0]), 1,
                                 {"total_charge": 0.0, "total_spin": 1.0}), expected)


@pytest.mark.parametrize("per", ["graph", "node"])
@pytest.mark.parametrize("charge", [-6.0, 6.0, 1.9, np.nan, np.inf, -np.inf])
def test_invalid_categories_are_rejected(program, per, charge):
    program.meta["embedding"]["features"][0]["per"] = per
    with pytest.raises(ValueError, match="total_charge"):
        joint_embedding(program, np.array([0]), 1, {"total_charge": [charge]})


def test_invalid_unused_graph_category_is_rejected(program):
    with pytest.raises(ValueError, match="total_charge"):
        joint_embedding(program, np.array([0]), 2, {"total_charge": [0.0, 1.9]})


def test_fractional_category_origin_is_preserved(program):
    program.meta["embedding"]["features"][0]["offset"] = 0.5
    result = joint_embedding(program, np.array([0]), 1, {"total_charge": [0.5]})
    np.testing.assert_array_equal(result, [[1.0, 6.0]])


@pytest.mark.parametrize("name", ["total_charge", "total_spin"])
@pytest.mark.parametrize("value", [[0.0, 1.0], [[0.0, 1.0]], []])
def test_feature_row_and_width_mismatches_are_rejected(program, name, value):
    with pytest.raises(ValueError, match=f"{name}.*shape"):
        joint_embedding(program, np.array([0]), 1, {name: value})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_continuous_features_must_be_finite(program, value):
    with pytest.raises(ValueError, match="total_spin.*finite"):
        joint_embedding(program, np.array([0]), 1, {"total_spin": [value]})


@pytest.mark.parametrize("name", ["total_charge", "total_spin"])
def test_complex_features_are_not_silently_cast(program, name):
    with pytest.raises(ValueError, match=f"{name}.*real"):
        joint_embedding(program, np.array([0]), 1, {name: [1.0 + 2.0j]})


@pytest.mark.parametrize("flat", [False, True])
def test_per_atom_continuous_vectors_keep_atom_order(program, flat):
    feature = program.meta["embedding"]["features"][1]
    feature["per"] = "node"
    program.tensors["spin_w1"] = np.array([[2.0], [4.0]])
    spin = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    if flat:
        spin = spin.ravel()
    result = joint_embedding(program, np.array([1, 0, 1]), 2,
                             {"total_charge": [-5.0, 5.0], "total_spin": spin})
    np.testing.assert_array_equal(result, [[10, 30], [0, 66], [10, 102]])


def test_empty_atom_mapping_preserves_output_width(program):
    result = joint_embedding(program, np.array([], dtype=int), 0)
    assert result.shape == (0, 2)


@pytest.mark.parametrize("system", [[-1], [2], [0.5], [np.nan], [[0]]])
def test_invalid_system_mapping_is_rejected(program, system):
    with pytest.raises(ValueError, match="system"):
        joint_embedding(program, system, 2)


def test_ase_aliases_and_defaults_match_direct_features(program):
    atoms = [Atoms("H"), Atoms("H"), Atoms("H")]
    atoms[0].info.update(charge=-5.0, spin=2.0)
    atoms[1].info.update(total_charge=5.0, charge=-5.0, total_spin=3.0, spin=99.0)
    features = features_from_atoms(program, atoms)
    np.testing.assert_array_equal(features["total_charge"], [-5, 5, 0])
    np.testing.assert_array_equal(features["total_spin"], [2, 3, 1])
    result = joint_embedding(program, np.array([0, 1, 2]), 3, features)
    np.testing.assert_array_equal(result, [[0, 12], [10, 18], [5, 6]])


def test_ase_complex_feature_is_not_silently_cast(program):
    atoms = Atoms("H")
    atoms.info["total_charge"] = np.array([1.0 + 2.0j])
    with pytest.raises(ValueError, match="total_charge.*real"):
        features_from_atoms(program, [atoms])


def test_unknown_missing_ase_feature_matches_direct_error(program):
    program.meta["embedding"]["features"][0]["name"] = "required_feature"
    with pytest.raises(ValueError, match="model needs per-graph feature 'required_feature'"):
        joint_embedding(program, np.array([0]), 1)
    with pytest.raises(ValueError, match="model needs per-graph feature 'required_feature'"):
        features_from_atoms(program, [Atoms("H")])
    atoms = Atoms("H")
    atoms.info["required_feature"] = 0.0
    result = joint_embedding(program, np.array([0]), 1, features_from_atoms(program, [atoms]))
    np.testing.assert_array_equal(result, [[5, 6]])

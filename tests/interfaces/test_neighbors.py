import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.helpers import sample_structures
from turbomace import _core
from turbomace.neighbors import _single_nl


def _pairs(at, backend, rc):
    i, j, S = _single_nl(at, rc, backend)
    vec = at.positions[j] - at.positions[i] + S @ at.cell.array
    return sorted(zip(i.tolist(), j.tolist(), np.round(vec, 8).tolist()))


@pytest.mark.parametrize("k", range(2))
def test_native_matches_vesin(k):
    at = sample_structures()[k]
    at.positions += 3.1  # unwrapped positions
    assert _pairs(at, "native", 3.0) == _pairs(at, "vesin", 3.0)


@pytest.mark.parametrize("cutoff", [0.0, np.nan, 1e308, 1e-200])
def test_native_rejects_invalid_cutoff(cutoff):
    with pytest.raises(RuntimeError, match="cutoff"):
        _core.neighbor_list(np.zeros((0, 3)), np.eye(3), [False] * 3, cutoff)


def test_native_rejects_nonfinite_cells():
    cell = np.eye(3)
    cell[1, 2] = np.nan
    with pytest.raises(RuntimeError, match="cell.*finite"):
        _core.neighbor_list(np.zeros((0, 3)), cell, [False] * 3, 1.0)


def test_native_rejects_singular_periodic_cells():
    with pytest.raises(RuntimeError, match="singular cell"):
        _core.neighbor_list(np.zeros((0, 3)), np.diag([2.0, 2.0, 0.0]), [True, True, False], 1.0)


def test_native_accepts_zero_nonperiodic_cells():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.3, 0.4, 0.5]])
    sender, receiver, shifts = _single_nl(atoms, 1.0)
    assert len(sender) == len(receiver) == 2
    assert not shifts.any()


def test_native_rejects_position_shape_before_pointer_reads():
    with pytest.raises(ValueError, match="positions.*shape"):
        _core.neighbor_list(np.zeros((2, 2)), np.eye(3), [False] * 3, 1.0)


def test_native_rejects_cell_shape_before_pointer_reads():
    with pytest.raises(ValueError, match="cell.*shape"):
        _core.neighbor_list(np.zeros((1, 3)), np.zeros(9), [False] * 3, 1.0)


def test_native_rejects_pbc_length():
    with pytest.raises(ValueError, match="pbc.*three"):
        _core.neighbor_list(np.zeros((1, 3)), np.eye(3), [False, False], 1.0)


def test_native_does_not_regularize_small_positive_separations():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1e-200, 0, 0]])
    sender, _, _ = _single_nl(atoms, 1.0)
    assert len(sender) == 2


def test_native_does_not_confuse_wrapping_roundoff_with_collision():
    origin = 3.0 * 2**30
    positions = [[origin + 2**-21, 0, 0], [origin + 2**-20, 0, 0]]
    atoms = Atoms("H2", positions=positions, cell=[3, 3, 3], pbc=True)
    sender, receiver, shifts = _single_nl(atoms, 1.0)
    assert len(sender) == 2
    vectors = atoms.positions[receiver] - atoms.positions[sender] + shifts @ atoms.cell.array
    assert np.all(np.linalg.norm(vectors, axis=1) > 0)


def test_ase_neighbor_path_preserves_invalid_nonperiodic_cell_for_validation():
    atoms = Atoms("H", positions=[[0, 0, 0]])
    atoms.cell[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="cell.*finite"):
        _single_nl(atoms, 1.0)


def test_native_rejects_periodic_image_count_overflow():
    with pytest.raises(RuntimeError, match="image count.*range"):
        _core.neighbor_list(np.zeros((1, 3)), np.eye(3), [True] * 3, 1e20)


def test_native_rejects_nonfinite_search_extent():
    with pytest.raises(RuntimeError, match="finite search box"):
        _core.neighbor_list(np.array([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0]]),
                            np.zeros((3, 3)), [False] * 3, 1.0)


def test_native_caps_large_finite_bin_counts_before_integer_conversion():
    sender, _, _ = _core.neighbor_list(np.array([[0.0, 0.0, 0.0], [1e12, 0.0, 0.0]]),
                                      np.zeros((3, 3)), [False] * 3, 1.0)
    assert len(sender) == 0


def test_native_returns_owned_int32_arrays():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    i, j, S = _core.neighbor_list(pos, np.eye(3) * 10, [True] * 3, 3.0)
    for a in (i, j, S):
        assert isinstance(a, np.ndarray) and a.dtype == np.int32 and a.flags.c_contiguous
    assert i.shape == j.shape == (len(i),) and S.shape == (len(i), 3) and len(i) == 6
    e = _core.neighbor_list(np.zeros((1, 3)), np.eye(3) * 10, [True] * 3, 3.0)
    assert [a.shape for a in e] == [(0,), (0,), (0, 3)]  # empty results are well-formed arrays


def test_native_large_system_matches_vesin_and_is_deterministic():
    at = bulk("Li", "bcc", a=3.5, cubic=True) * (7, 8, 8)  # 896 atoms: exercises the threaded search
    at.rattle(0.1, seed=0)
    assert _pairs(at, "native", 6.5) == _pairs(at, "vesin", 6.5)
    first = _single_nl(at, 6.5, "native")
    second = _single_nl(at, 6.5, "native")
    assert all(np.array_equal(a, b) for a, b in zip(first, second))  # same order every call


def test_native_partial_pbc_and_triclinic_match_vesin():
    rng = np.random.default_rng(1)
    cell = np.array([[7.0, 0.0, 0.0], [2.0, 6.5, 0.0], [1.0, 1.5, 8.0]])
    at = Atoms("H64", positions=rng.uniform(0, 1, size=(64, 3)) @ cell, cell=cell, pbc=True)
    assert _pairs(at, "native", 4.0) == _pairs(at, "vesin", 4.0)
    mol = Atoms("H30", positions=rng.normal(size=(30, 3)) * 3, pbc=False)
    assert _pairs(mol, "native", 3.5) == _pairs(mol, "vesin", 3.5)

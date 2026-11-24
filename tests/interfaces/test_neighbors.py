import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.helpers import open_cell_cases, sample_structures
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
        _core.neighbor_list(np.zeros((0, 3)), np.diag([2.0, 2.0, 0.0]), [True] * 3, 1.0)
    # partially periodic: singular periodic rows themselves (a parallel to b; a zero wire axis) still raise
    for cell, pbc in (([[2.0, 0, 0], [4.0, 0, 0], [0, 0, 5.0]], [True, True, False]),
                      (np.diag([0.0, 3.0, 3.0]), [True, False, False])):
        with pytest.raises(RuntimeError, match=r"singular cell \(the periodic cell vectors are linearly dependent\)"):
            _core.neighbor_list(np.zeros((1, 3)), np.array(cell), pbc, 1.0)


# name -> (singular, explicit frame, proper): partially periodic structures with a singular cell (#490)
OPEN_CASES = open_cell_cases()


def _raw(at, rc=4.5):
    i, j, S = _core.neighbor_list(np.ascontiguousarray(at.positions), np.ascontiguousarray(at.cell.array),
                                  [bool(b) for b in at.pbc], rc)
    return np.asarray(i), np.asarray(j), np.asarray(S).reshape(-1, 3)


@pytest.mark.parametrize("par", ["1", "0"])
@pytest.mark.parametrize("name", OPEN_CASES)
def test_partial_pbc_singular_cell_is_searched_in_its_open_frame(name, par, monkeypatch):
    """A slab or wire whose cell is singular along its non-periodic directions (ASE's [a, b, 0]) gives exactly the
    list of the same structure with the completed frame written out (both CPU paths), and the edges of any proper
    vector; the shifts along open directions are zero."""
    monkeypatch.setenv("TM_NL_PAR", par)
    bad, frame, proper = OPEN_CASES[name]
    got = _raw(bad)
    assert all(np.array_equal(a, b) for a, b in zip(got, _raw(frame)))
    assert len(got[0]) and not got[2][:, ~bad.pbc].any()
    assert _pairs(bad, "native", 4.5) == _pairs(proper, "native", 4.5) == _pairs(bad, "vesin", 4.5)


def test_partial_pbc_singular_cells_in_a_batch():
    """``neighbor_list_batch`` with open singular cells among valid ones returns each system's own list."""
    from turbomace.neighbors import _native_batch_nl

    ats = [sample_structures()[0], OPEN_CASES["slab_zero_c"][0], sample_structures()[2], OPEN_CASES["wire_x"][0]]
    out = _native_batch_nl(ats, 4.5)
    assert out is not None  # the batch call itself succeeded (None: it raised and build_graph would loop)
    _, _, i, j, S, eoff = out
    off = np.cumsum([0] + [len(a) for a in ats])
    for s, at in enumerate(ats):
        e = slice(int(eoff[s]), int(eoff[s + 1]))
        i0, j0, S0 = _raw(at)
        assert np.array_equal(np.asarray(i)[e] - off[s], i0) and np.array_equal(np.asarray(j)[e] - off[s], j0)
        assert np.array_equal(np.asarray(S)[e], S0)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_partial_pbc_singular_cell_compute(precision):
    """``compute`` of a slab or wire with a singular cell equals the same structure with the frame written out (bit for
    bit: the same list, and the shifts along open directions are zero), and the structure with a proper vector to
    rounding (another edge order); the stress stays zero (not periodic in all three directions)."""
    from turbomace import load
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model()), radial="exact", precision=precision)
    tol = 1e-10 if precision == "fp64" else 2e-4
    for name, (bad, frame, proper) in OPEN_CASES.items():
        r, f, p = (tm.compute(a.copy()) for a in (bad, frame, proper))
        assert r["energy"] == f["energy"] and np.array_equal(r["forces"], f["forces"]), name
        assert abs(r["energy"] - p["energy"]) < tol * max(1.0, abs(p["energy"])), name
        np.testing.assert_allclose(r["forces"], p["forces"], rtol=0, atol=tol, err_msg=name)
        assert not r["stress"].any(), name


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


def _search_error(monkeypatch, pos, cell, cutoff):
    """The message of the native search on both paths (TM_NL_PAR=1, 0) and of the batch binding, checked equal."""
    msgs = []
    for flag in ("1", "0"):
        monkeypatch.setenv("TM_NL_PAR", flag)
        with pytest.raises(RuntimeError) as info:
            _core.neighbor_list(pos, cell, [True] * 3, cutoff)
        msgs.append(str(info.value))
        with pytest.raises(RuntimeError) as info:
            _core.neighbor_list_batch(pos, cell[None], np.ones((1, 3), dtype=np.uint8), cutoff,
                                      np.array([0, len(pos)], dtype=np.int64))
        msgs.append(str(info.value))
    assert len(set(msgs)) == 1, msgs
    return msgs[0]


def test_native_rejects_total_image_count_beyond_int32(monkeypatch):
    """#490: 1000 images on each side of every direction fit int, but 2001^3 = 8.0e9 images overflow the search's int32
    image index (and its 2 nrep + 1 products before): refused before anything is allocated (the image table alone
    would have been 96 GB)."""
    msg = _search_error(monkeypatch, np.zeros((1, 3)), np.eye(3), 999.5)
    assert msg == "neighbour list: periodic image count exceeds integer range"


def test_native_refuses_huge_image_enumeration_before_allocating(monkeypatch):
    """#490: a valid thin cell (plane spacing 1e-3 A along c, cutoff 5 A) spans 3 x 3 x 10001 images; with 30000 atoms
    that is 2.7e9 candidate points (108 GB at the earlier path's 40 bytes per point), above even the 2^31 - 1 limit of
    a bulk cell. The search refuses it with a clear error before it allocates: had it tried, the earlier path's
    reservation would have raised std::bad_alloc (or the job run out of memory) instead of this message."""
    pos = np.zeros((30000, 3))
    pos[:, 0] = np.linspace(0.0, 9.0, 30000)
    msg = _search_error(monkeypatch, pos, np.diag([10.0, 10.0, 1e-3]), 5.0)
    assert msg.startswith("neighbour list: periodic image count exceeds the enumeration limit: the cutoff spans 90009 "
                          "periodic images (3 x 3 x 10001) of 30000 atoms, 2.7e+09 candidate points"), msg
    assert msg.endswith(f"more than {2**28}; the cell is too thin or too skewed for this cutoff "
                        "(TM_NL_MAX_POINTS raises the limit)"), msg
    # the same cell with fewer atoms is within the limit and searched as before
    i, j, S = _core.neighbor_list(pos[:2], np.diag([10.0, 10.0, 1e-3]), [True] * 3, 5.0)
    assert len(i) > 0 and 4990 < np.abs(S[:, 2]).max() <= 5000


def test_native_thin_cell_limit_is_2_28(monkeypatch):
    """#490: a thin cell keeps nearly every enumerated point (72 bytes each at the peak of the default path), so it is
    admitted only up to 2^28 points: 3000 atoms in the 90009 images above are 2.7e8, below the bulk limit but
    refused, before anything is allocated (about 19 GB had it been searched). TM_NL_MAX_POINTS above 2^28 raises it."""
    monkeypatch.delenv("TM_NL_MAX_POINTS", raising=False)
    pos = np.zeros((3000, 3))
    pos[:, 0] = np.linspace(0.0, 9.0, 3000)
    cell = np.diag([10.0, 10.0, 1e-3])
    msg = _search_error(monkeypatch, pos, cell, 5.0)
    assert ("of 3000 atoms, 2.7e+08 candidate points" in msg and msg.endswith(
        f"more than {2**28}; the cell is too thin or too skewed for this cutoff (TM_NL_MAX_POINTS raises the limit)")), msg
    monkeypatch.setenv("TM_NL_MAX_POINTS", str(2**28 + 1000))  # still below 2.7e8
    with pytest.raises(RuntimeError, match=rf"more than {2**28 + 1000}; the cell is too thin"):
        _core.neighbor_list(pos, cell, [True] * 3, 5.0)


def test_gpu_bin_table_refuses_more_bin_offsets_than_int32(monkeypatch):
    """#490: the GPU searches (CUDA, Metal) scan (2 reach + 1) bins per direction around each atom; the Metal kernel
    counts those offsets in int. A cell with 1e-4 A plane spacings along a and b and a 5 A cutoff is within the 2^20
    limit per direction (reach 5e4) but has 1e5 x 1e5 x 5 = 5e10 offsets: the host bin table refuses it (numpy code
    and, in CUDA builds, ``_core.nl_table``), with the per-direction limit's message. 1e-3 A (5e8 offsets) is
    admitted."""
    from turbomace.neighbors import _nl_table, _nl_table_numpy, _search_frames

    z, used, pbc = np.zeros((1, 3)), np.ones(1, dtype=bool), np.ones((1, 3), dtype=bool)
    tables = [_nl_table_numpy] + ([_nl_table] if hasattr(_core, "nl_table") else [])
    for table in tables:
        frame, cinv = _search_frames(np.diag([1e-4, 1e-4, 10.0])[None], pbc)
        with pytest.raises(RuntimeError, match="periodic image count exceeds integer range"):
            table(frame, cinv, pbc, z, z, used, 5.0, 1)
        frame, cinv = _search_frames(np.diag([1e-3, 1e-3, 10.0])[None], pbc)
        tab, _ = table(frame, cinv, pbc, z, z, used, 5.0, 1)
        assert tab["reach"].tolist() == [[5000, 5000, 2]]


def test_native_point_limit_only_rises(monkeypatch):
    """TM_NL_MAX_POINTS raises the admission limit (2^31 - 1, or 2^28 for a thin cell); a smaller or malformed value
    leaves the default."""
    monkeypatch.delenv("TM_NL_MAX_POINTS", raising=False)
    assert _core.nl_point_limit() == _core.nl_point_limit(False) == 2**31 - 1
    assert _core.nl_point_limit(True) == 2**28
    monkeypatch.setenv("TM_NL_MAX_POINTS", str(2**29))
    assert (_core.nl_point_limit(False), _core.nl_point_limit(True)) == (2**31 - 1, 2**29)
    monkeypatch.setenv("TM_NL_MAX_POINTS", str(2**40))
    assert (_core.nl_point_limit(False), _core.nl_point_limit(True)) == (2**40, 2**40)
    for v in ("1000", "-5", "abc", "1e12", ""):
        monkeypatch.setenv("TM_NL_MAX_POINTS", v)
        assert (_core.nl_point_limit(False), _core.nl_point_limit(True)) == (2**31 - 1, 2**28), v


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

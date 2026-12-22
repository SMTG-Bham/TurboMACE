"""The ASE calculator's host-side shortcuts (#749) against the NumPy and ASE calls they replace."""

import numpy as np
import pytest
from ase.stress import full_3x3_to_voigt_6_stress

from turbomace.ase import _differs, _voigt
from turbomace.neighbors import _same_flags


@pytest.mark.parametrize("s", [
    np.arange(9.0).reshape(3, 3) * 0.1 - 0.37,  # float64: the fast branch
    np.arange(9, dtype=np.float32).reshape(3, 3),  # other dtypes and shapes: ASE's helper
    np.arange(18.0).reshape(2, 3, 3),
])
def test_voigt_gives_ases_bits(s):
    assert np.array_equal(_voigt(s), full_3x3_to_voigt_6_stress(s))


@pytest.mark.parametrize("a, b, tol, expected", [
    (np.array([1, 2, 3]), np.array([1, 2, 3]), 0.0, False),  # integers: by bytes
    (np.array([1, 2, 3]), np.array([1, 2, 4]), 0.0, True),
    (np.array([True, False]), np.array([True, False]), 0.0, False),
    (np.array([1.0, 2.0]), np.array([1.0, 2.0]), 0.0, False),  # float64: equal
    (np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-9]), 1e-8, False),  # within tol
    (np.array([1.0, 2.0]), np.array([1.0, 2.1]), 1e-8, True),
    (np.zeros(0), np.zeros(0), 0.0, False),  # empty
    (np.array([1.0, 2.0], np.float32), np.array([1.0, 2.0], np.float32), 0.0, False),  # other dtypes
    (np.array([1, 2]), np.array([1.0, 2.0]), 0.0, False),  # mixed dtypes, equal values
    (np.array([1, 2]), np.array([1, 2, 3]), 0.0, True),  # shapes
])
def test_differs_matches_allclose(a, b, tol, expected):
    assert _differs(a, b, tol) is expected
    if a.shape == b.shape:
        assert expected is not bool(np.allclose(a, b, rtol=0, atol=tol))


@pytest.mark.parametrize("a, b", [
    (np.array([14, 8, 8]), np.array([14, 8, 8])),
    (np.array([14, 8, 8]), np.array([14, 8, 1])),
    (np.array([True, True, False]), np.array([True, True, False])),
    (np.array([True, True, False]), np.array([True, False, False])),
    ([14, 8], np.array([14, 8])),  # a list (np.asarray)
    (np.array([14, 8], np.int32), np.array([14, 8])),  # mixed dtypes: np.array_equal
    (np.array([14, 8]), np.array([14, 8, 8])),
])
def test_same_flags_matches_array_equal(a, b):
    assert _same_flags(a, b) is bool(np.array_equal(a, b))


@pytest.mark.parametrize("dtype", [np.int64, ">i8", "<i8", np.int32, np.uint64])
@pytest.mark.parametrize("n", [0, 4095, 4096, 16383, 16384, 65520])
def test_skin_and_ase_check_every_species(n, dtype):
    z = np.full(n, 14, dtype=dtype)
    odd = np.ndarray(z.shape, dtype=dtype, buffer=bytearray(z.nbytes + 1), offset=1)
    odd[:] = z
    for a in (z, odd, np.repeat(z, 2)[::2], z[::-1]):
        ref = a.copy()
        a.flags.writeable = False
        assert _same_flags(a, ref)
        assert not _differs(a, ref, 0.)
        if n:
            ref[-1] = 13
            assert not _same_flags(a, ref)
            assert _differs(a, ref, 0.)
            assert not _differs(a, ref, 1.)  # the full ASE tolerance still applies

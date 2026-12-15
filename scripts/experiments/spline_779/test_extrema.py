"""Fast CPU checks for signed spline bounds and layout accounting."""

import numpy as np
import pytest

from extrema import audit, half_errors, maxima, midway


@pytest.mark.parametrize("c,d,v,g", [
    (0., 0., 0., 0.),
    (2., 0., 2., 4.),
    (0., -2., 2., 6.),
    (1., -1., 4/27, 1.),
    (1.5, -1., .5, .75),
    (-1., .5, .5, 2/3),
    (2., 3., 5., 13.),
])
def test_stationary_points(c, d, v, g):
    np.testing.assert_allclose(maxima(c, d), [v, g], rtol=1.e-14)


def test_midpoint_bounds():
    a, b, c, d = np.random.default_rng(18).normal(size=(4, 512))
    d[::8] = 0
    v, g, left, right, dl, dr = midway(a, b, c, d)
    for t in np.linspace(-.5, .5, 129):
        value = a + t*(b + t*(c + t*d))
        grad = b + t*(2*c + t*3*d)
        assert np.max(abs(value) - v) < 1.e-14
        assert np.max(abs(grad) - g) < 1.e-14
        if abs(t) == .5:
            np.testing.assert_allclose(value, left if t < 0 else right, atol=1.e-14)
            np.testing.assert_allclose(grad, dl if t < 0 else dr, atol=1.e-14)


def test_rescaling_underflow():
    delta, zeroed, subnormal = half_errors(np.array([[[1., 2.**-100], [0., 2.**-37]]]))
    assert zeroed == subnormal == 1
    np.testing.assert_array_equal(delta, [[[0., -(2.**-100)], [0., 0.]]])


def test_unequal_grid_and_pair_boundaries(tmp_path):
    # Discontinuous midpoint error at a pair change is not an adjacent knot.
    inv = tmp_path / "small.inv"
    np.array([1., 2., 4.]).tofile(inv)
    np.array([1, 0, 1], dtype=np.uint8).tofile(inv.with_suffix(".start"))
    np.zeros((3, 34, 4), dtype=np.float32).tofile(inv.with_suffix(".raw"))
    buf = np.zeros((3, 128), dtype=np.float32)
    buf[:, 3*34] = 1
    buf[2, :2] = [2, 1]
    buf.tofile(inv.with_suffix(".packed"))
    q = audit(inv)
    assert q["midpoint_rows"] == q["tables"] == 2
    assert q["midpoint_jump"] == q["midpoint_slope_jump"] == 0
    assert q["midpoint_derivative"] == pytest.approx(4)
    assert q["passing"] == q["groups"] == 3
    assert q["guarded_bytes"] == 3 * (32*12 + 4 + 4 + 2*16)


def test_invalid_metadata(tmp_path):
    p = tmp_path / "broken.inv"
    np.array([np.inf]).tofile(p)
    np.array([1], dtype=np.uint8).tofile(p.with_suffix(".start"))
    with pytest.raises(ValueError, match="interval"):
        audit(p)

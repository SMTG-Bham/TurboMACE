"""Numerical checks for the #807 spline search diagnostic."""

import numpy as np
import pytest

from bench.spline_shells import hermite_error


@pytest.mark.parametrize("mapped", [False, True])
def test_cubic_in_interpolation_coordinate(mapped):
    r = np.array([[1.0, 2.0, 1.25, 1.5, 1.75], [2.0, 3.0, 2.25, 2.5, 2.75]])
    x, dx = (1 / r, -1 / r**2) if mapped else (r, np.ones_like(r))
    y = np.stack((x**3, 1 + x), axis=-1)
    dy = np.stack((3 * x**2 * dx, dx), axis=-1)
    scale = np.array([2.0, 4.0])
    valid = r >= 1.5

    np.testing.assert_allclose(hermite_error(x, dx, y, dy, scale, valid), 0, atol=1e-14)
    y[0, 2, 1] += 10  # below the lower bound
    y[1, 3, 0] += 2
    dy[1, 4, 1] -= 4
    np.testing.assert_allclose(hermite_error(x, dx, y, dy, scale, valid), [1, 0.1], atol=1e-14)

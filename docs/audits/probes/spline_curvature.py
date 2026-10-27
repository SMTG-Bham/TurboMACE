"""Compare radial curvature estimated inside intervals on either side of knots.

The reported differences include finite sampling offsets; they are not exact
analytic second-derivative jumps. This is not a phonon benchmark.
"""

import numpy as np

from spline_knots import build_context


def main():
    spline, _, radial = build_context()
    knots = np.arange(8, 32) * spline.r_max / 32
    h = 1e-7
    print("spline_tol=1e-7; finite sampling offset h_A=1e-7")
    for label, stored in [("spline", True), ("exact", False)]:
        _, dm2 = radial(knots - 2 * h, stored)
        _, dm1 = radial(knots - h, stored)
        _, dp1 = radial(knots + h, stored)
        _, dp2 = radial(knots + 2 * h, stored)
        left, right = (dm1 - dm2) / h, (dp2 - dp1) / h
        difference = np.abs(left - right)
        index = np.unravel_index(difference.argmax(), difference.shape)
        print(label, "max_one_sided_curvature_difference", difference[index],
              "radius_A", knots[index[0]], "column", index[1],
              "left_curvature", left[index], "right_curvature", right[index])


if __name__ == "__main__":
    main()

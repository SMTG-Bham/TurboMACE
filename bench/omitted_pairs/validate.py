"""Compare reuse decisions with complete directed image tuples on bounded cells."""
from itertools import product

import numpy as np

from _omitted import covered


def boundary():
    pbc = np.ones(3, dtype=bool)
    cell = np.eye(3) * 18.
    ref = np.array([[1., 0., 0.], [12.3, 0., 0.]])
    for target, expected in [(6.7, True), (6.05, True), (6.000001, True),
                             (6.00000001, False), (6., False), (5.999, False)]:
        now = ref.copy()
        now[:, 0] += [(target - 6.7) / 2., (6.7 - target) / 2.]
        assert covered(now, ref, cell, pbc, 6., .64) == expected
    for unsupported in [np.eye(3) * 12., cell + np.eye(3, k=1), cell * np.nan]:
        assert not covered(ref, ref, unsupported, pbc, 6., .64)
    for bad in (np.nan, np.inf, -np.inf, 18.):
        now = ref.copy()
        now[1, 0] += bad
        assert not covered(now, ref, cell, pbc, 6., .64)
    moved = np.zeros((33, 3))
    assert not covered(moved + .2, moved, cell, pbc, 6., .64)


def images():
    rng = np.random.default_rng(796)
    accepted = rejected = 0
    for flags in product([False, True], repeat=3):
        pbc = np.array(flags)
        shifts = np.array(list(product(*[(-1, 0, 1) if flag else (0,) for flag in flags])))
        for _ in range(250):
            lengths = rng.uniform(12.01, 24., 3)
            cell = np.diag(lengths)
            ref = rng.uniform(size=(16, 3)) * lengths
            now = ref + rng.uniform(-.31, .31, size=ref.shape)
            skin = rng.uniform(.3, .75)

            def mask(x, radius):
                d = x[:, None, None] - x[None, :, None] + shifts * lengths
                return np.einsum("...i,...i->...", d, d) <= radius**2

            valid = not np.any(mask(now, 6. + 1.e-7) & ~mask(ref, 6. + skin - 1.e-7))
            assert covered(now, ref, cell, pbc, 6., skin) == valid
            accepted += valid
            rejected += not valid
    print("Complete image checks", accepted, "accepted,", rejected, "rejected")


if __name__ == "__main__":
    boundary()
    images()

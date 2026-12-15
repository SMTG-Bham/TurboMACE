"""Checks for the comparison protocol without CUDA or Symmetrix installed."""

import unittest

import numpy as np

from bench.compare_native import _check, _outputs


class TestNativeComparison(unittest.TestCase):
    def test_symmetrix_virial_order_and_sign(self):
        forces = np.arange(6).reshape(2, 3)
        raw = (2.0, forces, np.arange(1, 7), None)
        energy, f, stress = _outputs("sym", raw, "native", 2.0, 2)
        self.assertEqual(energy, 2.0)
        np.testing.assert_array_equal(f, forces)
        np.testing.assert_array_equal(stress, [[-.5, -2, -2.5], [-2, -1, -3], [-2.5, -3, -1.5]])
        with self.assertRaisesRegex(ValueError, "forces"):
            _outputs("sym", (2, forces.ravel(), raw[2], None), "native", 2.0, 2)
        with self.assertRaisesRegex(ValueError, "stress"):
            _outputs("sym", (2, forces, np.full(6, np.nan), None), "native", 2.0, 2)

    def test_initial_frame_and_reused_output_buffers(self):
        start = np.zeros((2, 3))
        frames = [start + 1, start + 2]
        seen = []
        buf = start.copy()

        def tm(x):
            buf[:] = x
            return dict(energy=[5.0], forces=buf, dE_dstrain=np.zeros((1, 3, 3)))

        def sym(x):
            seen.append(x[0, 0])
            return 4.0, x + 1, [0, 0, 0, 0, 0, 4], None

        errors = _check({"tm": tm, "sym": sym}, start, frames, "native", 2)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(errors, [0.5, 1, 2])
        with self.assertRaisesRegex(ValueError, "unchanged forces"):
            _check({"tm": tm, "sym": lambda x: sym(start)}, start, frames, "native", 2)

    def test_ase_stress_is_already_normalized(self):
        raw = dict(energy=2, forces=np.ones((2, 3)), stress=np.arange(6))
        for key in ("tm", "sym"):
            np.testing.assert_array_equal(_outputs(key, raw, "ase", 10, 2)[2], raw["stress"])

"""Checks for the comparison protocol without CUDA or Symmetrix installed."""

import platform
import sys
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

    def test_archived_a100_geometries(self):
        from bench.compare_native import _geometry_hash, _reference_atoms

        # A100 job 64911636 hashed positions, int32 atomic numbers and the cell.
        reference = {
            "bto20480": "e272d96c21a8c7b6e8f817cba1eaa425a19d55d3b030b08055a45ae11252bad1",
            "si32768": "6aae915cfa8a213169ed2b96de1c1f93bad8f18d6d3e138f809713959b0faf0a",
            "si64": "88ed7a53b35556c6b8cc52568e67e89d3a28d3e63e2e9ac18753286501e5a63b",
            "si512": "8e5ffbf78433df28b86fec8f950349ecc0fcb58a419a630b92dda30797a65a1a",
            "si4096": "21659c23a744c64d2bd8944b134879b13b5b9717468becf2f419c9e74eb3425e",
        }
        # Seeded Gaussian displacements can differ in the low bits across
        # math libraries. Check the archive at 1e-7 Å on every platform,
        # retaining the exact byte check on the benchmark platform.
        portable = {
            "bto20480": "aa9e2b5e70b94b04c3b1aa104f3aef5ef2f30a8387bc6e550fdd98d0b7ccb20a",
            "si32768": "62f5db3e3ce38a0f4119e54cb832a66b96c1a93b1f9bc3cd67a87d34748ca5a1",
            "si64": "32a50146fc3e238062de25832041e9a0ac4c0ea98893cc72e5de8ef7ef985c29",
            "si512": "9e2b41f12b36073613517dae6b7408e6ef5cf461bdee70919ddad1c3009ad0b1",
            "si4096": "85de63140ad1ff9edbf8ad1875128b46a6404dac8c05e27229eb68bb7b30b748",
        }
        for name, expected in reference.items():
            with self.subTest(case=name):
                atoms = _reference_atoms(name)
                self.assertTrue(atoms.pbc.all())
                if sys.platform == "linux" and platform.machine() == "x86_64":
                    self.assertEqual(_geometry_hash(atoms), expected)
                atoms.positions[:] = np.rint(atoms.positions * 1e7)
                self.assertEqual(_geometry_hash(atoms), portable[name])

    def test_reverse_first_engine(self):
        from bench.compare_native import WARMUP, _time

        for first, other in (("tm", "sym"), ("sym", "tm")):
            seen = []
            calls = {key: lambda x, key=key: seen.append(key) for key in ("tm", "sym")}
            frames = np.arange(WARMUP + 2)
            samples = _time(calls, frames, 3, lambda: None, burn=0, first=first)
            self.assertEqual(seen[::len(frames)], [first, other, other, first, first, other])
            for key in calls:
                self.assertEqual(np.shape(samples[key]), (3, 2))

    def test_xl_never_falls_back_to_cpu_or_whole_module(self):
        from unittest.mock import Mock, patch

        from bench.compare_native import _competitor

        module = Mock()
        calc = module.Symmetrix.return_value
        with patch.dict(sys.modules, {"symmetrix": module}), patch("bench.compare_native.version", return_value="test"):
            for device, pipeline in (("cpu", "staged"), ("cuda", "whole-module")):
                calc.execution_pipeline = pipeline
                module.selected_backend.return_value = {"backend": device}
                with self.assertRaisesRegex(RuntimeError, "CUDA pipeline"):
                    _competitor("model.json", "float32", "xl-staged")
            self.assertEqual(calc.close.call_count, 2)
            calc.execution_pipeline = "staged"
            module.selected_backend.return_value = {"backend": "cuda", "selector": "gpu"}
            _, info = _competitor("model.json", "float32", "xl-staged")
            module.Symmetrix.assert_called_with("model.json", dtype="float32", execution_pipeline="staged")
            self.assertEqual(info["pipeline"], "staged")

    def test_checkpoint_errors_use_per_atom_energy_and_ase_voigt_order(self):
        from ase import Atoms

        from bench.compare_native import _oracle_check

        class Oracle:
            def calculate(self, atoms, properties):
                self.results = dict(energy=2., forces=atoms.positions, stress=np.arange(1., 7.))

        atoms = Atoms("Si2", cell=[1, 1, 2], pbc=True)
        x = atoms.positions.copy()

        def tm(pos):
            s = np.array([[1., 6., 5.], [6., 2., 4.], [5., 4., 3.]])
            return dict(energy=[4.], forces=2 * pos, dE_dstrain=[2 * s])

        def sym(pos):
            return 2., pos, -2 * np.array([1., 2., 3., 6., 5., 4.]), None

        result = _oracle_check({"tm": tm, "sym": sym}, atoms, x, [x + 2, x + 1], "native", Oracle())
        self.assertEqual(result, {"tm": [1., 2., 0.], "sym": [0., 0., 0.]})

    def test_sto_stoichiometry(self):
        from bench.compare_native import _reference_atoms

        for case, n in (("sto5000", 5000), ("sto40000", 40000)):
            a = _reference_atoms(case)
            self.assertEqual(len(a), n)
            self.assertEqual(a.symbols.formula.count(), {"Sr": n // 5, "Ti": n // 5, "O": 3 * n // 5})

    def test_invalid_benchmark_arguments(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from bench.compare_native import main

        for extra, message in (([], "required"),
                               (["--case", "si64", "--competitor", "xl"], "requires --mode ase"),
                               (["--case", "si64", "--competitor", "xl-staged", "--mode", "ase"], "fp32 or fp64"),
                               (["--case", "si64", "--oracle", "model.model"], "requires --max-diff"), (["--case", "si64", "--fixture", "si.npz"], "not allowed"),
                               (["--case", "si64", "--burn", "nan"], "finite and nonnegative")):
            err = StringIO()
            with self.subTest(args=extra), redirect_stderr(err), self.assertRaises(SystemExit):
                main(["--tmace", "test.tmace", "--json", "test.json", *extra])
            self.assertIn(message, err.getvalue())

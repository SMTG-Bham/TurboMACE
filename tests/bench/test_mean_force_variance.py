"""The label-noise study of #534: its noise and signal split, the exact labels of a harmonic trap, and fitted weights."""

import json

import numpy as np

from bench import mean_force_variance as mfv


def test_noise_is_the_scatter_about_each_bins_line():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 20000)
    exact = mfv.noise_and_signal(x, 3 * x)
    assert exact[0] < 1e-28 and abs(exact[1] - 3 * 3 * x.var()) < 1e-2
    noisy = mfv.noise_and_signal(x, 3 * x + rng.normal(0, 0.1, x.size))
    assert abs(noisy[0] - 0.01) < 5e-4


def test_harmonic_labels_are_exact_and_the_run_curvature_is_the_trap(tmp_path):
    out = tmp_path / "rows.json"
    mfv.main(["--beads", "4", "--quartic", "0", "--walkers", "8", "--steps", "1000", "--json", str(out)])
    (row,) = json.loads(out.read_text())["rows"]
    assert abs(row["curvature"] - mfv.K) < 1e-9
    for exact in ("centroid", "replica, harmonic optimum", "replica, run curvature"):
        assert row[exact]["noise"] < 1e-25
    assert row["centroid"]["correction_signal"] < 1e-25
    for noisy in ("replica, bead", "replica, average"):
        assert row[noisy]["noise"] > 1e-3
    # Fitted on the other half of the walkers: not exact, but far below the fixed weights.
    assert row["replica, fitted"]["noise"] < 1e-2 * row["replica, bead"]["noise"]
    for fitted in row["fitted_weights"]:
        np.testing.assert_allclose(fitted, row["run_curvature_weights"], atol=0.05)

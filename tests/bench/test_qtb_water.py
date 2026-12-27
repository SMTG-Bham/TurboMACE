"""Matched observation times and diagnostics in the liquid QTB comparison."""

import argparse

import numpy as np
import pytest

from bench import qtb_water as qtb


def test_match_logs_and_frames_on_stride_only():
    keep = qtb.observation_steps(steps=35, discard=0, stride=8)
    np.testing.assert_array_equal(keep, [8, 16, 24, 32])
    # MD trajectories omit the initial frame. Both logs can end off grid.
    for steps in ([0, 8, 16, 24, 32, 35], [8, 16, 24, 32], [0, 8, 16, 24, 32]):
        records = np.column_stack((steps, np.square(steps)))
        got = qtb._select(records, steps, keep)
        np.testing.assert_array_equal(got[:, 0], keep)
        np.testing.assert_array_equal(got[:, 1], keep**2)
    # A contiguous trajectory can be shared even when the log has extra entries.
    assert np.shares_memory(got, records)
    np.testing.assert_array_equal(qtb._select(np.arange(36), np.arange(36), keep), keep)
    np.testing.assert_array_equal(qtb.observation_steps(32, 16, 8), [16, 24, 32])
    np.testing.assert_array_equal(qtb.observation_steps(32, 17, 8), [24, 32])
    for steps in ([8, 16, 32], [8, 16, 24], [8, 8, 16, 24, 32]):
        with pytest.raises(ValueError, match="increasing|missing"):
            qtb._select(np.array(steps), steps, keep)


@pytest.mark.parametrize("steps,discard,stride", [(0, 0, 1), (10, -1, 2), (10, 10, 2), (10, 0, 0), (10, 9, 2)])
def test_too_few_regular_observations(steps, discard, stride):
    with pytest.raises(ValueError):
        qtb.observation_steps(steps, discard, stride)


def arguments(tmp_path, *extra):
    parser = argparse.ArgumentParser()
    qtb.add_arguments(parser)
    return parser.parse_args(["--model", str(tmp_path / "water.tmace"), "--output", str(tmp_path / "result.json"),
                              "--molecules", "3", "--steps", "35", "--stride", "8", "--discard", "0", *extra])


@pytest.mark.parametrize("beads", [("0",), ("4", "4")])
def test_reject_invalid_reference_beads(tmp_path, beads):
    with pytest.raises(ValueError, match="distinct positive"):
        qtb.run(arguments(tmp_path, "--reference-beads", *beads))


def test_oxygen_contacts_count_each_bead_and_wrap_images():
    cell = np.diag([6., 6., 6.])
    frame = np.array([[0.1, 0., 0.], [5.1, 0., 0.], [0.1, 1., 0.],
                      [3.1, 0., 0.], [3.1, -1., 0.], [3.1, 1., 0.]])
    frames = np.tile(frame, (2, 3, 1, 1))
    steps = np.array([8, 16])
    row = qtb.oxygen_contacts(frames[:, 0], steps, cell)
    assert row["slices"] == 2 and row["first_step"] is None
    assert row["longest_parent_OH_A"] == pytest.approx(1.)
    frames[1, 0, 1] = [3.2, 0., 0.]
    frames[1, 1, 1:3] = [3.2, 0., 0.]
    for c in (cell, cell + np.array([[0., 0., 0.], [.5, 0., 0.], [0., 0., 0.]])):
        got = qtb.oxygen_contacts(frames, steps, c)
        assert got["first_step"] == 16 and got["steps_affected"] == 1
        assert got["last_step_max"] == got["max_in_one_slice"] == 2
        assert got["hydrogen_observations"] == 24 and got["nearer_other_oxygen"] == 3
        assert got["longest_parent_OH_A"] == pytest.approx(2.9)
    frames[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        qtb.oxygen_contacts(frames, steps, cell)


def test_half_means_exclude_middle_but_full_estimate_keeps_it():
    energy, info = qtb.energy_summary(np.array([1., 3., 20., 7., 9.]))
    assert energy[0] == 8.
    assert info["first_half_eV"] == 2 and info["last_half_eV"] == 8
    assert info["frames_per_half"] == 2 and info["change_eV"] == 6
    assert 0 < info["effective_samples"] <= 5


def test_seeds_and_input_cells(tmp_path):
    from ase.io import write
    from bench.pimd import water_box

    for seeds in (("3", "3"), ("-2",)):
        with pytest.raises(ValueError, match="seeds"):
            qtb.run(arguments(tmp_path, "--seeds", *seeds))
    path = tmp_path / "boxes.xyz"
    box = water_box(3)
    write(path, box)
    opts = arguments(tmp_path, "--seeds", "5", "7", "--starts", str(path))
    with pytest.raises(ValueError, match="one start per seed"):
        qtb.run(opts)
    second = box.copy()
    second.cell *= 1.001
    write(path, [box, second])
    with pytest.raises(ValueError, match="same cell"):
        qtb.run(opts)
    with pytest.raises(ValueError, match="two waters"):
        qtb.run(arguments(tmp_path, "--molecules", "1"))


def test_water_control_uses_paired_seed_errors(tmp_path, monkeypatch):
    import hashlib
    import json
    from ase.io import write
    from bench.pimd import water_box
    from support.pimd_helpers import HarmonicTrap

    # Zero spring constant keeps this a periodic free-particle test.
    monkeypatch.setattr("turbomace.load", lambda *a, **kw: HarmonicTrap(0.))
    args = arguments(tmp_path, "--reference-beads", "4", "2", "--segment", "256")
    args.model.write_bytes(b"model")
    qtb.run(args)
    single = json.loads(args.output.read_text())
    assert single["seeds"] == [13] and single["starts_sha256"] is None
    assert single["observations"] == {"first": 8, "last": 32, "count": 4}
    rows = single["runs"]
    assert rows["AdaptiveQTB"]["final_fdt_rms"] is None  # no complete segment yet
    assert rows["PIMD_P4"]["oxygen_contacts"]["slices"] == 16
    assert rows["QTB"]["oxygen_contacts"]["slices"] == 4
    assert single["comparison"]["differences"]["PIMD_P2"]["rdf_OO"]["sem"] is None

    start = tmp_path / "boxes.xyz"
    write(start, [water_box(3), water_box(3, seed=1)])
    args = arguments(tmp_path, "--reference-beads", "4", "2", "--segment", "16",
                     "--group-by", "both", "--seeds", "13", "15", "--starts", str(start))
    qtb.run(args)
    report = json.loads(args.output.read_text())
    assert report["starts_sha256"] == hashlib.sha256(start.read_bytes()).hexdigest()
    assert report["model_sha256"] == hashlib.sha256(args.model.read_bytes()).hexdigest()
    assert [r["seed"] for r in report["replicates"]] == [13, 15]
    comparisons = report["comparison"]
    assert comparisons["reference"] == "PIMD_P4" and comparisons["pairs"] == 2
    runs = [r["runs"] for r in report["replicates"]]
    assert all(np.isfinite(r["AdaptiveQTB_element"]["final_fdt_rms"]) for r in runs)
    feedback = report["feedback_comparison"]
    assert feedback["reference"] == "AdaptiveQTB_atom"
    diffs = feedback["differences"]
    assert list(diffs) == ["AdaptiveQTB_element"]
    delta = [r["AdaptiveQTB_element"]["kinetic_eV_per_molecule"][0]
             - r["AdaptiveQTB_atom"]["kinetic_eV_per_molecule"][0] for r in runs]
    assert diffs["AdaptiveQTB_element"]["kinetic_eV_per_molecule"]["mean"] == pytest.approx(np.mean(delta))
    for key in ("kinetic_eV_per_molecule", "rdf_OH"):
        x = np.array([np.subtract(r["AdaptiveQTB_element"][key], r["PIMD_P4"][key]) for r in runs])
        if key.startswith("kinetic"):
            x = x[:, 0]
        measured = comparisons["differences"]["AdaptiveQTB_element"][key]
        np.testing.assert_allclose(measured["mean"], x.mean(axis=0))
        np.testing.assert_allclose(measured["sem"], np.abs(x[0] - x[1]) / 2)


@pytest.mark.parametrize("fail_after", [0, 1])
def test_water_check_refuses_a_failed_run(tmp_path, monkeypatch, fail_after):
    from types import SimpleNamespace

    import turbomace.md

    def simulate(self, *a, steps, **kw):
        return SimpleNamespace(steps=steps, failed=steps != 2 or fail_after == 0)

    monkeypatch.setattr("turbomace.load", lambda *a, **kw: None)
    monkeypatch.setattr(turbomace.md.MD, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(turbomace.md.MD, "run", simulate)
    opts = arguments(tmp_path)
    opts.model.write_bytes(b"model")
    with pytest.raises(RuntimeError, match="warmup" if fail_after == 0 else "Langevin stopped"):
        qtb.run(opts)
    assert not opts.output.exists()

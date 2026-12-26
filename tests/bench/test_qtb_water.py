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

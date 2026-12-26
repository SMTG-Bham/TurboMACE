"""Check PLUMED benchmark accounting and parity, including the dependency-free control."""

import os

import numpy as np
import pytest

from bench import plumed_walkers


def test_bias_only_control(tmp_path):
    row = plumed_walkers.measure("device", 2, 3, "cpu", 3, 1, 2)
    assert row["atoms"] == 6 and row["steps"] == 3
    assert row["step_us"] > 0 and row["peak_torch_bytes"] is None
    assert row["walker_steps_per_s"] == pytest.approx(6 / np.median(row["timed_step_sum_s"]))
    assert not any(row["step_zero_max_abs"].values())
    with pytest.raises(ValueError, match="positive"):
        plumed_walkers.measure("device", 1, 1, "cpu", 0, 1, 1)
    for variant, stride in [("print", 1), ("sparse", 100)]:
        text = plumed_walkers._input(tmp_path, variant).read_text()
        assert f"STRIDE={stride} " in text


@pytest.mark.skipif(not os.getenv("PLUMED_KERNEL"), reason="requires PLUMED_KERNEL")
@pytest.mark.parametrize("variant", ["managed", "passthrough", "plumed-cpp"])
def test_fixed_walker_path(variant, tmp_path):
    import torch

    if variant == "plumed-cpp":
        pytest.importorskip("turbomace._plumed_native")
    state = plumed_walkers._state(3, 4, "cpu")
    bias = plumed_walkers._bias(variant, 3, tmp_path)
    bias.setup(state, plumed_walkers.DT)
    try:
        for step in range(5):
            # Different centres expose accidental permutations of walker results.
            state.q[:, 1::3, 1] += torch.tensor([0.01, -0.02, 0.03])
            outputs = bias.evaluate(step, state)
            bias.commit(step)
            errors = plumed_walkers._check_reference(outputs, state, 3)
            assert max(errors.values()) < 1.e-12
    finally:
        bias.close()

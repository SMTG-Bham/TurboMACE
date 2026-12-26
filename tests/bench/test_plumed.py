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


def test_measure_separates_warmup_and_profile(monkeypatch):
    from bench import plumed_md

    calls = []

    def fake(tm, structures, variant, steps, root, ensemble, **kwargs):
        assert os.environ["TM_PIMD_SYNC"] == "1"
        assert os.environ["TM_MD_SYNC"] == "16"
        calls.append((steps, kwargs["profile"]))
        return {"force_retries": 2} if kwargs["profile"] else 1. + steps / 8.

    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    monkeypatch.setenv("TM_MD_SYNC", "16")
    monkeypatch.setattr(plumed_md, "_run", fake)
    row = plumed_md.measure(None, [range(3), range(6)], "eager", 8, 2, 2, beads=4, profile=True)
    assert os.environ["TM_PIMD_SYNC"] == "8"
    assert calls == [(2, False), (2, False), (8, False), (2, False), (8, False), (8, True)]
    assert row["diagnostics"] == {"force_retries": 2}
    assert row["step_ms"] == 125. and row["wall_s"] == 2.
    assert row["seconds_short_long"] == [(1.25, 2.)] * 2
    assert row["setup_fit_ms"] == 1000.
    assert row["atom_steps_per_s"] == 36.
    assert row["bead_atom_steps_per_s"] == 144.


def test_incomplete_md_is_not_a_timing(monkeypatch):
    from types import SimpleNamespace
    from bench import plumed_md

    def incomplete(*args, **kwargs):
        plumed_md._check_finished([SimpleNamespace(steps=5, failed=True)], 1, 8, "eager")

    monkeypatch.delenv("TM_MD_SYNC", raising=False)
    monkeypatch.setattr(plumed_md, "_run", incomplete)
    with pytest.raises(RuntimeError, match="step 5 of 8"):
        plumed_md.measure(None, [range(3)], "eager", 8, 2, 1)
    assert "TM_MD_SYNC" not in os.environ
    with pytest.raises(RuntimeError, match="returned 0 of 2"):
        plumed_md._check_finished([], 2, 9, "none")
    with pytest.raises(RuntimeError, match="structure 0 stopped"):
        plumed_md._check_finished([SimpleNamespace(steps=8, failed=False, stopped=True)], 1, 8, "print")


@pytest.mark.parametrize("options", [
    ["--short", "3", "--steps", "3"], ["--short", "-1"], ["--repeats", "0"],
    ["--beads", "0"], ["--checkpoint-interval", "3"], ["--beads", "4", "--variants", "energy"],
    ["--beads", "1", "--checkpoint-interval", "-1"],
])
def test_invalid_protocol_before_loading_model(options):
    from bench import plumed_md

    with pytest.raises(SystemExit) as exc:
        plumed_md.main(["--model", "unused.tmace", *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("beads", [0, 1, 4])
def test_profile_without_plumed(beads, monkeypatch):
    from bench import plumed_md
    from support.relax_helpers import LJModel, thermal_argon

    monkeypatch.delenv("PLUMED_KERNEL", raising=False)
    atoms = thermal_argon((2, 2, 2), 40., 7, 5.26)
    row = plumed_md.measure(LJModel(), [atoms], "native", 2, 0, 1, beads=beads, profile=True)
    assert row["diagnostics"]["steps"] == 2
    assert row["atoms"] == len(atoms)
    assert row["wall_s"] > 0 and row["driver"] == ("pimd" if beads else "md")


def test_trace_counts_only_reported_copies_and_waits():
    from bench.plumed_md import _trace_totals

    report = _trace_totals([
        {"cat": "gpu_memcpy", "name": "HtoD", "args": {"bytes": 16}},
        {"cat": "gpu_memcpy", "name": "HtoD", "args": {"bytes": 8}},
        {"cat": "gpu_memcpy", "name": "DtoH"},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "dur": 2.5},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "dur": 1.25},
        {"cat": "cuda_runtime", "name": "cudaMemcpyAsync", "dur": 30},
        {"cat": "cpu_op", "name": "cudaStreamSynchronize", "dur": 40},
    ])
    assert report == {"copy_bytes": {"HtoD": 24}, "synchronize_us": {"cudaStreamSynchronize": 3.75}}

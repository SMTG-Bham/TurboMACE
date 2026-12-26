"""Check PLUMED benchmark accounting and parity, including the dependency-free control."""

import json
import os

import numpy as np
import pytest
from support.devices import requires_cuda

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


@pytest.mark.parametrize("variant", ["device", "managed", "passthrough", "plumed-cpp", "print", "sparse", "metad"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
def test_distinct_centroids_and_hill_forces(variant, device):
    if variant != "device" and not os.getenv("PLUMED_KERNEL"):
        pytest.skip("requires PLUMED_KERNEL")
    if variant == "plumed-cpp":
        pytest.importorskip("turbomace._plumed_native")
    row = plumed_walkers.check_path(variant, 3, 4, device)
    if variant != "device":
        assert row["plumed"]["kernel"]
    assert row["steps"] == (102 if variant == "sparse" else 22)
    assert row["hills_per_walker"] == (2 if variant == "metad" else 0)
    assert max(row["max_abs"].values()) < 1.e-10


def test_check_only_and_timed_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUMED_NUM_THREADS", "1")
    output = tmp_path / "walkers.json"
    args = ["--walkers", "2", "--beads", "1", "--variants", "device", "--output", str(output)]
    plumed_walkers.main(args + ["--check-only"])
    row, = json.loads(output.read_text())["rows"]
    assert row["fixed_path"]["steps"] == 22 and "step_us" not in row
    plumed_walkers.main(args + ["--warmup", "1", "--steps", "2", "--repeats", "1"])
    timed, = json.loads(output.read_text())["rows"]
    assert timed["step_us"] > 0 and timed["fixed_path"] == row["fixed_path"]


@pytest.mark.parametrize("variant", ["print", "sparse", "metad"])
def test_reject_swapped_walkers_and_shifted_clocks(tmp_path, variant):
    path = np.linspace([.91, .94], [1.02, 1.05], 102)
    hills = path[[10, 20]]
    filename = "HILLS" if variant == "metad" else "COLVAR"
    for w in range(2):
        directory = tmp_path / f"w{w}"
        directory.mkdir()
        if variant == "metad":
            rows = [[i * plumed_walkers.DT, path[i, w], .02, .005 * 8 / 7, 8.] for i in (10, 20)]
        else:
            steps = np.arange(0, len(path), 1 if variant == "print" else 100)
            d = path[steps, w]
            rows = np.column_stack([steps * plumed_walkers.DT, d, 10. * (d - plumed_walkers.AT)**2])
        np.savetxt(directory / filename, rows)

    def check():
        plumed_walkers._check_files(tmp_path, variant, path, hills)

    check()
    first = tmp_path / "w0" / filename
    original = np.loadtxt(first)
    first.write_bytes((tmp_path / "w1" / filename).read_bytes())
    with pytest.raises(AssertionError):
        check()
    for bad in (original[:-1], original.copy()):
        bad = bad.copy()
        if len(bad) == len(original):
            bad[-1, 0] += plumed_walkers.DT
        np.savetxt(first, bad)
        with pytest.raises(AssertionError):
            check()


def test_restraint_conventions():
    from bench.plumed_md import _restraint

    assert _restraint("device", 0) == "upper-only"
    assert _restraint("device", 1) == "two-sided"
    for beads in (0, 4):
        assert _restraint("native", beads) == _restraint("plumed", beads) == "two-sided"
        assert not any(_restraint(v, beads) for v in ("none", "eager", "energy"))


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


def test_grid_checks_every_deposition(tmp_path):
    from bench import plumed_metad_grid as grid

    xs = grid.walk(5)
    rows = np.array([[i * grid.DT, x, grid.SIGMA, 0.01, grid.BIASF] for i, x in enumerate(xs[1:], start=1)])
    path = tmp_path / "HILLS"
    np.savetxt(path, rows)
    grid._check_hills(path, xs)
    rows[2, 0] = rows[1, 0]
    np.savetxt(path, rows)
    with pytest.raises(AssertionError):
        grid._check_hills(path, xs)
    np.savetxt(path, rows[:-1])
    with pytest.raises(RuntimeError, match="hill count"):
        grid._check_hills(path, xs)


def test_missing_grid_kernel(monkeypatch, capsys):
    from bench import plumed_metad_grid as grid

    monkeypatch.setattr("turbomace.pimd.plumed.plumed_kernel", lambda: None)
    monkeypatch.setenv("PLUMED_NUM_THREADS", "1")
    with pytest.raises(SystemExit):
        grid.main([])
    assert "set PLUMED_KERNEL" in capsys.readouterr().err


@pytest.mark.skipif(not os.getenv("PLUMED_KERNEL"), reason="requires PLUMED_KERNEL")
def test_grid_fixed_history_matches_native(tmp_path):
    from bench import plumed_metad_grid as grid

    pytest.importorskip("turbomace._plumed_native")
    xs = grid.walk(21)
    probes = np.linspace(1.95, 2.05, 11)
    results = []
    for backend in ("python", "native"):
        folder = tmp_path / backend
        grid.deposit(folder, (120, True), xs, backend)
        hills = (folder / "HILLS").read_text()
        _, _, energy, force, boundary = grid.restart_and_probe(folder, (120, True), hills, probes, 1, backend)
        assert "outside the grid" in boundary
        results.append((hills, energy, force))
    assert results[0][0] == results[1][0]
    np.testing.assert_array_equal(results[0][1:], results[1][1:])

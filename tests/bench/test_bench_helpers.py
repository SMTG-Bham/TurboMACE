"""Shared bench helpers (#F32/F33): one peak-RSS rule, one OOM rule and one perovskite/MgO builder."""

import types

import pytest

from bench import suite


def test_symmetrix_exports_track_model_and_extractor_inputs(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import torch
    from bench import compare_common as cc

    model = torch.nn.Linear(1, 1)
    model.register_buffer("cutoff", torch.tensor(4.))
    monkeypatch.setattr(cc.sys, "executable", str(tmp_path / "python"))
    exe = tmp_path / "symmetrix_extract_mace"
    exe.write_text("extractor v1")
    extracted = []

    def extract(command, *, cwd, **kw):
        saved = torch.load(command[2], weights_only=False)
        result = Path(cwd) / "result.json"
        result.write_text(json.dumps({"cutoff": saved.cutoff.item()}))
        if saved.cutoff == 0:
            raise RuntimeError("interrupted extraction")
        extracted.append(command)

    monkeypatch.setattr(cc.subprocess, "run", extract)
    first = cc.symmetrix_json(model, [6, 1], tmp_path)
    assert first == cc.symmetrix_json(model, [1, 6], tmp_path) and len(extracted) == 1
    model.cutoff.fill_(6)
    second = cc.symmetrix_json(model, [1, 6], tmp_path)
    assert json.loads(second.read_text())["cutoff"] == 6 and json.loads(first.read_text())["cutoff"] == 4
    assert cc.symmetrix_json(model, [6], tmp_path) != second
    exe.write_text("extractor v2")
    assert cc.symmetrix_json(model, [1, 6], tmp_path) != second
    files = set(first.parent.iterdir())
    model.cutoff.zero_()
    with pytest.raises(RuntimeError, match="interrupted extraction"):
        cc.symmetrix_json(model, [1, 6], tmp_path)
    assert set(first.parent.iterdir()) == files


@pytest.mark.parametrize("field,shape", [("signed_band_eV2", (3, 6)), ("force_constants", (2, 6, 6))])
def test_phonon_sweep_compares_matching_arrays(tmp_path, field, shape):
    import numpy as np
    from bench.phonon_sweep import errors

    candidate, reference = tmp_path / "candidate.npz", tmp_path / "reference.npz"
    array = np.ones(shape)
    np.savez(reference, **{field: array})
    np.savez(candidate, **{field: array[:1]})
    with pytest.raises(ValueError, match=f"{field}: candidate shape"):
        errors(candidate, reference)
    np.savez(candidate, **{field: array + 2})
    assert errors(candidate, reference)[field] == {"max_abs": 2., "rms": 2.}


def test_pimd_precision_scales_production_time_and_pools_independent_walkers():
    import numpy as np

    from bench.pimd_ipi import precision_report

    steps = np.arange(0, 11, 2)
    x = np.array([50, 40, 1, 2, 3, 4]) * .002
    # Two atoms per walker. Mask the initial rows and convert eV to meV/atom.
    series = [x, 2*x]
    sem = 1.25  # the scatter of the means 2.5 and 5, larger than the walkers' own errors
    result = precision_report(series, steps, 2, 2, sem/2, wall=12, active=10, total_steps=10)
    assert result["mean_meV_per_atom"] == pytest.approx(3.75)
    assert result["sem_meV_per_atom"] == pytest.approx(sem)
    assert result["samples_per_walker"] == 4
    assert result["projected_wall_s"] == pytest.approx(4 + 4*8)


@pytest.mark.parametrize("clients,override,expected_device,ratio", [
    (["cpu:1"], [], "cpu", "2.00x"),
    (["cpu:1", "cuda:1"], [], "cuda", "4.00x"),
    (["cpu:1", "cuda:1"], ["--pimd-device", "cpu"], "cpu", "2.00x"),
    (["cpu:1"], ["--pimd-device", "cuda"], "cuda", None),
])
def test_ipi_speed_ratio_uses_the_same_device(clients, override, expected_device, ratio, monkeypatch, capsys):
    import sys

    import torch
    import turbomace
    from bench import pimd_ipi

    def ipi(*args, **kwargs):
        device = args[6]
        return dict(device=device, forces="socket", clients=1, bead_evaluations_per_s=10 if device == "cpu" else 5)

    def native(model, atoms, beads, steps, walkers, repeat, warmup, device, **kwargs):
        assert device == expected_device
        return dict(device=device, forces="native", walkers=walkers, bead_evaluations_per_s=20)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(turbomace._core, "has_cuda", True)
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: None)
    monkeypatch.setattr(pimd_ipi, "run_ipi", ipi)
    monkeypatch.setattr(pimd_ipi, "run_pimd", native)
    pimd_ipi.main(["--model", "test", "--ipi", sys.executable, "--system", "molecule",
                   "--clients", *clients, "--walkers", "1", *override])
    line = capsys.readouterr().out.splitlines()[-1]
    if ratio is None:
        assert "i-PI rate" not in line
    else:
        assert f"{ratio} the best i-PI rate on {expected_device}" in line


@pytest.mark.parametrize("platform,maxrss,expected", [("linux", 1536, 1536 * 1024), ("darwin", 1536, 1536)])
def test_peak_rss_is_bytes_on_linux_and_macos(monkeypatch, platform, maxrss, expected):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(suite.sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=maxrss))
    assert suite._peak_rss_bytes() == expected and type(suite._peak_rss_bytes()) is int


def test_bloch_cpu_peak_uses_the_shared_rss_units(monkeypatch):
    from bench import phonon_bloch as bloch

    resource = pytest.importorskip("resource")
    monkeypatch.setattr(suite, "sys", types.SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=512 * 2**20))
    assert bloch._peak("cpu") == 512
    monkeypatch.setattr(suite, "_peak_rss_bytes", lambda: None)
    assert bloch._peak("cpu") is None


def test_bloch_peak_on_indexed_cuda_device(monkeypatch):
    import torch
    from bench import phonon_bloch as bloch

    calls = []
    for fn in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        def record(device, name=fn):
            calls.append((name, device))
            return 5 * 2**20
        monkeypatch.setattr(torch.cuda, fn, record)
    bloch._reset("cpu")
    bloch._reset("cuda:1")
    assert bloch._peak("cuda:1") == 5
    assert calls == [("synchronize", "cuda:1"), ("reset_peak_memory_stats", "cuda:1"),
                     ("max_memory_allocated", "cuda:1")]


def test_dispersion_rss_keeps_its_mib_unit(monkeypatch):
    from bench import dispersion_cpu

    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: 3 * 2**20)
    assert dispersion_cpu._maxrss_mb() == 3.0
    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: None)
    assert dispersion_cpu._maxrss_mb() != dispersion_cpu._maxrss_mb()  # NaN without the resource module


# Every allocation-failure message the plan drivers have recorded or can see,
# and messages that must stay "failed". The rule in bench.plan.common is the union of the old drv rule ("failed to
# allocate", Symmetrix-XL's Kokkos) and the old kernels rule (a bare "oom" token).
OOM_MESSAGES = [
    "OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "RuntimeError: CUDA error: out of memory",
    "torch.OutOfMemoryError: CUDA out of memory.",
    "RuntimeError: cudaMalloc failed: out of memory",
    "RuntimeError: std::bad_alloc",
    "MemoryError: std::bad_alloc",
    'RuntimeError: Kokkos ERROR: Cuda memory space failed to allocate 3.721 GiB (label="").',
    "RuntimeError('Kokkos ERROR: Cuda memory space failed to allocate 2.84 GiB (label=\"MACE H1 adjoint\").')",
    "worker killed: oom",
]
NOT_OOM_MESSAGES = [
    "ValueError: unknown variant",
    "RuntimeError: CUDA error: an illegal memory access was encountered",
    "KeyError: 'room'",
    "worker exit -9: Killed",
    "RuntimeError: zoom level oomph",
]


@pytest.mark.parametrize("message", OOM_MESSAGES)
def test_plan_drivers_classify_allocation_failures_as_oom(message):
    from bench.plan import common

    assert common.is_oom(message)


@pytest.mark.parametrize("message", NOT_OOM_MESSAGES)
def test_plan_drivers_keep_other_failures_failed(message):
    from bench.plan import common

    assert not common.is_oom(message)


def _same_atoms(a, b):
    import numpy as np

    return (np.array_equal(a.numbers, b.numbers) and np.array_equal(a.positions, b.positions)
            and np.array_equal(a.cell.array, b.cell.array) and np.array_equal(a.pbc, b.pbc))


def test_perovskite_builders_are_one_builder():
    pytest.importorskip("ase")
    from bench.plan import probe
    from bench.structures import perovskite

    case = {"structure": {"kind": "perovskite", "repeat": 2, "seed": 4}, "batch": 2}
    suite_atoms = suite._structures(case, [8, 22, 38])
    assert all(_same_atoms(at, perovskite(2, seed=4 + i)) for i, at in enumerate(suite_atoms))
    assert _same_atoms(probe.perovskite(135, seed=3), perovskite(3, seed=3))
    assert len(probe.perovskite(1001)) == 1080 and len(perovskite((2, 3, 4))) == 120


def test_mgo_builders_share_one_recipe():
    pytest.importorskip("ase")
    from bench.structures import mgo
    from bench.sweep_relax import structures_of

    assert all(_same_atoms(a, b) for a, b in zip(structures_of(64, 3, 2), mgo((2, 2, 2), 3, 2, rng_seed=66)))
    first, second = mgo((1, 1, 1), 2), mgo((1, 1, 1), 2, seed=0)
    assert all(_same_atoms(a, b) for a, b in zip(first, second)) and not _same_atoms(first[0], first[1])


def test_peak_footprint_is_reported_on_macos_only():
    import sys

    peak = suite._peak_footprint_bytes()
    if sys.platform == "darwin":
        assert isinstance(peak, int) and peak >= suite._peak_rss_bytes() // 64 > 0
    else:
        assert peak is None


def test_bloch_worst_band_separates_probes_mesh_and_interpolation():
    import numpy as np
    from bench.phonon_bloch import _errors

    # At N = 8 all four mesh samples are commensurate. The three extra probes
    # miss the largest discrepancy, a sign change near zero at (3, 5, 4) / 8.
    q = np.array([[0., 0., 0.], [.375, .625, .5], [.5, .5, 0.], [0., .5, 0.],
                  [0., 0., 0.], [.125, 0., 0.], [.125] * 3, [1/3, 0., 0.], [1/3] * 3])
    ref = np.tile([-.000085, .006], (len(q), 1))
    e = ref.copy()
    e[1, 0] = .000340
    e[[0, 4], 1] -= .000039
    e[5, 1] += .000022
    e[7, 1] += .001
    result = _errors(q, ref, e[:, ::-1], 4, 0, 8)
    assert result["commensurate_samples"] == 4
    assert result["commensurate_error_mev"] == pytest.approx(.039)
    assert result["path_error_mev"] == pytest.approx(.425)
    worst = result["worst"]
    assert worst["interpolated"] is None
    assert worst["commensurate"] == worst["path"]
    assert worst["path"]["q"] == q[1].tolist() and worst["path"]["band"] == 0
    assert worst["path"]["bloch_mev"] < 0 < worst["path"]["measured_mev"]
    assert worst["gamma"]["difference_mev"] == pytest.approx(-.039)
    assert worst["nonzero_probes"]["index"] == 5
    assert worst["above_5_mev"]["error_mev"] == pytest.approx(.039)
    odd = _errors(q, ref, e, 4, 1, 3)
    assert odd["commensurate_samples"] == 1
    assert odd["worst"]["interpolated"]["index"] == 1
    assert odd["commensurate_error_mev"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="counts"):
        _errors(q, ref, e[:, :1], 4, 1, 3)
    e[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _errors(q, ref, e, 4, 0, 8)


def test_bloch_gamma_check_distinguishes_row_sums_from_reciprocity():
    import numpy as np
    from bench.phonon_bloch import _gamma_check

    g = np.kron([[1., -1.], [-1., 1.]], np.eye(3))
    base = _gamma_check([g], [1., 2.], 0)
    assert base["row_sum_ev_a2"] == base["antisymmetric_ev_a2"] == 0
    assert base["triangle_difference_mev"] < 1.e-5
    assert base["translation_weight"] == pytest.approx(1.)
    # Invert the force constants. The genuine instability now sorts first.
    assert _gamma_check([-g], [1., 2.], 0)["translation_weight"] < 1.e-12
    assert _gamma_check([-g], [1., 2.], 4)["translation_weight"] == pytest.approx(1.)
    g[0] *= 1.01
    result = _gamma_check([g, np.zeros_like(g)], [1., 2.], 0)
    assert result["row_sum_ev_a2"] == 0
    assert result["antisymmetric_ev_a2"] == pytest.approx(.01)
    assert result["triangle_difference_mev"] > 1
    with pytest.raises(ValueError, match="finite"):
        _gamma_check([g], [1.], 0)


def test_bloch_probe_report_and_input_guards(tmp_path, monkeypatch):
    import hashlib
    import json

    from ase.build import bulk
    from bench import phonon_bloch as cli
    from support.model_cases import variant_export

    model, output = tmp_path / "test.tmace", tmp_path / "out.json"
    variant_export("residual").save(str(model))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    monkeypatch.setattr(cli, "_structures", lambda: {"diamond": bulk("C", "diamond", a=3.57)})
    args = [str(model), "--structures", "diamond", "--supercells", "2", "--chunk", "2", "--max-batch", "2",
            "--delta", ".005", "--probes-only"]
    for extra in (["--mesh", "2"], ["--chunk", "0"], ["--delta", "nan"], ["--delta", "0"],
                  ["--max-batch", "0"], ["--structures", "missing"], ["--json", str(model)]):
        with pytest.raises(SystemExit) as exc:
            cli.main(args + extra)
        assert exc.value.code == 2
    assert hashlib.sha256(model.read_bytes()).hexdigest() == digest
    for extra in (["--points", "8"], ["--mesh", "65"], ["--mesh", "2", "--max-atoms", "-1"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(args[:-1] + ["--commensurate", *extra])
        assert exc.value.code == 2
    cli.main(args + ["--json", str(output), "--commensurate", "--coloring", "--symmetry", "--max-atoms", "80"])
    data = json.loads(output.read_text())
    assert data["model_sha256"] == digest and data["probes_only"]
    assert data["symmetry"] and data["coloring"] and data["max_atoms"] == 80
    assert (data["precision"], data["radial"]) == ("fp64", "exact")
    bloch, direct, finite = data["rows"]
    assert bloch["qpoints"] == direct["qpoints"] == finite["qpoints"] == finite["commensurate_samples"] == 3
    assert direct["method"] == "commensurate" and direct["evaluations"] > 0
    assert direct["atoms_evaluated"] > 0 and sum(direct["cells"]) <= 8
    assert direct["worst"]["path"] == direct["worst"]["probes"]
    assert finite["evaluations"] > 0 and finite["rebuilt"] > 0
    assert finite["delta"] == .005 and finite["max_batch"] == 2
    assert finite["seconds"] == pytest.approx(finite["displacement_seconds"] + finite["band_seconds"])
    assert finite["worst"]["commensurate"] == finite["worst"]["probes"]
    assert finite["gamma_check"]["row_sum_ev_a2"] < 1.e-10
    assert finite["worst"]["interpolated"] is None


def test_phonon_frontends_alternate_processes_and_agree(tmp_path):
    import json

    from ase.build import bulk
    from ase.io import write

    from bench.phonon_frontends import main
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    model, structure, out = tmp_path / "model.tmace", tmp_path / "C.xyz", tmp_path / "report.json"
    export_model(make_model(**VARIANTS["residual"])).save(str(model))
    write(structure, bulk("C", "diamond", a=3.57))
    main(["--model", str(model), "--structure", str(structure), "--supercell", "1", "1", "1", "--delta", ".01",
          "--precision", "fp64", "--radial", "exact", "--samples", "2", "--rounds", "2", "--out", str(out)])
    report = json.loads(out.read_text())
    assert [(p["round"], p["order"]) for p in report["processes"]["native"]] == [(0, 0), (1, 1)]
    assert [(p["round"], p["order"]) for p in report["processes"]["ase"]] == [(0, 1), (1, 0)]
    row, = report["summary"]
    assert row["native_vs_ase"]["force_constants"]["max_abs"] < 1e-10
    assert row["native_min_wall_seconds"] > 0 and row["ase_min_wall_seconds"] > 0
    assert all(len(v) == 2 for memory in report["memory"].values() for v in memory.values())


def test_phonon_displacements_reports_every_strategy_against_the_first(tmp_path, capsys):
    import json

    from ase.build import bulk
    from ase.io import write

    from bench.phonon_displacements import main
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    model, structure, out = tmp_path / "model.tmace", tmp_path / "C.extxyz", tmp_path / "report.json"
    export_model(make_model(**VARIANTS["residual"])).save(str(model))
    write(structure, bulk("C", "diamond", a=3.57))
    main([str(model), "--structure", str(structure), "--supercells", "1", "--repeats", "1", "--json", str(out)])
    every, distinct = json.loads(out.read_text())["rows"]
    # one undisplaced cell: the supercell is the input cell
    assert (every["strategy"], every["evaluations"], every["rebuilt"]) == ("all", 13, 0)
    assert (distinct["strategy"], distinct["evaluations"], distinct["rebuilt"]) == ("symmetry", 2, 11)
    assert every["scaled_qpoints"] == distinct["scaled_qpoints"]
    assert every["single_cell"] and distinct["single_cell"]
    assert len(every["scaled_qpoints"]) == 20 and [0., 0., 0.] not in every["scaled_qpoints"]
    for row in (every, distinct):
        assert len(row["energies_mev"]) == 20 and all(len(bands) == 6 for bands in row["energies_mev"])
        gamma = row["gamma"]
        assert len(row["reference_instability_range"]) == 20
        for pair, bands in zip(row["reference_instability_range"], every["energies_mev"], strict=True):
            assert pair[0] <= sum(e < -.05 for e in bands) <= pair[1]
        lo, hi = gamma["reference_instability_range"]
        assert lo <= every["gamma"]["unstable_modes"] <= hi
        assert len(gamma["energies_mev"]) == gamma["sampled_modes"] == 6
        assert gamma["bound_excess_mev2"] < 1.e-9 and row["bound_excess_mev2"] < 1.e-9
        assert len(gamma["uncertain_indices"]) == gamma["uncertain_signs"]
        [sample] = row["submissions"]
        assert sample["batches"] == len(sample["batch_sizes"]) == len(sample["batch_atoms"])
        assert sample["evaluations"] == sum(sample["batch_sizes"]) == row["evaluations"]
        assert sum(sample["batch_atoms"]) == 2 * row["evaluations"] and sample["force_seconds"] > 0
    assert every["force_constant_error"] == 0 and distinct["force_constant_error"] < 1e-9
    assert distinct["energy_error_mev"] < 1e-3 and distinct["seconds"] > 0
    assert abs(distinct["heat_capacity_error"]) < 1e-6 and distinct["estimated_error"] is None
    assert set(distinct["heat_capacity_errors"]) == {"30", "100", "300"}
    assert distinct["heat_capacity_errors"]["300"] == distinct["heat_capacity_error"]
    assert distinct["acoustic_error"] < 1e-10 and distinct["samples_s"] == [distinct["seconds"]]
    assert distinct["stabilized"] == distinct["destabilized"] == 0
    assert every["squared_energy_error_mev2"] == every["squared_energy_bound_mev2"] == 0
    assert distinct["squared_energy_error_mev2"] <= distinct["squared_energy_bound_mev2"] + 1.e-9
    assert distinct["squared_energy_bound_mev2"] <= distinct["row_sum_bound_mev2"]
    assert 0 <= distinct["uncertain_signs"] <= distinct["row_sum_uncertain_signs"] <= distinct["sampled_modes"] == 20 * 6
    assert sum(" structures " in line for line in capsys.readouterr().out.splitlines()) == 2


@pytest.mark.parametrize("flags,method,passes,acoustic", [
    ([], "frederiksen", 3, True), (["--no-acoustic"], "frederiksen", 3, False),
    (["--raw"], "standard", 0, False),
])
def test_displacement_isolates_acoustic_correction(flags, method, passes, acoustic, tmp_path, monkeypatch):
    import json
    import turbomace
    from bench.phonon_displacements import main
    from support.vibration_helpers import HarmonicModel
    from turbomace.phonons import Phonons

    calls = []
    run = Phonons.run

    def observe(self, *args, **kwargs):
        calls.append((self.method.lower(), self.symmetrize, self.acoustic))
        return run(self, *args, **kwargs)

    monkeypatch.setattr(Phonons, "run", observe)
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: HarmonicModel())
    model, path = tmp_path / "model.tmace", tmp_path / "audit.json"
    model.touch()
    main([str(model), "--structures", "si", "--supercells", "1", "--repeats", "1", "--strategies", "all",
          "--json", str(path), *flags])
    assert calls == [(method, passes, acoustic)] * 2
    data = json.loads(path.read_text())
    assert data["acoustic"] is acoustic and data["raw"] == ("--raw" in flags)


@pytest.mark.parametrize("fail,label", [
    (0, "symmetry, warm-up"), (1, "all, repeat 1"), (2, "symmetry, repeat 1"),
    (3, "symmetry, repeat 2"), (4, "all, repeat 2"),
])
def test_displacement_timing_rejects_a_single_failed_batch(fail, label):
    from ase.build import bulk
    from bench.phonon_displacements import compare
    from support.vibration_helpers import HarmonicModel

    class OneFailure(HarmonicModel):
        def compute(self, *args, **kwargs):
            self.nan_element = 6 if len(self.calls) == fail else None
            return super().compute(*args, **kwargs)

    model = OneFailure()
    args = types.SimpleNamespace(delta=.01, max_batch=256, symprec=1.e-5, raw=False, repeats=2, qpoints=3)
    with pytest.raises(RuntimeError, match=f"diamond, {label}.*nonfinite"):
        compare(model, "diamond", bulk("C", "diamond", a=3.57), 1, ["all", "symmetry"], args)
    assert len(model.calls) == fail + 1


@pytest.mark.parametrize("bad", ["energy", "constants", "coloring_error", "time"])
def test_displacement_timing_checks_outputs_even_for_successful_calls(monkeypatch, bad):
    from ase.build import bulk
    from bench import phonon_displacements as bench
    from support.vibration_helpers import HarmonicModel
    from turbomace.phonons import Phonons

    original = Phonons.run

    def run(*args, **kwargs):
        result, stats = original(*args, **kwargs)
        assert not result.failed
        if bad == "constants":
            result.get_force_constants = lambda: [float("inf")]
        elif bad != "time":
            setattr(result, bad, float("nan"))
        return result, stats

    monkeypatch.setattr(Phonons, "run", run)
    if bad == "time":
        monkeypatch.setattr(bench, "time", types.SimpleNamespace(perf_counter=lambda: 1.))
    args = types.SimpleNamespace(delta=.01, max_batch=256, symprec=1.e-5, raw=False, repeats=1, qpoints=3)
    model = HarmonicModel()
    with pytest.raises(RuntimeError, match="diamond, all, warm-up.*(nonfinite|invalid elapsed time)"):
        bench.compare(model, "diamond", bulk("C", "diamond", a=3.57), 1, ["all"], args)
    assert len(model.calls) == 1


@pytest.mark.parametrize("sign", [-1., 1.])
def test_displacement_internal_modes_distinguish_a_stretch_from_a_saddle(sign):
    import numpy as np
    from ase import Atoms
    from bench.phonon_displacements import _internal_basis, _internal_energies
    from turbomace import units

    # An unequal-mass diatomic needs just one mode at sqrt(k / reduced mass).
    axis = np.array([1., 2., -2.]) / 3
    atoms = Atoms("H2", positions=[[0., 0., 0.], axis], masses=[1., 2.])
    atoms.translate([3., -4., 1.])
    basis = _internal_basis(atoms)
    assert basis.shape == (6, 1)
    v = np.r_[axis, -axis]
    k = 4. * sign
    energy, = _internal_energies(k * np.outer(v, v), basis)
    assert energy == pytest.approx(sign * units.hbar * np.sqrt(abs(k) * 1.5))


@pytest.mark.parametrize("change", ["pbc", "single", "mass", "fixed", "field", "coincident"])
def test_displacement_molecule_scope(change):
    from ase.build import molecule
    from ase.constraints import FixAtoms
    from bench.phonon_displacements import _internal_basis

    a = molecule("H2O")
    if change == "pbc":
        a.pbc[1] = True
    elif change == "single":
        a = a[:1]
    elif change == "mass":
        a.set_masses([0., 1., 2.])
    elif change == "fixed":
        a.set_constraint(FixAtoms([0]))
    elif change == "field":
        a.info["external_field"] = [0., .1, 0.]
    else:
        a.positions[:] = 0.
    with pytest.raises(ValueError, match="molecule|rotation"):
        _internal_basis(a)


@pytest.mark.parametrize("flags", [
    ["--nfree", "4"], ["--molecule", "m.xyz", "--supercells", "1"],
    ["--molecule", "m.xyz", "--qpoints", "2"], ["--molecule", "m.xyz", "--raw"],
    ["--molecule", "m.xyz", "--nfree", "4", "--strategies", "both"],
    ["--molecule", "m.xyz", "--structure", "s.xyz"], ["--repeats", "0"],
    ["--audit-columns"], ["--audit-columns", "--strategies", "both", "hops2"],
    ["--delta", "inf"], ["--delta", "nan"], ["--delta", "0"], ["--max-batch", "0"],
    ["--molecule", "m.xyz", "--no-acoustic"], ["--raw", "--no-acoustic"],
    ["--molecule", "m.xyz", "--supercell-shape", "2", "1", "1"], ["--supercell-shape", "0", "1", "1"],
    ["--supercells", "1", "--supercell-shape", "2", "1", "1"],
])
def test_displacement_rejects_mixed_settings_before_loading_the_model(flags):
    from bench.phonon_displacements import main

    with pytest.raises(SystemExit) as invalid:
        main(["unused.tmace", *flags])
    assert invalid.value.code == 2


def test_displacement_molecular_timing_with_both_stencils(tmp_path, variant_cases):
    import hashlib
    import json
    from ase.build import molecule
    from ase.io import write
    from bench.phonon_displacements import main

    model, geom, out = tmp_path / "p.tmace", tmp_path / "ch4.extxyz", tmp_path / "out.json"
    variant_cases("residual")[0][0].save(str(model))
    write(geom, molecule("CH4"))
    args = [str(model), "--molecule", str(geom), "--repeats", "2", "--radial", "exact", "--delta", ".003"]
    for source in (geom, model):
        original = source.read_bytes()
        with pytest.raises(SystemExit):
            main([*args, "--json", str(source)])
        assert original == source.read_bytes()
    for points in (2, 4):
        main([*args, "--json", str(out), "--nfree", str(points)])
        data = json.loads(out.read_text())
        assert data["qpoints"] is None and data["nfree"] == points and data["radial"] == "exact"
        assert data["acoustic"] is None
        assert data["input_sha256"] == hashlib.sha256(geom.read_bytes()).hexdigest()
        assert data["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
        full, reduced = data["rows"]
        for row in (full, reduced):
            assert row["supercell"] is None and len(row["internal_energies_mev"]) == 9
            lo, hi = row["reference_instability_range"]
            assert lo <= full["unstable_modes"] <= hi
            assert "gamma" not in row and "scaled_qpoints" not in row
            assert len(row["submissions"]) == 2
            assert all(sum(s["batch_sizes"]) == row["evaluations"] for s in row["submissions"])
            assert row["squared_energy_error_mev2"] <= row["squared_energy_bound_mev2"] + 1.e-9
            assert row["squared_energy_bound_mev2"] <= row["row_sum_bound_mev2"]
            assert 0 <= row["uncertain_signs"] <= row["row_sum_uncertain_signs"] <= row["sampled_modes"] == 9
            assert len(row["samples_s"]) == 2 and min(row["samples_s"]) > 0
        assert full["evaluations"] == 1 + 15 * points
        assert reduced["evaluations"] == 1 + 3 * points // 2
        assert reduced["rebuilt"] + reduced["evaluations"] == full["evaluations"]
        assert reduced["force_constant_error"] < 1.e-9 and reduced["energy_error_mev"] < 1.e-4


def test_phonon_displacements_flag_missing_soft_modes_and_net_force():
    import numpy as np

    from bench.phonon_displacements import acoustic_error, heat_capacity, mode_errors

    # The small signed translation at the origin must not count as an instability.
    exact = np.array([[-.005, -.00001, .007, .05]])
    shifted = np.array([[.004, .00002, -.002, .05]])
    row = mode_errors(shifted, exact)
    assert row["unstable_modes"] == row["stabilized"] == row["destabilized"] == 1
    assert row["lost_instabilities"] == [[0, 0]] and row["gained_instabilities"] == [[0, 2]]
    assert row["lowest_mev"] == -2 and row["energy_error_mev"] == pytest.approx(9)
    assert mode_errors(shifted, -np.abs(exact))["heat_capacity_error"] is None
    with np.errstate(over="raise"):
        assert heat_capacity(np.array([100.]), temperature=30) == 0.
    blocks = np.zeros((2, 6, 6))
    blocks[0, 4, 0] = .125
    blocks[1, 4, 3] = -.125
    assert acoustic_error(blocks) == 0.
    blocks[1, 4, 3] += .01
    assert acoustic_error(blocks) == pytest.approx(.01)


def test_readout_stability_graph_test_has_hysteresis():
    """#803's dynamics check: a bond stretched to 1.4x the covalent sum (a hot vibration) still counts as intact,
    beyond 1.6x it is lost, and a new pair counts only below 1.0x."""
    from ase import Atoms
    from ase.data import covalent_radii

    from bench.readout_stability import _bonds, _graph_changes

    s = covalent_radii[8] + covalent_radii[1]
    start = Atoms("OHH", positions=[[0, 0, 0], [s, 0, 0], [-0.3, 0.9 * s, 0]])
    bonds = _bonds(start)
    assert bonds == {(0, 1), (0, 2)}
    hot = start.copy()
    hot.positions[1, 0] = 1.4 * s
    assert _graph_changes(hot, bonds) == (set(), set())
    broken = start.copy()
    broken.positions[1, 0] = 1.7 * s
    assert _graph_changes(broken, bonds) == ({(0, 1)}, set())
    hh = 2 * covalent_radii[1]
    for factor, formed in ((1.1, set()), (0.9, {(1, 2)})):
        close = start.copy()
        close.positions[2] = close.positions[1] + [0, factor * hh, 0]  # O-H(2) stays below 1.6x
        assert _graph_changes(close, bonds) == (set(), formed)


def test_metal_spline_fixtures_and_cases():
    from bench import metal_splines as metal

    identities = []
    for start, final in metal.GROWTH:
        at = metal._fixture(final)
        assert len(at) == 1536 and set(at.numbers) == set(metal.ELEMENTS[:final])
        assert set(metal._fixture(start).numbers) < set(at.numbers)
        assert at == metal._fixture(final)
        for initial in (0, start):
            cases = list(metal._cases(initial, final, 6, 30, 1000))
            assert len(cases) == (1 if initial else 2)
            identities.extend(map(suite.case_id, cases))
    assert len(set(identities)) == len(identities) == 9


def test_metal_transition_excludes_earlier_lifetime_peak(monkeypatch):
    from bench import metal_splines as metal

    current = [20]
    monkeypatch.setattr(suite, "_footprint_bytes", lambda *, peak=False: 100 if peak else current[0])
    _, sample = metal._measure(lambda: current.__setitem__(0, 30))
    assert sample["before_bytes"] == 20
    assert sample["sampled_peak_bytes"] == sample["after_bytes"] == 30
    assert sample["lifetime_peak_bytes"] == 100


def test_molecular_umbrella_overlap_and_effective_samples():
    """Five harmonic windows of 4000 samples. Slow amplitudes can hide behind fast bond oscillations."""
    import json

    import numpy as np

    from bench.umbrella_md import _sample_metrics

    rng = np.random.default_rng(962)
    centres = np.linspace(.94, 1.06, 5)
    k = np.full(5, 30.)
    # The sign decorrelates quickly, but each window keeps the amplitude for 20 frames.
    radii = np.repeat(np.abs(rng.normal(0., .029, (5, 200))), 20, axis=1)
    samples = centres[:, None] + radii * rng.choice([-1, 1], radii.shape)
    row, curve = _sample_metrics(samples, centres, k, seconds=4.)
    json.dumps(row, allow_nan=False)
    assert len(row["overlap"]) == 4 and min(row["overlap"]) == row["min_overlap"] > .05
    assert len(curve) == 40 and row["core_bins"] >= 20
    assert row["max_mbar_wham_mev"] < 5.
    assert row["distance_ess_per_s"] == pytest.approx(sum(row["distance_ess"]) / 4)
    assert row["variance_ess_per_s"] == pytest.approx(sum(row["variance_ess"]) / 4)
    assert 0 < row["variance_ess_per_s"] < row["distance_ess_per_s"] / 5
    assert all(0 < n <= samples.shape[1] for n in row["retained"])


def test_molecular_umbrella_checks_packed_prefix_and_common_grid(tmp_path, capsys):
    import json

    from bench.umbrella_md import main
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    model = tmp_path / "small.tmace"
    export_model(make_model(**VARIANTS["residual"])).save(str(model))
    capsys.readouterr()
    args = ["--model", str(model), "--molecule", "H2O", "--windows", "5", "--repeats", "2"]
    with pytest.raises(SystemExit):
        main([*args, "--steps", "23"])
    main([*args, "--steps", "80"])
    head, prefix, first, second, comparison = map(json.loads, capsys.readouterr().out.splitlines())
    assert head["molecule"] == "H2O" and prefix["prefix_steps"] == 80
    assert max(prefix["max_difference"].values()) < 1e-9
    assert first["seed"] != second["seed"] and first["grid"] == second["grid"]
    assert comparison["common_bins"] > 0 and comparison["rms_from_first_mev"][0] > 0


@pytest.mark.parametrize("count,exchange", [(1, 0), (3, 2)])
def test_pimd_timing_shares_one_ring_and_checks_every_repeat(monkeypatch, count, exchange):
    import torch
    from ase.build import molecule

    from bench import pimd_multi_gpu as bench
    from support.pimd_helpers import HarmonicTrap
    from turbomace.multi_gpu import MultiGPU

    models = [HarmonicTrap(.5), HarmonicTrap(.5)]
    devices = ["cuda:0", "cuda:1"]
    for device, model in zip(devices, models):
        model.device = device
    monkeypatch.setattr(bench, "_sync_all", lambda devices: None)
    monkeypatch.setattr(bench, "_engine_bytes", lambda model: 12)
    monkeypatch.setattr(bench, "usable_boxes", lambda *a: [molecule("H2O") for _ in range(count)])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 21)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    pool = MultiGPU(models)
    result = bench.run_case(HarmonicTrap(.5), pool, devices, 1, 5, count, 6, 2, 2, 1.,
                            split_beads=True, exchange_interval=exchange)
    assert result["split_beads"] and result["beads_per_device"] == [3, 2]
    assert result["exchange_counts_match"] and result["max_bead_error_angstrom"] < 1.e-12
    assert result["pool"]["peak_torch_bytes"] == {d: 21 for d in devices}
    assert result["kinetic_cv_max_rel_diff"] < 1.e-12 and result["speedup"] > 0
    assert all(m.batch_atoms for m in models)


def test_mode_products_check_both_directions_and_single_walkers(tmp_path):
    import json
    from bench.pimd import main

    path = tmp_path / "probe" / "products.json"
    main(["products", "--atoms", "3", "7", "--beads", "4", "--walkers", "5", "--repeat", "2",
          "--output", str(path)])
    data = json.loads(path.read_text())
    assert data["meta"]["device"] == "cpu"
    assert len(data["rows"]) == 4
    assert {r["direction"] for r in data["rows"]} == {"to_modes", "from_modes"}
    for row in data["rows"]:
        assert row["loop_us"] > 0 and row["bmm_us"] > 0 and row["max_abs"] < 1.e-12
        for field in ("loop_vs_alone", "bmm_vs_loop", "bmm_vs_alone"):
            assert 0 <= row[field] <= 3 * row["atoms"] * 4 * 5
    with pytest.raises(SystemExit):
        main(["products", "--atoms", "0"])


def test_pimd_uses_the_same_device_for_timing_and_memory(monkeypatch, tmp_path):
    import json

    import torch
    import turbomace
    from ase.build import molecule
    from bench import pimd
    from support.pimd_helpers import HarmonicTrap

    calls = []
    readings = iter([(900, 1000), (650, 1000)])

    def probe(key, value=None):
        def read(device):
            calls.append((key, device))
            return next(readings) if key == "mem_get_info" else value
        monkeypatch.setattr(torch.cuda, key, read)

    probe("mem_get_info")
    probe("synchronize")
    probe("reset_peak_memory_stats")
    probe("max_memory_allocated", 42)
    probe("get_device_name", "second GPU")
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: HarmonicTrap(.4))
    monkeypatch.setattr(pimd, "water_box", lambda n: molecule("H2O"))
    monkeypatch.setenv("TM_PIMD_CENTROID", "0")
    out = tmp_path / "pimd.json"
    pimd.main(["--device", "cuda:1", "--model", "test", "--steps", "4", "--warmup", "2", "--repeat", "1",
               "--molecules", "1", "--beads", "4", "--output", str(out)])
    result = json.loads(out.read_text())
    assert result["meta"]["gpu"] == "second GPU"
    row, = result["rows"]
    assert (row["device_used_since_start_bytes"], row["peak_torch_bytes"]) == (250, 42)
    assert [key for key, _ in calls].count("synchronize") == 4  # both sides of PIMD and classical MD
    assert ("reset_peak_memory_stats", "cuda:1") in calls
    assert {device for _, device in calls} == {"cuda:1"}


def test_polar_synchronizes_only_the_gpu_under_test(monkeypatch):
    import torch
    from ase.build import molecule
    from ase.calculators.emt import EMT
    from bench.polar import time_calc

    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)
    time_calc(EMT(), molecule("H2"), 1)
    assert not calls
    time_calc(EMT(), molecule("H2"), 2, sync_device="cuda:1")
    assert calls == ["cuda:1"] * 6


def test_pimd_timing_includes_all_walkers_and_equal_classical_work(monkeypatch):
    from ase.build import molecule

    from bench import pimd as bench
    from support.pimd_helpers import HarmonicTrap

    monkeypatch.setattr(bench, "water_box", lambda n: molecule("H2O"))
    model = HarmonicTrap(.4)
    result = bench.run_case(model, 1, 4, 4, "cpu", False, 2, walkers=3, repeat=2,
                            mode_state=True, combine_thermostat=True)
    assert result["bead_atoms"] == 36 and result["walkers"] == 3
    assert result["mode_state"] and result["combine_thermostat"]
    assert len(result["wall_s"]) == len(result["classical_wall_s"]) == 2
    assert result["bead_atom_steps_per_s"] == pytest.approx(36 * 4 / min(result["wall_s"]))
    assert result["stage_ms_per_step"]["propagation"] > 0
    assert all(b == 36 for b in model.batch_atoms)
    with pytest.raises(ValueError, match="combine_thermostat"):
        bench.run_case(model, 1, 2, 4, "cpu", False, 1, combine_thermostat=True)
    with pytest.raises(ValueError, match="PLUMED"):
        bench.run_case(model, 1, 2, 4, "cpu", True, 1, walkers=3)


def test_training_shape_plan_only_needs_the_host_training_split(tmp_path, monkeypatch):
    import json
    import numpy as np
    import torch
    from bench import training_graph_buckets as bench
    from support.model_cases import variant_export
    from turbomace.program import Program

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda path: program)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda *_: pytest.fail("a CPU plan pinned device inputs"))
    xyz = np.array([[[0., 0., 0.], [.74, 0., 0.]]]).repeat(1000, axis=0)
    np.savez(tmp_path / "rmd17_h2_train_01.npz", nuclear_charges=[1, 1], coords=xyz,
             forces=np.zeros_like(xyz), energies=np.zeros(1000))
    path = tmp_path / "plan.json"
    bench.main(["test", str(tmp_path), "--molecules", "h2", "--plan-only", "--size", "2", "--buckets", "8",
                "--max-graphs", "1", "--epochs", "2", "--batches", "3", "--json", str(path)])
    result = json.loads(path.read_text())
    assert result["plan_only"] and result["device"] == "cpu"
    row, = result["rows"]
    assert row["hits"] == 5 and row["recordings"] == row["unique_shapes"] == 1
    assert row["padded_edges"] == row["edges"] == 24 and not row["evictions"]


def test_mixed_readout_sweeps_and_selection_report(tmp_path, monkeypatch):
    import json
    import numpy as np
    from bench import readout_sweeps as bench
    from turbomace import readout_fit
    from turbomace.program import Program

    for name, n in zip(("ethanol", "malonaldehyde", "uracil"), (9, 9, 12)):
        np.savez(tmp_path / f"rmd17_{name}_train_01.npz", nuclear_charges=np.ones(n, dtype=int),
                 coords=np.zeros((192, n, 3)))
    calls = []

    def features(program, structures, *, orientation="auto", **kw):
        assert kw["batch_size"] == 3 and kw["seed_block"] == 4 and not kw["capture"]
        assert [len(s) for s in structures] == [9, 9, 12]
        calls.append(orientation)
        return types.SimpleNamespace(phi=np.ones((3, 7)), jac=np.ones((90, 7)), sjac=None, record_seconds=0.,
                                     orientation={"weights": 1, "coordinates": 0},
                                     sweep_timings=[{"direction": "weights"}])

    monkeypatch.setattr(readout_fit, "readout_features", features)
    monkeypatch.setattr(Program, "load", lambda path: object())
    path = tmp_path / "rows.json"
    bench.main(["test", str(tmp_path), "--mixed", "--cases", "mixed", "--timed", "--frames", "3",
                "--batch-sizes", "3", "--repeats", "1", "--seed-block", "4", "--json", str(path)])
    row, = json.loads(path.read_text())["rows"]
    assert row["sweeps_coordinates"] == 36 and row["sweeps_weights"] == 7
    assert row["timed_pilots"] == [{"direction": "weights"}] and row["timed_jac_max_abs_diff"] == 0.
    assert calls.count("timed") == 2 and calls.count("weights") == calls.count("coordinates") == 2
    with pytest.raises(SystemExit):
        bench.main(["test", str(tmp_path), "--capture"])


def test_materials_transfer_uses_only_training_offsets_and_validation_scores(tmp_path, monkeypatch):
    import json

    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    from bench import materials_transfer as bench
    from support.model_cases import variant_export
    from turbomace.program import Program

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda path: program)

    def sample(d, energy):
        a = Atoms("H2", [[0., 0., 0.], [d, 0., 0.]], cell=[8.] * 3, pbc=True)
        a.info["sample_id"] = f"d{d}"
        a.calc = SinglePointCalculator(a, energy=energy, forces=np.zeros((2, 3)), stress=np.zeros(6))
        return a

    def save(part, *frames):
        write(tmp_path / f"{part}.xyz", frames, format="extxyz")

    save("train", sample(.7, 2.), sample(.9, 2.1))
    save("validation", sample(.8, 2.2))
    save("test", sample(.85, 2.3))
    save("retention", sample(1.05, 0.))
    path = tmp_path / "report.json"
    args = ["model", str(tmp_path), "--json", str(path), "--loo", "--nve-steps", "2",
            "--checkpoints", "1", "--rates", "1.e-5", "--soap-rates", "1.e-5"]
    bench.main(args)
    data, = json.loads(path.read_text())["results"]
    assert data["rank"] == 1 and data["ridge"]["folds"] == 2
    assert data["ridge"]["feature_bytes"] > 0 and len(data["ridge"]["loo_force_mev_a"]) == 2
    assert set(data["arms"]) == set(bench.ARMS)
    for name, row in data["arms"].items():
        assert row["selected"] == np.argmin([r["score"] for r in row["curve"]])
        assert row["first_hit_s"] == next((r["elapsed_s"] for r in row["curve"] if r["hit"]), None)
        assert row["nve"]["completed"] == 1 and len(row["nve"]["range_mev_atom"]) == 1
        assert row["total_s"] >= row["curve"][-1]["elapsed_s"] > 0
        if name not in ("offset", "ridge"):
            assert row["curve"][0]["state_bytes"] > 0
    assert data["arms"]["offset"]["retention"]["force_delta_mev_a"] == 0.
    save("test", sample(.85, 102.3))
    bench.main(args + ["--arms", "offset", "ridge", "warm"])
    other = json.loads(path.read_text())["results"][0]["arms"]
    for name, new in other.items():
        old = data["arms"][name]
        assert new["selected"] == old["selected"]
        assert new["calibration_ev"] == pytest.approx(old["calibration_ev"])
        assert new["test"]["energy_mev_atom"] > old["test"]["energy_mev_atom"] + 4.e4
        assert new["test"]["force_mev_a"] == pytest.approx(old["test"]["force_mev_a"])
    save("train", sample(.7, 1.))
    with pytest.raises(ValueError, match="determined by the offset"):
        bench.main(args)
    with pytest.raises(SystemExit):
        bench.main(args + ["--targets", "15", "80", "nan"])


def test_materials_transfer_rejects_repeated_frames(tmp_path):
    from ase import Atoms
    from ase.io import write
    from bench.materials_transfer import _read

    a = Atoms("HO", [[1., 2., 3.], [2., 2., 3.]], cell=[6.] * 3, pbc=True, info={"sample_id": "one"})
    write(tmp_path / "train.xyz", a)
    b = a[::-1]
    b.translate([3., .22, 6.])
    b.wrap()
    write(tmp_path / "validation.xyz", b)
    with pytest.raises(ValueError, match="sample_id"):
        _read(tmp_path)
    b.info["sample_id"] = "copy"
    write(tmp_path / "validation.xyz", b)
    with pytest.raises(ValueError, match="repeated geometry"):
        _read(tmp_path)


def test_materials_transfer_removes_only_composition_directions():
    import numpy as np
    from bench.materials_transfer import _projector, _score

    counts = np.array([[2., 0., 0.], [0., 3., 3.], [1., 1., 1.], [4., 0., 0.]])
    p = _projector(counts)
    assert np.trace(p) == pytest.approx(2.)
    np.testing.assert_allclose(p @ p, p, atol=1.e-14)
    np.testing.assert_allclose(p @ counts, 0., atol=1.e-14)
    score, hit = _score(dict(energy_mev_atom=5., force_mev_a=20., stress_gpa=.5), [5., 40., 1.])
    assert hit and score == pytest.approx(1.5)


@pytest.mark.parametrize("method", ["adam", "muon", "soap"])
def test_channel_scaling_matches_explicit_optimizer_coordinates(method):
    import torch
    from bench.materials_transfer import _step
    from turbomace.optim import ChannelMuon, ChannelSOAP

    def make(p):
        return {"adam": torch.optim.Adam, "muon": ChannelMuon, "soap": ChannelSOAP}[method]([p], lr=.01)

    generator = torch.Generator().manual_seed(714)
    w = torch.nn.Parameter(torch.randn(3, 5, dtype=torch.float64, generator=generator))
    scale = 3. ** .5
    u = torch.nn.Parameter(w.detach() * scale)
    subject, reference = make(w), make(u)
    for _ in range(3):
        gradient = torch.randn(w.shape, dtype=w.dtype, generator=generator)
        w.grad = gradient.clone()
        ((u / scale) * gradient).sum().backward()
        reference.step()
        reference.zero_grad()
        _step(subject, [(w, scale)])
        torch.testing.assert_close(w.grad, gradient)
        torch.testing.assert_close(w, u / scale)


def test_rmd17_matrix_optimizer_search_and_held_out_evaluation(tmp_path, monkeypatch):
    import json
    import numpy as np
    from bench import hybrid_muon as bench
    from support.model_cases import variant_export
    from turbomace.program import Program

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda path: program)
    monkeypatch.setattr(bench, "SEEDS", [17])
    monkeypatch.setattr(bench, "CHECKPOINTS", [1, 2])
    for k, split in enumerate(["train", "test"]):
        xyz = np.zeros((620, 2, 3))
        xyz[:, 1, 0] = np.linspace(.7, .8, len(xyz))
        np.savez(tmp_path / f"rmd17_h2_{split}_01.npz", nuclear_charges=[1, 1], coords=xyz,
                 forces=np.zeros_like(xyz), energies=np.zeros(len(xyz)), old_indices=np.arange(len(xyz)) + k * 1000)
    output = tmp_path / "report.json"
    args = ["case", str(tmp_path), "--device", "cpu", "--molecules", "h2", "--dtype", "float64",
            "--arms", "adam", "hybrid", "soap", "--warmup", "1", "--rates", "3e-5", "--soap-rates", "2e-5",
            "--channel-fan-in", "--json", str(output)]
    bench.main(args)
    row, = json.loads(output.read_text())["rows"]
    for name in ("adam", "hybrid", "soap"):
        case, = row[name]
        assert case["rate"] == (2.e-5 if name == "soap" else 3.e-5)
        assert case["steps"] == min(case["curve"], key=lambda r: r["score"])["step"]
        assert case["updates"] == 2 and case["seconds"] > 0
        assert "seconds_160" not in case
        first, last = case["curve"]
        assert first["state_bytes"] > 0 and last["search_s"] > first["search_s"] > 0
    assert bench._lr_factor(1, 160, None) == 1.
    assert bench._lr_factor(2, 160, 8) == .25
    assert bench._lr_factor(8, 160, 8) == 1.
    assert 0. < bench._lr_factor(160, 160, 8) < .001
    with pytest.raises(SystemExit):
        bench.main(args + ["--warmup", "2"])
    bench.main(args + ["--arms", "adam", "--checkpoints", "2", "3", "--seeds", "19", "21"])
    cases = json.loads(output.read_text())["rows"][0]["adam"]
    assert [r["seed"] for r in cases] == [19, 21]
    assert all([q["step"] for q in r["curve"]] == [2, 3] and r["updates"] == 3 for r in cases)


@pytest.mark.parametrize("flag", ["--seeds -1", "--seeds 1 1", "--seeds 18446744073709551616",
                                  "--checkpoints 0", "--checkpoints 2 1", "--checkpoints 1 1"])
def test_rmd17_refuses_bad_budgets(flag):
    from bench import hybrid_muon

    with pytest.raises(SystemExit):
        hybrid_muon.main(["model", "data", *flag.split()])


def test_swap_batch_statistics_and_setup_cost(capsys):
    import numpy as np

    from bench import surrogate_swap as bench
    from md.test_md_surrogate_swap import Toy
    from turbomace.md import SurrogateSwapMonteCarlo

    mc = SurrogateSwapMonteCarlo(Toy())
    at = bench.structure(1)
    kw = dict(temperature=2000., blocks=128, chains=3, counter=bench.observer(at))
    for k, h in [(1, bench.Zero()), (4, mc.fit(at, samples=10))]:
        a = bench.chains_of(mc, at, k, h, **kw)
        b = bench.chains_of(mc, at, k, h, batched=True, **kw)
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        assert bench.seconds_per_block(mc, at, k, h, 600, 3, walkers=2) > 0
    assert bench.seconds_per_attempt(mc.model, at, 600, 4, walkers=2) > 0
    separated = np.random.default_rng(10).normal(size=(3, 400))
    assert bench.split_rhat(separated) == pytest.approx(1., abs=.01)
    separated[2] += 5.
    assert bench.split_rhat(separated) > 2.
    assert np.isnan(bench.split_rhat(np.ones((2, 40))))
    assert np.isnan(bench.split_rhat(np.ones((2, 2))))
    a.update(tau_energy=2., tau_energy_error=.5, tau_unlike=3., tau_wave=2.)
    base = dict(a, method="serial", k=1, seconds_per_block=1., fit_seconds=0.)
    faster = dict(base, method="surrogate", k=4, seconds_per_block=.5, fit_seconds=4., tau_unlike=8.)
    group = bench._finish([base, faster], len(at))
    assert group[1]["gain_energy"] == 2.
    assert group[1]["ess_per_second_error_energy"] == .25
    assert group[1]["break_even_s_energy"] == 8.
    assert group[1]["break_even_s_unlike"] is None
    assert "surrogate" in capsys.readouterr().out


def test_swap_energy_cache_handles_same_batch_duplicates_and_eviction():
    import numpy as np
    from bench import surrogate_swap as bench
    from md.test_md_surrogate_swap import Toy

    a = bench.structure(1)
    b = a.copy()
    b.numbers = np.roll(b.numbers, 1)
    assert not np.array_equal(b.numbers, a.numbers)
    cache = bench._FixedEnergyCache(Toy(), a, 1)
    for structures in ([a, a, b, a], [b, a, b], [b]):
        got = cache.compute(structures, forces=False, stress=False)
        np.testing.assert_array_equal(got["energy"], Toy().compute(structures)["energy"])
        assert len(cache.entries) == 1
    assert (cache.requested, cache.evaluated) == (8, 3)
    changed = a.copy()
    changed.positions[0, 0] += .01
    with pytest.raises(ValueError, match="fixed sites"):
        cache.compute([changed], forces=False, stress=False)
    report = bench.time_cache(Toy(), a, 300, 16, 3, 6)
    assert report["cache_requests"] == 3 * 17 and report["cache_evaluations"] <= 6
    assert report["cache_capacity"] == 6 and report["seconds_per_block"] > 0


@pytest.mark.parametrize("equilibrate", [[], ["--equilibrate", "1"], ["--equilibrate", "4", "--independent"]])
def test_swap_retiming_preserves_starts_fit_and_undefined_statistics(tmp_path, monkeypatch, equilibrate):
    import json

    import numpy as np
    import turbomace
    from bench import surrogate_swap as bench
    from md.test_md_surrogate_swap import Toy

    monkeypatch.setattr(turbomace, "load", lambda *a, **kw: Toy())
    # The first shell of the four-atom cell connects all pairs. At fixed composition the count has no variance.
    path = tmp_path / "one.json"
    args = ["toy", "--device", "cpu", "--timing", "2", "--output", str(path)]
    with pytest.warns(RuntimeWarning, match="local=True"):
        bench.main(args + ["--repeats", "1", "--k", "1", "--chains", "2", "--batch-chains", "--attempts", "16",
                           "--blocks", "16", "--samples", "4", *equilibrate])
    old = json.loads(path.read_text(), parse_constant=pytest.fail)
    z = old["meta"]["timing_starts"]["4"]
    at = bench.structure(1)
    if not equilibrate:
        assert z == [np.random.default_rng([i, 99]).permutation(at.numbers).tolist() for i in range(2)]
    elif "--independent" not in equilibrate:
        assert z[0] == z[1]
    assert old["rows"][0]["tau_unlike"] is None
    assert old["rows"][0]["ess_per_second_unlike"] is None
    with pytest.warns(RuntimeWarning, match="local=True"):
        bench.main(args + ["--retime", str(path), "--cache", "6"])
    new = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert new["meta"]["timing_starts"] == old["meta"]["timing_starts"]
    assert [r["fit_samples"] for r in new["rows"] if r["method"] == "surrogate"] == [4, 4]
    assert {r["walkers"] for r in new["rows"] if r["method"] == "cached"} == {1, 2}
    for prev, row in zip(old["rows"], new["rows"]):
        for key in ("method", "walkers", "k", "acceptance", "mean_energy", "tau_wave", "rhat_wave", "tau_unlike"):
            assert row[key] == prev[key]
    with pytest.raises(ValueError, match="starts"):
        bench._restore_starts(at, [[29, 29, 29, 29]])
    with pytest.raises(ValueError, match="starts"):
        bench._timing_atoms([at], 2)

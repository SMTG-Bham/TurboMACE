"""Prepared periodic water and recovery of the Eco/PIGLET/Suzuki-Chin sweep."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import find_mic
from ase.io import write

from support.pimd_helpers import HarmonicTrap


def water():
    cell = [[7, 0, 0], [2.5, 6, 0], [0.3, 0.1, 7.0]]
    return Atoms("O2H4", positions=[[.3, 1.0, 1], [2.7, 1.2, 1], [6.45, 1.0, 1], [.4, 1.9, 1],
                                    [3.65, 1.2, 1], [2.65, .25, 1]], cell=cell, pbc=True)


def test_prepared_water_triclinic_rdf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    from _common import prepared_water, water_rdf, water_rdf_radius

    box = prepared_water(water())
    assert list(box.numbers) == [8, 1, 1, 8, 1, 1]
    positions = box.positions + np.arange(6)[:, None] * np.asarray(box.cell)[1]
    edges = np.linspace(0, water_rdf_radius(box.cell), 21)
    o, h = np.where(box.numbers == 8)[0], np.where(box.numbers == 1)[0]
    displacements = [positions[i] - positions[j] for i in o for j in h if i // 3 != j // 3]
    _, distances = find_mic(displacements, box.cell)
    shells = 4 * np.pi * np.diff(edges ** 3) / 3
    expected = np.histogram(distances, edges)[0] * box.get_volume() / (len(distances) * shells)
    np.testing.assert_allclose(water_rdf(positions[None], o, h, box.cell.array, edges), expected)
    with pytest.raises(ValueError, match="radius"):
        water_rdf(positions[None], o, h, box.cell.array, 2 * edges)


def test_resume_sweep_after_partial_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water

    path = tmp_path / "water.traj"
    write(path, water())
    common = ["eco_water", "--synthetic", "--structure", str(path), "--walkers", "1", "--steps", "8",
              "--beads", "4", "--reference", "4", "8", "--suzuki-chin", "--checkpoint-interval", "2"]
    report = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(report)])
    monkeypatch.setattr(eco_water, "load_model", lambda args: HarmonicTrap(0.2))
    original = eco_water.pimd

    def interrupt(*args, **kwargs):
        if kwargs["path_integral"] == "suzuki-chin":
            original(*args, **dict(kwargs, steps=4))
            raise RuntimeError("interrupted case")
        return original(*args, **kwargs)

    monkeypatch.setattr(eco_water, "pimd", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        eco_water.main()
    partial = json.loads(report.read_text())
    assert [r["scheme"] for r in partial["runs"]] == ["trotter", "eco"]
    assert partial["reference"]["beads"] == 8 and partial["reference_check"]["beads"] == 4
    monkeypatch.setattr(eco_water, "pimd", original)
    eco_water.main()
    resumed = json.loads(report.read_text())
    assert resumed["runs"][:2] == partial["runs"]
    sc = resumed["runs"][2]
    assert sc["resumed_trajectory"] and sc["wall_s"] is None

    full = tmp_path / "full.json"
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(full)])
    eco_water.main()
    direct = json.loads(full.read_text())["runs"][2]
    for field in ("seed", "potential", "kinetic_cv", "rgyr_H", "rgyr_O", "rdf"):
        assert sc[field] == direct[field]

    monkeypatch.setattr(sys, "argv", [*common, "--out", str(report), "--temperature", "280"])
    with pytest.raises(SystemExit):
        eco_water.main()
    assert json.loads(report.read_text()) == resumed


def test_assess_cost_at_matched_energy_tolerance(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water

    def case(scheme, beads, wall, potential, kinetic):
        return dict(scheme=scheme, beads=beads, wall_s=wall, potential=[potential, 0.1], kinetic_cv=[kinetic, 0.1])

    reference = case("trotter", 64, 10., -100., 25.)
    trotter = case("trotter", 8, 3., -96., 26.)
    trotter.update(potential_ti=[-100.3, .12], kinetic_cv_ti=[25.1, .09])
    report = dict(reference=reference, reference_check=case("trotter", 32, 8., -99.5, 24.8),
                  runs=[trotter, case("eco", 8, None, -100.1, 25.1),
                        case("piglet", 6, 1., -99.1, 25.7), case("suzuki-chin", 8, 4., -100.2, 24.7)])
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["eco_water", "--assess", str(path), "--energy-tolerance", "1"])
    monkeypatch.setattr(eco_water, "load_model", lambda *_: pytest.fail("assessment ran a simulation"))
    eco_water.main()
    result = json.loads(capsys.readouterr().out)
    assert result["fastest_measured"] == dict(scheme="trotter-ti", beads=8, wall_s=3.)
    assert [row["within_tolerance"] for row in result["candidates"]] == [False, True, True, False, True]
    report["reference_check"]["potential"][1] = np.nan
    assert eco_water.assess_energies(report, 1.)["fastest_measured"] is None
    del report["reference_check"]
    assert eco_water.assess_energies(report, 1.)["fastest_measured"] is None


def test_water_fractionation_resumes_after_gas_analysis(tmp_path, monkeypatch):
    from ase.build import molecule

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import water_fractionation as example

    args = ["water_fractionation", "--run-dir", str(tmp_path), "--checkpoint-interval", "2", "--steps", "4",
            "--interval", "1", "--beads", "2", "--replicas", "1", "--gas-replicas", "1", "--mass-ti-points", "1",
            "--method", "both"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(example, "load_model", lambda _: HarmonicTrap(0.1))
    monkeypatch.setattr(example, "water_box", lambda *a, **kw: molecule("H2O"))
    original = example.isotope_fep
    calls = []

    def interrupt(*args, **kw):
        calls.append(kw["run_dir"].parent.name)
        if calls == ["gas", "liquid"]:
            original(*args, **kw)  # a native liquid sampling checkpoint exists, but no completed FEP archive
            raise RuntimeError("interrupted liquid")
        return original(*args, **kw)

    monkeypatch.setattr(example, "isotope_fep", interrupt)
    with pytest.raises(RuntimeError, match="interrupted liquid"):
        example.main()
    gas = (tmp_path / "gas-fep.npz").read_bytes()
    monkeypatch.setattr(example, "water_box", lambda *a, **kw: pytest.fail("repeated water preparation"))
    monkeypatch.setattr(sys, "argv", [*args, "--checkpoint-interval", "3"])
    example.main()
    assert calls == ["gas", "liquid", "liquid"]
    assert (tmp_path / "gas-fep.npz").read_bytes() == gas
    for phase in ("gas", "liquid"):
        with np.load(tmp_path / f"{phase}-fep.npz") as stats:
            assert 0 < stats["td_kish"] <= stats["td_frames"]
            assert stats["sc_single_H"].shape == stats["paired"].shape == (2,)
        for calculation in ("mass-ti", "fep"):
            assert (tmp_path / phase / calculation / "sampling" / "latest").is_file()
    monkeypatch.setattr(sys, "argv", [*args, "--seed", "3"])
    with pytest.raises(ValueError, match="other settings"):
        example.main()


def test_sweep_walker_scatter_seed_base_and_independent_boxes(tmp_path, monkeypatch):
    """Per-walker means and their scatter, --seed-base, --discard-ps and --independent-boxes; the defaults
    keep the archived seeds and settings."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water
    from _common import prepared_water

    from turbomace.pimd.noise import stage_seed

    path = tmp_path / "water.traj"
    write(path, water())
    monkeypatch.setattr(eco_water, "load_model", lambda args: HarmonicTrap(0.2))
    run = ["eco_water", "--synthetic", "--walkers", "2", "--steps", "8", "--beads", "4", "--reference", "8"]

    def sweep(*extra):
        out = tmp_path / f"sweep{len(list(tmp_path.glob('sweep*.json')))}.json"
        monkeypatch.setattr(sys, "argv", [*run, *extra, "--out", str(out)])
        eco_water.main()
        return json.loads(out.read_text())

    default = sweep("--structure", str(path))
    assert not {"seed_base", "independent_boxes", "discard_fs"} & set(default["settings"])
    assert default["reference"]["seed"] == stage_seed(11, 8 * 8)
    for name in ("potential", "kinetic_cv"):
        means = default["reference"][name + "_walker_means"]
        assert len(means) == 2 and np.isclose(np.mean(means), default["reference"][name][0])
        assert np.isclose(default["reference"][name + "_walker_sem"], np.std(means, ddof=1) / np.sqrt(2))
        row = default["runs"][0]
        assert np.isclose(row[name + "_minus_reference_walker"][1],
                          np.hypot(row[name + "_walker_sem"], default["reference"][name + "_walker_sem"]))
    assessed = eco_water.assess_energies(default, 5.0, walker_sem=True)
    assert assessed["sem"] == "walker scatter"
    first = assessed["candidates"][0]["difference_meV_per_molecule"]["potential"]["sem"]
    assert np.isclose(first, default["runs"][0]["potential_minus_reference_walker"][1])

    other = sweep("--structure", str(path), "--seed-base", "12", "--discard-ps", "0.0005")
    assert other["settings"]["seed_base"] == 12 and other["settings"]["discard_fs"] == 0.5
    assert other["reference"]["seed"] == stage_seed(12, 8 * 8)

    seeds = []

    def box(model, n, temperature, seed=0, equilibration=4000):
        seeds.append(seed)
        atoms = prepared_water(water())
        atoms.positions += 0.01 * (seed % 100)
        return atoms

    monkeypatch.setattr(eco_water, "water_box", box)
    independent = sweep("--independent-boxes")
    assert seeds == [1100, 1101] and independent["settings"]["independent_boxes"] is True
    first, second = (np.array(b["positions"]) for b in independent["generated_boxes"])
    assert not np.allclose(first, second)
    monkeypatch.setattr(sys, "argv", [*run, "--independent-boxes", "--structure", str(path)])
    with pytest.raises(SystemExit):
        eco_water.main()


def _piglet_xml(path, P, temperature, scale=1.0):
    A = np.tile([[0.04, 0.1], [-0.1, 0.2]], (P, 1, 1)) * scale
    C = np.tile([[1, 0.07], [0.07, 1.2]], (P, 1, 1)) * temperature * P

    def text(array):
        return "[" + ", ".join(f"{x:.17g}" for x in array.ravel()) + "]"

    path.write_text(f"<thermostat mode='nm_gle'><A shape='({P},2,2)' units='inversefemtosecond'>{text(A)}</A>"
                    f"<C shape='({P},2,2)' units='kelvin'>{text(C)}</C></thermostat>")
    return path


def test_sweep_runs_several_piglet_fits_against_one_reference(tmp_path, monkeypatch):
    """Several --piglet-xml fits share the reference and the Trotter/Eco runs; each run records its fit, fits
    at one bead count share the seed, and a sweep saved with one fit (settings ``piglet_sha256``) resumes with more."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water

    path = tmp_path / "water.traj"
    write(path, water())
    first, second = _piglet_xml(tmp_path / "a.xml", 4, 300.), _piglet_xml(tmp_path / "b.xml", 4, 300., scale=2.)
    calls = []
    original = eco_water.pimd

    def counted(*args, **kwargs):
        calls.append((kwargs["beads"], type(kwargs["thermostat"]).__name__))
        return original(*args, **kwargs)

    monkeypatch.setattr(eco_water, "pimd", counted)
    monkeypatch.setattr(eco_water, "load_model", lambda args: HarmonicTrap(0.2))
    run = ["eco_water", "--synthetic", "--structure", str(path), "--walkers", "1", "--steps", "8", "--beads", "4",
           "--reference", "8", "--checkpoint-interval", "4"]
    single = tmp_path / "single.json"
    monkeypatch.setattr(sys, "argv", [*run, "--piglet-xml", str(first), "--out", str(single)])
    eco_water.main()
    saved = json.loads(single.read_text())
    assert [r["scheme"] for r in saved["runs"]] == ["trotter", "eco", "piglet"]
    assert "piglet_sha256" not in saved["settings"]
    # A sweep written before several fits were allowed stored the one fit in its settings.
    saved["settings"]["piglet_sha256"] = saved["runs"][2]["fit"]["sha256"]
    single.write_text(json.dumps(saved))
    calls.clear()
    monkeypatch.setattr(sys, "argv", [*run, "--piglet-xml", str(first), str(second), "--out", str(single)])
    eco_water.main()
    assert calls == [(4, "PIGLET")]  # only the new fit ran
    both = json.loads(single.read_text())
    assert both["runs"][:3] == saved["runs"]
    a, b = both["runs"][2:]
    assert (Path(a["fit"]["source"]).name, Path(b["fit"]["source"]).name) == ("a.xml", "b.xml")
    assert a["seed"] == b["seed"] and a["kinetic_cv"] != b["kinetic_cv"]
    checkpoints = sorted(p.name for p in (tmp_path / "single.json.checkpoints").iterdir())
    assert checkpoints == sorted(["reference-8", "trotter-4", "eco-4", f"piglet-4-{a['fit']['sha256'][:12]}",
                                  f"piglet-4-{b['fit']['sha256'][:12]}"])

    fresh = tmp_path / "fresh.json"
    monkeypatch.setattr(sys, "argv", [*run, "--piglet-xml", str(second), str(first), str(second), "--out", str(fresh)])
    eco_water.main()
    direct = json.loads(fresh.read_text())["runs"]
    assert [Path(r["fit"]["source"]).name for r in direct[2:]] == ["b.xml", "a.xml"]  # duplicates run once
    for field in ("seed", "potential", "kinetic_cv", "rdf"):
        assert direct[2][field] == b[field] and direct[3][field] == a[field]
    rows = eco_water.assess_energies(both, 1e6)["candidates"]
    assert [row.get("fit") for row in rows] == [None, None, "a.xml", "b.xml"]
    eighth = _piglet_xml(tmp_path / "c.xml", 8, 300.)
    monkeypatch.setattr(sys, "argv", [*run, "--piglet-xml", str(first), str(eighth), "--out", str(fresh)])
    with pytest.raises(SystemExit):
        eco_water.main()


def test_sampling_motion_uses_physical_masses_and_periodic_images():
    from bench.pimd_water import molecular_motion
    from examples.pimd._common import prepared_water

    box = prepared_water(water())
    before = box.positions
    after = before.copy()
    after[:, 0] += .1
    after[1::3, 0] += .2
    # Reimaging individual atoms must not move the molecular centre.
    after += np.arange(6)[:, None] * np.asarray(box.cell)[1]
    m = box.get_masses()
    assert molecular_motion([before, after], box) == pytest.approx(.1 + .2 * m[1] / m[:3].sum())


def test_water_report_survives_interrupted_publication(tmp_path, monkeypatch):
    from examples.pimd._common import prepared_water, restore_generated_water, save_water_report, water_box_record

    path = tmp_path / "trial" / "water.json"
    record = water_box_record(prepared_water(water()))
    save_water_report(path, record)

    def interrupt(candidate, target):
        assert json.loads(candidate.read_text()) == {"next": True}
        assert target == path
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        save_water_report(path, {"next": True})
    assert list(path.parent.iterdir()) == [path]
    assert json.loads(path.read_text()) == record
    with pytest.raises(ValueError, match="molecule count"):
        restore_generated_water(record, 3)
    with pytest.raises(ValueError, match="invalid saved"):
        restore_generated_water(dict(record, masses_u=[0.] * 6), 2)


def test_water_timesteps_match_observation_times_and_resume_cases(tmp_path, monkeypatch):
    from bench import pimd as cli, pimd_water as sweep
    from examples.pimd._common import prepared_water

    path = tmp_path / "sweep.json"
    args = ["water", "--synthetic", "--walkers", "2", "--walker-batch", "1", "--beads", "2",
            "--duration-fs", "12", "--discard-fs", "6", "--sample-fs", "6", "--motion-steps", "2",
            "--molecules", "2", "--output", str(path)]
    monkeypatch.setattr(sweep, "load_model", lambda args: HarmonicTrap(0.1))
    monkeypatch.setattr(sweep, "water_box", lambda *args, **kwargs: prepared_water(water()))
    original = sweep.run_case

    def interrupt(*a):
        if a[-1][0] == "bcocb-0.5":
            raise RuntimeError("interrupted trajectory")
        return original(*a)

    monkeypatch.setattr(sweep, "run_case", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        cli.main(args)
    partial = json.loads(path.read_text())
    saved = partial["groups"]["pile"]["runs"]
    assert list(saved) == ["obabo-0.25", "bcocb-0.25"]
    monkeypatch.setattr(sweep, "run_case", original)
    monkeypatch.setattr(sweep, "water_box", lambda *a, **kw: pytest.fail("repeated preparation"))
    report = cli.main(args)
    assert report == json.loads(path.read_text())
    group = report["groups"]["pile"]
    assert report["settings"]["first_sample_fs"] == 6 and report["settings"]["box_seed"] == 11
    assert group["reference"] == "obabo-0.25"
    assert len(group["runs"]) == 6 and len(group["case_minus_reference"]) == 5
    for key, run in group["runs"].items():
        if key in saved:
            assert run == saved[key]
        assert run["timestep_fs"] * run["steps"] == 12
        assert run["wall_s"] > 0 and run["bead_atom_steps_per_s"] > 0
        assert [s["walker"] for s in run["samples"]] == [0, 1]
        for sample in run["samples"]:
            assert sample["frames"] == 2 and sample[sweep.MOTION] > 0
            assert all(len(sample["rdf"][pair]) == 50 for pair in ("OO", "OH", "HH"))
    heavy = group["runs"]["bcocb-H4-2"]
    ratio = np.asarray(heavy["sampling_masses"]) / report["box"]["masses_u"]
    np.testing.assert_equal(ratio, [1, 4, 4, 1, 4, 4])
    assert heavy["free_ring"] == "cayley"
    diff = group["case_minus_reference"]["bcocb-H4-2"]
    assert diff["speedup"] == pytest.approx(saved["obabo-0.25"]["wall_s"] / heavy["wall_s"])
    assert diff[sweep.MOTION]["sem"] >= 0
    with pytest.raises(SystemExit):
        cli.main([*args, "--seed", "17"])
    assert report == json.loads(path.read_text())


def _water_fit(path, beads=2):
    drift, cov = " ".join(["0.12"] * beads), " ".join([str(300*beads)] * beads)
    path.write_text(f'<thermostat mode="nm_gle"><A shape="({beads},1,1)" units="inversefemtosecond">{drift}</A>'
                    f'<C shape="({beads},1,1)" units="kelvin">{cov}</C></thermostat>')


@pytest.mark.parametrize("piglet", [False, True])
def test_water_resume_keeps_prepared_constraints_and_inputs(tmp_path, monkeypatch, piglet):
    from ase.constraints import FixAtoms
    from bench import pimd_water as sweep

    start = tmp_path / "water.traj"
    box = water()
    if not piglet:  # PIGLET requires unconstrained atoms.
        box.set_constraint(FixAtoms(indices=[1]))
    box.info["external_field"] = [0., 0., .015]
    box.set_tags([1, 2, 3, 4, 5, 6])
    box.set_momenta(np.ones((len(box), 3)))
    write(start, box)
    args = ["--synthetic", "--device", "cpu", "--walkers", "2", "--structure", str(start),
            "--duration-fs", "12", "--discard-fs", "0", "--sample-fs", "6", "--motion-steps", "2"]
    if piglet:
        fit = tmp_path / "fit.xml"
        _water_fit(fit)
        args.extend(["--piglet-xml", str(fit)])
    else:
        args.extend(["--beads", "2"])
    monkeypatch.setattr(sweep, "load_model", lambda args: HarmonicTrap(.1))
    control = sweep.main([*args, "--output", str(tmp_path / "whole.json")])
    path = tmp_path / "partial.json"
    original = sweep.run_case

    def interrupt(*a):
        if a[-1][0] == "bcocb-0.25":
            raise InterruptedError
        return original(*a)

    monkeypatch.setattr(sweep, "run_case", interrupt)
    with pytest.raises(InterruptedError):
        sweep.main([*args, "--output", str(path)])
    first = json.loads(path.read_text())

    def resume(*a):
        atoms = a[2]
        assert a[-1][0].startswith("bcocb")
        assert not atoms.has("momenta")
        if not piglet:
            fixed, = atoms.constraints
            np.testing.assert_array_equal(fixed.get_indices(), [3])
        np.testing.assert_array_equal(atoms.get_tags(), [1, 3, 4, 2, 5, 6])
        np.testing.assert_array_equal(atoms.info["external_field"], box.info["external_field"])
        return original(*a)

    monkeypatch.setattr(sweep, "run_case", resume)
    resumed = sweep.main([*args, "--output", str(path)])
    for key, group in control["groups"].items():
        actual = resumed["groups"][key]["runs"]
        assert actual[group["reference"]] == first["groups"][key]["runs"][group["reference"]]
        assert {k: v["samples"] for k, v in actual.items()} == {k: v["samples"] for k, v in group["runs"].items()}

    first["box"]["positions_A"][0][0] += .25
    sweep.save(path, first)
    with pytest.raises(SystemExit):
        sweep.main([*args, "--output", str(path)])
    assert json.loads(path.read_text()) == first


def test_water_retry_preserves_piglet_constraint_refusal(tmp_path, monkeypatch):
    from ase.constraints import FixAtoms
    from bench import pimd_water as sweep

    start, fit, out = (tmp_path / name for name in ("fixed.traj", "fit.xml", "report.json"))
    box = water()
    box.set_constraint(FixAtoms(indices=[1]))
    write(start, box)
    _water_fit(fit)
    monkeypatch.setattr(sweep, "load_model", lambda args: HarmonicTrap(.1))
    args = ["--synthetic", "--structure", str(start), "--piglet-xml", str(fit), "--walkers", "1",
            "--duration-fs", "2", "--discard-fs", "0", "--sample-fs", "1", "--output", str(out)]
    for _ in range(2):
        with pytest.raises(ValueError, match="PIGLET fits apply to unconstrained"):
            sweep.main(args)
        assert not json.loads(out.read_text())["groups"]


def test_water_timestep_piglet_each_fit_has_its_own_reference(tmp_path, monkeypatch):
    from bench import pimd_water as sweep

    start = tmp_path / "box.traj"
    write(start, water())
    inputs = []
    for p in (2, 4):
        fit = tmp_path / f"fit-{p}.xml"
        _water_fit(fit, p)
        inputs.append(str(fit))
    path = tmp_path / "report.json"
    monkeypatch.setattr(sweep, "load_model", lambda args: HarmonicTrap(.1))
    args = ["--synthetic", "--walkers", "1", "--structure", str(start), "--piglet-xml", *inputs, *inputs,
            "--duration-fs", "2", "--discard-fs", "0", "--sample-fs", "1", "--output", str(path)]
    report = sweep.main(args)
    assert report["settings"]["first_sample_fs"] == 1
    assert len(report["groups"]) == 2
    assert set(report["groups"]) == set(report["settings"]["piglet_sha256"])
    assert sorted(g["beads"] for g in report["groups"].values()) == [2, 4]
    for g in report["groups"].values():
        assert g["reference"] == "obabo-0.1"
        assert {r["seed"] for r in g["runs"].values()} == {sweep.stage_seed(11, 8 * g["beads"] + 4)}
        assert [r["steps"] for r in g["runs"].values()] == [20, 8, 4]
        assert all(r["free_ring"] == "exact" and r["sampling_masses"] is None for r in g["runs"].values())
        for d in g["case_minus_reference"].values():
            assert d["potential_meV_per_molecule"]["sem"] is None and sweep.MOTION not in d
    with pytest.raises(SystemExit):
        sweep.main([*args, "--beads", "4"])
    fit.write_text(fit.read_text().replace("1200", "1250"))
    with pytest.raises(SystemExit):
        sweep.main(args)
    assert report == json.loads(path.read_text())


@pytest.mark.parametrize("flags", [("--beads", "1"), ("--walker-batch", "0"), ("--max-atoms", "-1"),
                                    ("--duration-fs", "1801"), ("--sample-fs", "4"), ("--molecules", "1")])
def test_water_sweep_rejects_bad_settings_before_loading(tmp_path, flags, monkeypatch):
    from bench import pimd_water as sweep

    monkeypatch.setattr(sweep, "load_model", lambda args: pytest.fail("invalid settings loaded the model"))
    with pytest.raises(SystemExit):
        sweep.main(["--synthetic", "--output", str(tmp_path / "water.json"), *flags])


def test_water_intervals_compare_every_method_on_one_grid_and_resume(tmp_path, monkeypatch):
    from bench import pimd_water as sweep
    from turbomace import TurboMACEWarning

    box = tmp_path / "box.traj"
    write(box, water())
    full, inner, fit, out = [tmp_path / name for name in ("full", "inner", "fit.xml", "results.json")]
    full.write_bytes(b"full")
    inner.write_bytes(b"inner")
    _water_fit(fit, 2)
    args = ["--model", str(full), "--inner-model", str(inner), "--structure", str(box), "--beads", "6",
            "--intervals", "4", "--eco-beads", "4", "--piglet-xml", str(fit), "--walkers", "2",
            "--walker-batch", "1", "--duration-fs", "4", "--discard-fs", "2", "--sample-fs", "2",
            "--output", str(out)]
    monkeypatch.setattr(sweep, "load_model", lambda a: HarmonicTrap(.1 if a.model == str(full) else .08))
    original = sweep.run_case

    def interrupt(*a, **kw):
        if a[-1][0] == "every-4" and a[-3] == 2:
            raise RuntimeError("interrupted comparison")
        return original(*a, **kw)

    monkeypatch.setattr(sweep, "run_case", interrupt)
    with pytest.raises(RuntimeError, match="interrupted comparison"):
        sweep.main(args)
    saved = json.loads(out.read_text())["groups"]["pile-6"]
    monkeypatch.setattr(sweep, "run_case", original)
    with pytest.warns(TurboMACEWarning, match="PIGLET"):
        report = sweep.main(args)
    groups = report["groups"]
    assert report["settings"]["intervals"] == [1, 4]
    assert report["settings"]["motion_steps"] == 0
    assert groups["pile-6"] == saved
    assert len(groups) == 4 and len(report["case_minus_trotter"]) == 7
    assert groups["eco-4"]["runs"]["every-4"]["eco_cm"] == 4000
    assert groups["pile-2"]["runs"]["every-4"]["eco_cm"] is None
    for group in groups.values():
        reference, split = (group["runs"][f"every-{n}"] for n in (1, 4))
        assert reference["seed"] == split["seed"]
        assert reference["outer_fs"] == .5 and split["outer_fs"] == 2.
        assert [s["frames"] for s in split["samples"]] == [2, 2]
        for s in split["samples"]:
            assert 2 * s[sweep.SPECIES[0]] + s[sweep.SPECIES[1]] == pytest.approx(s["kinetic_cv_meV_per_molecule"])
        delta = group["case_minus_reference"]["every-4"]
        assert all(delta[key]["sem"] >= 0 for key in sweep.SPECIES)
    assert report == sweep.main(args)
    inner.write_bytes(b"changed")
    with pytest.raises(SystemExit):
        sweep.main(args)
    assert json.loads(out.read_text()) == report


@pytest.mark.parametrize("extra", [
    ["--intervals", "3"], ["--intervals", "4", "0"], ["--intervals", "1"], ["--omega-max", "4000"],
    ["--eco-beads", "1"], ["--eco-beads", "2", "--omega-max", "nan"],
])
def test_water_interval_alignment_is_checked_before_loading(tmp_path, extra, monkeypatch):
    from bench import pimd_water as sweep

    inner = tmp_path / "inner"
    inner.write_bytes(b"inner")
    monkeypatch.setattr(sweep, "load_model", lambda a: pytest.fail("invalid options loaded a model"))
    args = ["--model", "full", "--inner-model", str(inner), "--output", str(tmp_path / "out"), "--sample-fs", "2"]
    with pytest.raises(SystemExit):
        sweep.main([*args, *extra])


def test_eco_single_walker_uncertainty_and_invalid_times(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    from eco_water import assess_energies

    row = dict(beads=8, scheme="trotter", potential=[1., .1], kinetic_cv=[2., .1],
               potential_walker_sem=None, kinetic_cv_walker_sem=None, wall_s=1.)
    report = dict(reference=row, reference_check=dict(row, beads=4), runs=[dict(row, scheme="eco", beads=2)])
    unknown = assess_energies(report, 1., walker_sem=True)
    assert unknown["fastest_measured"] is None
    assert unknown["candidates"][0]["difference_meV_per_molecule"]["potential"]["sem"] is None
    for bad in (0., -1., np.inf, np.nan):
        report["runs"][0]["wall_s"] = bad
        measured = assess_energies(report, 1.)
        assert measured["fastest_measured"] is None
        json.dumps(measured, allow_nan=False)


def test_eco_observables_share_uniform_frames(tmp_path, monkeypatch):
    """Step 11 is recorded in the log for diagnostics, with no corresponding trajectory frame."""
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water

    path = tmp_path / "water.traj"
    write(path, water())
    out = tmp_path / "result.json"
    monkeypatch.setattr(eco_water, "load_model", lambda args: HarmonicTrap(0.2))
    argv = ["eco_water", "--synthetic", "--structure", str(path), "--walkers", "2", "--steps", "11",
            "--beads", "4", "--reference", "8", "--suzuki-chin", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    original = eco_water.pimd
    cases = []

    def capture(*args, **kwargs):
        runs = original(*args, **kwargs)
        cases.append(runs)
        return runs

    monkeypatch.setattr(eco_water, "pimd", capture)
    eco_water.main()
    report = json.loads(out.read_text())
    for row, runs in zip([report["reference"], *report["runs"]], cases, strict=True):
        assert row["samples"] == 3
        assert row["sample_interval"] == 2
        for name in ("potential", "kinetic_cv"):
            values = []
            ti = []
            for result in runs:
                assert result.log["step"][-1] == 11
                log = result.log[np.isin(result.log["step"], (6, 8, 10))]
                values.append(log[name] * 1000 / report["molecules"])
                if row["scheme"] == "trotter":
                    ti.append(replace(result, log=log).mean(name, reweight="ti")[0] * 1000 / report["molecules"])
            samples = np.asarray(values)
            np.testing.assert_allclose(row[name + "_walker_means"], samples.mean(axis=1), rtol=1.e-13)
            np.testing.assert_allclose(row[name + "_walker_drift"], samples[:, -1] - samples[:, 0])
            if ti:
                assert row[name + "_ti"][0] == pytest.approx(np.mean(ti))
    monkeypatch.setattr(sys, "argv", argv + ["--discard-ps", "0.0024"])
    with pytest.raises(SystemExit):
        eco_water.main()

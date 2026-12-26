"""Regression cases for the independent-box water comparison."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_efficiency

    return eco_efficiency


@pytest.fixture
def sweeps():
    reports = []
    for i in range(4):
        def case(beads, scheme, wall, seed, offset):
            # Strong common box variation cancels in the paired differences.
            # The Trotter values have an exact leading 1/P² correction.
            values = (np.arange(8.) + i + offset).tolist()
            return dict(beads=beads, scheme=scheme, seed=i * 10 + seed, wall_s=wall, samples=351, sample_interval=80,
                        setup_s=.3, propagation_s=wall - .3, torch_peak_bytes=100, process_peak_rss_bytes=200,
                        timing_identity=dict(device_uuid="test", driver_sha256="abc", build=dict(commit="abc123", dirty="false")),
                        potential_walker_means=values, kinetic_cv_walker_means=values,
                        potential_walker_drift=[0.] * 8, kinetic_cv_walker_drift=[0.] * 8,
                        rdf=dict(OH=[1., 2.], HH=[.2, 1.]), rgyr_H=[.1, .0001])

        reports.append(dict(settings=dict(independent_boxes=True, walkers=8, seed_base=i + 18,
                                          reference=[128, 256], steps=60000, timestep=.25, temperature=250.),
                            model_sha256="a" * 64, discard_fs=8000, precision="fp64", walkers=8, r=[.5, 1.],
                            generated_boxes=[dict(positions=[[i, j, 0.]]) for j in range(8)],
                            reference=case(256, "trotter", 7200., 1, -10240 / 256**2),
                            reference_check=case(128, "trotter", 3800., 2, -10240 / 128**2),
                            runs=[case(32, "trotter", 1070., 3, -10.), case(32, "eco", 1070., 4, -10240 / 128**2)]))
    return reports


def test_identical_paired_fluctuations(study, sweeps):
    result = study.assess(sweeps[::-1], 32)
    assert result == study.assess(sweeps, 32)
    assert result["boxes"] == 32 and result["not_assessed"] == []
    assert result["useful_gain"] is True
    k = result["energies_meV_per_molecule"]["kinetic_cv"]
    assert k["reference_fit"]["reference_minus_limit"]["mean"] == pytest.approx(-.15625)
    assert k["eco_minus_check"]["sem"] == 0.
    assert k["minus_reference"]["eco"]["bound"] == pytest.approx(.46875)
    estimate = k["efficiency"]
    assert estimate["gain"] == pytest.approx(3800 / 1070)
    assert estimate["paired_bootstrap95"] == pytest.approx([3800 / 1070] * 2)
    assert estimate["independent_f95"][0] == pytest.approx(3800 / 1070 / 2.048582)
    for report in sweeps:
        report["runs"][1]["wall_s"] = 3000
    assert study.assess(sweeps, 32)["useful_gain"] is False


def test_published_rounded_wall_spread_blocks_speedup(study, sweeps):
    # #373, R5, 11 December. Only these wall times come from the measurement.
    for report, check, eco in zip(sweeps, [3843, 3771, 3813, 3779], [1108, 1036, 1084, 1071], strict=True):
        report["reference_check"]["wall_s"] = check
        report["runs"][1]["wall_s"] = eco
    sweeps[0]["reference"].update(resumed_trajectory=True, wall_s=None)
    result = study.assess(sweeps, 32)
    assert result["wall_ratio"] == pytest.approx(3.54, abs=.01)
    assert result["timing"]["reference"]["spread"] is None
    assert result["timing"]["eco"]["spread"] == pytest.approx(72 / 1074.75)
    assert result["not_assessed"] == ["eco time missing or spread above 5%"]
    assert result["useful_gain"] is None


def test_no_comparison_after_resuming_control_or_losing_drift(study, sweeps):
    sweeps[0]["reference_check"]["resumed_trajectory"] = True
    sweeps[1]["runs"][1].pop("potential_walker_drift")
    sweeps[2]["runs"][1]["timing_identity"]["device_uuid"] = "different"
    result = study.assess(sweeps, 32)
    assert "inconsistent case provenance" in result["not_assessed"]
    assert "eco missing potential half differences" in result["not_assessed"]
    assert result["wall_ratio"] is None and result["useful_gain"] is None
    assert result["energies_meV_per_molecule"]["potential"]["efficiency"] is None


def test_requires_both_energies_structure_and_drift(study, sweeps):
    for report in sweeps:
        report["reference"]["potential_walker_drift"] = [.31] * 8
        report["runs"][1]["kinetic_cv_walker_means"] = [10.] * 8
        report["runs"][1]["rdf"]["OH"][0] += .041
        report["runs"][1]["potential_walker_means"] = list(range(1, 9))
        report["runs"][0]["kinetic_cv_walker_means"] = [50.] * 8
    result = study.assess(sweeps, 32)
    assert result["useful_gain"] is None
    for match in ("drift", "structural", "5 meV", "reference convergence", "efficiency interval", "energies differ"):
        assert any(match in reason for reason in result["not_assessed"])


def test_reject_invalid_inputs(study, sweeps):
    with pytest.raises(ValueError, match="even number"):
        study.assess(sweeps[:3], 32)
    with pytest.raises(ValueError, match="repeated seed base"):
        study.assess(sweeps * 2, 32)
    with pytest.raises(ValueError, match="two increasing"):
        study.assess(sweeps, 128)
    for match, path, value in [
        ("settings", ["precision"], "fp32"),
        ("missing starting boxes", ["generated_boxes"], []),
        ("repeated starting box", ["generated_boxes"], sweeps[1]["generated_boxes"]),
        ("exactly one", ["runs"], []),
        ("repeated case seed", ["reference", "seed"], 2),
        ("positive wall", ["runs", 1, "wall_s"], -1),
        ("finite potential", ["runs", 1, "potential_walker_means"], [np.inf] * 8),
        ("invalid OH", ["reference", "rdf", "OH"], [np.nan, 0.]),
        ("finite H", ["reference", "rgyr_H"], [0., 0.]),
    ]:
        reports = copy.deepcopy(sweeps)
        target = reports[0]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError, match=match):
            study.assess(reports, 32)


def test_cli_audits_source_files(study, sweeps, tmp_path, capsys):
    paths = []
    for i, report in enumerate(sweeps[:2]):
        report["model_sha256"] = None
        report["reference"].pop("timing_identity")
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(report))
        paths.append(str(path))
    study.main(paths)
    result = json.loads(capsys.readouterr().out)
    assert sorted(result["source_sha256"]) == paths and result["useful_gain"] is None
    assert "no trained model digest" in result["not_assessed"]
    with pytest.raises(SystemExit, match="2"):
        study.main([paths[0], paths[0]])


def test_short_incomplete_and_nonindependent_sweeps(study, sweeps):
    for report in sweeps:
        report["reference"]["sample_interval"] = 11
        report["discard_fs"] = 1000
    reasons = study.assess(sweeps, 32)["not_assessed"]
    assert "missing or incompatible trajectory grids" in reasons
    assert "less than 8 ps equilibration or 7 ps production" in reasons
    for report in sweeps:
        report["reference"]["sample_interval"] = 80
    assert any("sample count" in r for r in study.assess(sweeps, 32)["not_assessed"])
    for report in sweeps:
        report["settings"]["independent_boxes"] = False
    with pytest.raises(ValueError, match="independent-boxes"):
        study.assess(sweeps, 32)

"""Compare full and stored regional swap blocks with an explicitly counted pair control (#1099)."""
import json

import numpy as np
import pytest

from bench import surrogate_swap as bench


def _small_run(tmp_path, monkeypatch, extra=()):
    from ase.build import bulk
    from support.model_cases import variant_export

    model = tmp_path / "model.tmace"
    variant_export("density").save(str(model))
    # A long periodic column has room for separated regions in a small test.
    at = bulk("C", "fcc", a=3.6, cubic=True).repeat((1, 1, 16))
    at.numbers = np.tile([1, 6, 8, 6], 16)
    at.rattle(.02, seed=3)
    monkeypatch.setattr(bench, "structure", lambda repeat: at.copy())
    path = tmp_path / "results.json"
    args = [str(model), "--device", "cpu", "--repeats", "1", "--samples", "4", "--k", "3", "--chains", "2",
            "--attempts", "8", "--blocks", "8", "--timing", "4", "--region-radii", "3.0", "--region-eval", "both",
            "--global-interval", "4", "--batch-chains", "--output", str(path), *extra]
    bench.main(args)
    return model, path, json.loads(path.read_text(), parse_constant=pytest.fail)


def test_regional_rows_and_retiming(tmp_path, monkeypatch):
    model, path, result = _small_run(tmp_path, monkeypatch, ["--max-rhat", "1.05"])
    regions = [r for r in result["rows"] if "region_radius" in r]
    assert len(regions) == 4
    assert all(r["region_gap"] is None and r["correction_groups"] == r["region_proposals"] for r in regions)
    for a, b in zip(regions[:2], regions[2:]):
        assert not a["local"] and b["local"]
        assert a["walkers"] == b["walkers"] == 1
        assert a["global_blocks"] == 4 and a["regional_blocks"] == 12
        assert a["regions_per_local_block"] > 1
        assert a["region_attempts"] >= a["region_proposals"] >= a["region_accepted"] >= a["block_accepted"]
        assert a["changed_sites"] >= 2 * a["region_accepted"]
        assert a["changed_per_block"] == a["changed_sites"] / 16
        assert a["call_fraction"] == (16 - a["block_returns"]) / 16
        for key in ("region_proposals", "region_accepted", "changed_sites", "block_returns", "block_accepted",
                    "mean_unlike", "mean_wave", "region_attempts"):
            assert a[key] == b[key]
        assert a["mean_energy"] == pytest.approx(b["mean_energy"], abs=1.e-9)
    assert [(r["method"], r["k"], r["fit_samples"]) for r in regions[:2]] == [
        ("region pairs", 1, 0), ("region fit", 3, 4)]
    dest = tmp_path / "retimed.json"
    args = [str(model), "--device", "cpu", "--retime", str(path), "--output", str(dest)]
    with pytest.raises(SystemExit):
        bench.main([*args, "--timing", "3"])
    with pytest.raises(SystemExit):
        bench.main([*args, "--timing", "8", "--device", "cuda:0"])
    bench.main([*args, "--timing", "8"])
    new = json.loads(dest.read_text(), parse_constant=pytest.fail)
    assert new["meta"]["options"]["max_rhat"] == 1.05
    assert new["meta"]["model_sha256"] == result["meta"]["model_sha256"]
    assert len(new["meta"]["model_sha256"]) == 64
    assert new["meta"]["timing_starts"] == result["meta"]["timing_starts"]
    retimed = [r for r in new["rows"] if "region_radius" in r]
    assert len(retimed) == 4
    for old, row in zip(regions, retimed):
        assert row["timing"] == 8 and row["seconds_per_block"] > 0
        for key in ("method", "k", "region_radius", "global_interval", "local", "tau_unlike", "changed_sites"):
            assert old[key] == row[key]

    for section, key in (("meta", "timing_starts"), ("meta", "precision"), ("meta", "model_sha256"),
                         ("region fit", "fit_samples")):
        broken = json.loads(json.dumps(result))
        target = broken["meta"] if section == "meta" else next(r for r in broken["rows"] if r["method"] == section)
        del target[key]
        path.write_text(json.dumps(broken))
        with pytest.raises(SystemExit):
            bench.main([*args, "--timing", "8"])


def test_grouped_regions_retime_with_saved_gaps(tmp_path, monkeypatch):
    model, path, result = _small_run(tmp_path, monkeypatch, ["--region-gaps", "0", "7"])
    regions = [r for r in result["rows"] if "region_radius" in r]
    assert [r["region_gap"] for r in regions] == [None] * 4 + [0.] * 4 + [7.] * 4
    assert any(r["max_group_size"] > 1 and r["regions_per_correction"] > 1 for r in regions)
    for group in (regions[4:8], regions[8:]):
        for full, sums in zip(group[:2], group[2:]):
            assert full["mean_energy"] == pytest.approx(sums["mean_energy"], abs=1.e-9)
            for key in ("correction_groups", "changed_sites", "mean_unlike", "region_accepted"):
                assert full[key] == sums[key]
    gaps = []
    measure = bench.seconds_per_block

    def record(*args, **kwargs):
        if kwargs.get("region"):
            gaps.append(kwargs["region"]["region_gap"])
        return measure(*args, **kwargs)

    monkeypatch.setattr(bench, "seconds_per_block", record)
    bench.main([str(model), "--device", "cpu", "--retime", str(path), "--timing", "4"])
    assert gaps == [r["region_gap"] for r in regions]


@pytest.mark.parametrize("flags", [
    ["--region-gaps", "5"], ["--region-radii", "3", "--region-gaps", "-1"],
    ["--region-radii", "3", "--region-gaps", "inf"], ["--region-radii", "3", "--region-gaps", "0", "0"],
    ["--region-radii", "-1"], ["--region-radii", "inf"], ["--region-radii", "3", "3"],
    ["--global-interval", "3"], ["--region-eval", "sums"], ["--region-radii", "4", "--global-interval", "1"],
    ["--region-radii", "4", "--region-eval", "both"], ["--region-radii", "4", "--retime", "data.json"],
    ["--region-radii", "4", "--timing", "7"], ["--region-radii", "4", "--blocks", "7"],
])
def test_invalid_regional_plans(flags):
    with pytest.raises(SystemExit):
        bench.main(["unused", *flags])


def test_regional_chain_batches_are_unsupported():
    at = bench.structure(1)
    with pytest.raises(ValueError, match="one structure"):
        bench.chains_of(bench.Zero(), at, 1, bench.Zero(), 300., 4, 2, bench.observer(at),
                        batched=True, region={"region_radius": 1.})
    with pytest.raises(ValueError, match="one structure"):
        bench.seconds_per_block(bench.Zero(), [at, at], 1, bench.Zero(), 300., 4,
                                walkers=2, region={"region_radius": 1.})


def test_stationarity_screen_withholds_all_three_rates_and_invalid_baselines():
    serial = dict(method="serial", walkers=1, k=1, chains=4, start="random", fit_seconds=0.,
                  rhat_energy=1., rhat_wave=1., rhat_unlike=1., tau_energy=1., tau_wave=1., tau_unlike=1.,
                  tau_energy_error=.1, tau_unlike_error=.2, tau_wave_error=.3, seconds_per_block=2.,
                  mean_energy=1., mean_unlike=0., mean_unlike_error=0., unlike_halves=[0., 0.], mean_wave=0.,
                  mean_wave_error=0., call_fraction=1., acceptance=.3)
    candidate = dict(serial, method="surrogate", k=4, seconds_per_block=1., fit_seconds=1.)
    passing = bench._finish([serial.copy(), candidate.copy()], 10, 1.05)
    assert passing[1]["rate_exclusions"] == [] and passing[1]["gain_wave"] == 2.
    failed = bench._finish([serial.copy(), dict(candidate, rhat_wave=1.6, tau_energy=None)], 10, 1.05)
    assert set(failed[1]["rate_exclusions"]) == {"tau_energy", "rhat_wave"}
    assert not failed[1]["reference_excluded"]
    for name in ("energy", "wave", "unlike"):
        assert np.isnan(failed[1][f"ess_per_second_{name}"])
        assert np.isnan(failed[1][f"gain_{name}"])
        assert failed[1][f"break_even_s_{name}"] is None
    no_reference = bench._finish([dict(serial, start="equilibrated"), candidate.copy()], 10, 1.05)
    assert no_reference[1]["reference_excluded"]
    assert no_reference[1]["ess_per_second_energy"] == 1.
    assert np.isnan(no_reference[1]["gain_energy"])
    assert no_reference[0]["rate_exclusions"] == ["need independent starts"]


def test_overlap_attribution_distinguishes_the_background_and_periodic_ties():
    from ase import Atoms

    from bench import swap_overlap as overlap

    at = Atoms(numbers=[1, 2, 2, 1], positions=[[i, 0, 0] for i in range(4)], cell=[4, 8, 8], pbc=True)
    moves = {(0,): [1., 0., 0., 0.], (2,): [0., 0., .3, 0.], (0, 2): [.5, .2, .4, .4]}
    first, after, cross = overlap.attribution(at, lambda sites: np.array(moves[tuple(sites)]), [0], [2])
    # Sites 1 and 3 are equidistant, including the tie across the periodic face.
    np.testing.assert_allclose(first, [-.2, .4], atol=1e-14)
    np.testing.assert_allclose(after, [-.4, .2], atol=1e-14)
    assert cross == pytest.approx(.2)


def test_overlap_diagnostic_agrees_with_fresh_site_energies(tmp_path):
    from ase.io import write
    from support.model_cases import variant_export
    from turbomace import load

    from bench import swap_overlap as overlap

    at = bench.structure(3)
    at.numbers -= 27
    at.numbers[at.numbers == 2] = 6
    potential = tmp_path / "model.tmace"
    variant_export("density").save(str(potential))
    model = load(str(potential), precision="fp64", radial="exact", num_threads=1)
    score = overlap._scorer(model, at)

    def fresh(atoms):
        return model.compute([atoms], node_energy=True, forces=False, stress=False)["node_energy"].copy()

    left, right = overlap.draw_pair(at, 4, 3.2, 3., 1., np.random.default_rng(42))
    assert 3. <= overlap._distances(at, left)[right].min() < 4.
    for sites in (left, right, np.sort(np.r_[left, right])):
        trial = at.copy()
        trial.numbers[sites] = 7 - trial.numbers[sites]
        np.testing.assert_array_equal(np.sort(trial.numbers), np.sort(at.numbers))
        np.testing.assert_allclose(score(sites), fresh(trial) - fresh(at), rtol=0, atol=1e-10)
    path, out = tmp_path / "at.extxyz", tmp_path / "out.json"
    write(path, at)
    args = [str(potential), str(path), "--gaps", "3", "--sizes", "1", "4", "--pairs", "2"]
    overlap.main([*args, "--output", str(out)])
    report = json.loads(out.read_text(), parse_constant=pytest.fail)
    assert [r["size"] for r in report["rows"]] == [1, 4]
    assert all(r["pairs"] == 2 and r["either_max_mev"] >= r["initial_max_mev"] for r in report["rows"])
    assert report["meta"]["atoms"] == len(at)
    for args2 in (["--sizes", "3"], ["--gaps", "0"], ["--width", "inf"], ["--output", str(path)]):
        with pytest.raises(SystemExit):
            overlap.main([*args, *args2])
    with pytest.raises(ValueError, match="could not fit"):
        overlap.draw_pair(at, 4, 3., 100., .1, np.random.default_rng(1))
    at.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        overlap._scorer(model, at)


def test_retiming_needs_original_model_and_precision(tmp_path):
    f = tmp_path / "model.tmace"
    f.write_bytes(b"test")
    results = tmp_path / "test.json"
    results.write_text(json.dumps({"rows": [], "meta": {"model_sha256": "changed"}}))
    args = [str(f), "--retime", str(results)]
    with pytest.raises(SystemExit):
        bench.main(args)
    results.write_text(json.dumps({"rows": [], "meta": {"precision": "fp64"}}))
    with pytest.raises(SystemExit):
        bench.main([*args, "--precision", "fp32"])
    with pytest.raises(SystemExit):
        bench.main([*args, "--output", str(f)])
    for limit in ("0.5", "nan", "inf"):
        with pytest.raises(SystemExit):
            bench.main([*args, "--max-rhat", limit])
    assert f.read_bytes() == b"test"

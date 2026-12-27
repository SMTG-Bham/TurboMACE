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
    model, path, result = _small_run(tmp_path, monkeypatch)
    regions = [r for r in result["rows"] if "region_radius" in r]
    assert len(regions) == 4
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
    bench.main([*args, "--timing", "8"])
    new = json.loads(dest.read_text(), parse_constant=pytest.fail)
    assert new["meta"]["timing_starts"] == result["meta"]["timing_starts"]
    retimed = [r for r in new["rows"] if "region_radius" in r]
    assert len(retimed) == 4
    for old, row in zip(regions, retimed):
        assert row["timing"] == 8 and row["seconds_per_block"] > 0
        for key in ("method", "k", "region_radius", "global_interval", "local", "tau_unlike", "changed_sites"):
            assert old[key] == row[key]


@pytest.mark.parametrize("flags", [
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

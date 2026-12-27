"""Offline accounting for complete force and stress readout sweeps."""

from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bench import readout_sweeps as sweeps


def test_sweeps_keep_the_largest_peak_and_all_derivative_trials(tmp_path, monkeypatch):
    import torch
    from turbomace import readout_fit
    from turbomace.program import Program

    seen = []
    peaks = iter([2, 16, 5, 17, 3, 12, 4])
    runs = Counter()

    def check_device(device):
        assert device == "cuda:2"
        seen.append(device)

    def peak(device):
        check_device(device)
        return next(peaks) * 2 ** 20

    def features(program, atoms, *, orientation="auto", forces=True, **kw):
        assert kw["device"] == "cuda:2"
        if not forces:
            return
        assert kw["capture"]
        runs[orientation] += 1
        # Only the first timed repeat has a discrepancy or a long recording.
        first = runs[orientation] == 2
        diff = {"coordinates": .2, "timed": .1}.get(orientation, 0.) if first else 0.
        return SimpleNamespace(phi=np.ones((1, 7)), jac=np.full((405, 7), 1 + diff),
                               sjac=np.full((6, 7), 1 - diff), record_seconds=1. if first else .01,
                               orientation={"weights": 1}, sweep_timings=[{"index": runs[orientation]}])

    monkeypatch.setattr(torch.cuda, "synchronize", check_device)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", check_device)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", peak)
    monkeypatch.setattr(Program, "load", lambda path: object())
    monkeypatch.setattr(readout_fit, "readout_features", features)
    path = tmp_path / "rows.json"
    sweeps.main(["model", str(tmp_path), "--device", "cuda:2", "--capture", "--timed", "--repeats", "2",
                 "--frames", "1", "--cases", "SrTiO3", "--json", str(path)])
    row, = json.loads(path.read_text())["rows"]
    assert len(seen) == 28
    assert row["phi_peak_mib"] == 2 and row["weights_peak_mib"] == 16
    assert row["timed_record_s"] == row["weights_record_s"] == row["coordinates_record_s"] == .505
    assert row["coordinates_peak_mib"] == 17 and row["timed_peak_mib"] == 12
    assert [s["peak_mib"] for s in row["samples"]["coordinates"]] == [17, 3]
    assert [s["record_s"] for s in row["samples"]["timed"]] == [1., .01]
    assert [s["pilots"] for s in row["samples"]["timed"]] == [[{"index": 2}], [{"index": 3}]]
    assert row["max_abs_diff"] == pytest.approx(.2)
    assert row["stress_max_abs_diff"] == pytest.approx(.2)
    assert row["rel_frobenius_diff"] == pytest.approx(.2)
    assert row["timed_jac_max_abs_diff"] == pytest.approx(.1)
    assert row["timed_stress_max_abs_diff"] == pytest.approx(.1)


@pytest.mark.parametrize("field", ["phi", "jac", "sjac"])
@pytest.mark.parametrize("bad", [None, np.zeros((3, 1)), np.full((1, 1), np.nan)])
def test_sweeps_reject_incomplete_derivatives(field, bad):
    values = dict(phi=np.zeros((1, 1)), jac=np.zeros((1, 1)), sjac=np.zeros((1, 1)))
    ref = SimpleNamespace(**values)
    values[field] = bad
    with pytest.raises(RuntimeError, match=field):
        sweeps._compare(ref, SimpleNamespace(**values), True)

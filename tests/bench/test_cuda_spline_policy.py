"""Exercise the #970 fixtures and comparison using CPU-only checks."""

import json

import numpy as np
import pytest

from bench import cuda_spline_tables as study
from bench import suite


POLICY = suite.ROOT / "bench/configs/cuda_spline_policy.json"


def test_spline_alloy_fixtures_match_selection_study():
    cases = suite.load_config(POLICY)["cases"]
    assert len(cases) == 8
    assert {(c["structure"]["elements"], c["precision"]) for c in cases} == {
        (n, p) for n in study.SETS for p in ("fp32", "fp64")}
    for case in cases:
        count = case["structure"]["elements"]
        elements = study.SETS[count]
        with pytest.raises(suite.UnsupportedCase, match="entire element set"):
            suite._structures(case, elements[:-1])
        got, = suite._structures(case, elements)
        expected = study.cell(elements)
        assert got == expected and len(got) == 1536 and len(set(got.numbers)) == count
        second = suite._structures({**case, "batch": 2}, elements)[1]
        assert second == study.cell(elements, seed=1) and not np.array_equal(second.positions, got.positions)


@pytest.mark.parametrize("change", [{"elements": n} for n in (None, True, 2.0, 3)] +
                         [{"repeat": 2}, {"kind": "bulk"}, {"kind": "mgo"}])
def test_spline_alloy_refuses_ambiguous_cases(tmp_path, change):
    config = json.loads(POLICY.read_text())
    config["cases"][0]["structure"].update(change)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="spline_alloy|unknown structure fields"):
        suite.load_config(path)

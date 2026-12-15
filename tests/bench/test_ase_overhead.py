"""ASE timing CLI and the CUDA moving-cell comparison."""
import json
import os

import pytest

from bench import ase_overhead


@pytest.mark.parametrize("options", [("--device", "cpu"), ("--device", "cuda", "--calls", "1")])
def test_moving_requires_cuda_and_multiple_frames(options, capsys):
    with pytest.raises(SystemExit) as exc:
        ase_overhead.main(["--moving", "--model", "unused.tmace", *options])
    assert exc.value.code == 2
    assert "--moving requires" in capsys.readouterr().err


@pytest.mark.cuda
def test_moving_ase_report(tmp_path):
    from support.devices import skip_unless_cuda

    skip_unless_cuda()
    model = os.environ.get("TM_REPEATED_MPA0")
    if not model:
        pytest.skip("requires TM_REPEATED_MPA0 pointing to an exported MPA-0 model")
    output = tmp_path / "moving.json"
    assert ase_overhead.main(["--moving", "--device", "cuda", "--precision", "fp32", "--model", model,
                              "--sizes", "2", "--calls", "3", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    for key in ("coincident", "fresh_coincident"):
        assert "coincident" in report["validation"][key]
    modes = ["host", "resident", "prepared", "ase"]
    assert [row["mode"] for row in report["rows"]] == modes + modes[::-1]
    for row in report["rows"]:
        assert row["atoms"] == 40 and row["rebuilds"] == 1
        assert len(row["samples"]) == 3 and len(row["errors"]) == 2
        for errors in row["errors"]:
            assert set(errors) == {"energy", "forces", "stress"}
            assert max(errors.values()) < 1e-4

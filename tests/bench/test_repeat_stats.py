import json

import pytest

from bench import repeat_stats


def _archive(directory):
    cases = [{"tool": "turbomace", "atoms": 8, "count": 2, "max_atoms": 64},
             {"tool": "mace-ase", "atoms": 8, "count": 1}]
    files = {}
    for rep, wall in enumerate((9., 2., 3.)):
        name = f"r{rep}.json"
        files[name] = dict(commit="abc1234", hardware="gpu", job=rep, kind="md_tools")
        args = dict(precision="fp32", seed=9, output=name)
        rows = [{**case, "wall_s": wall} for case in cases]
        if rep == 1:
            rows.reverse()
            rows[0].update(error="out of memory")
        (directory / name).write_text(json.dumps(dict(args=args, environment={"gpu": "cuda"}, rows=rows)))
    manifest = dict(files=files, hardware={"gpu": "A100", "cpu": "Xeon"}, model="example.model")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return list(files)


def test_repeats_match_cases_across_reordered_files_and_retain_failures(tmp_path, capsys):
    files = _archive(tmp_path)
    assert repeat_stats.main([str(tmp_path), *files, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    tm, ase = report["rows"]
    assert (tm["complete"], tm["median"], tm["minimum"], tm["maximum"]) == (3, 3., 2., 9.)
    assert ase["errors"] == {"r1.json": "out of memory"} and ase["complete"] == 2 and "median" not in ase


@pytest.mark.parametrize("field", ["commit", "hardware", "precision", "environment", "max_atoms", "duplicate"])
def test_repeats_reject_unmatched_or_reused_measurements(tmp_path, field):
    files = _archive(tmp_path)
    path = tmp_path / ("manifest.json" if field in ("commit", "hardware") else files[1])
    data = json.loads(path.read_text())
    if field in ("commit", "hardware"):
        data["files"][files[1]][field] = "new" if field == "commit" else "cpu"
    elif field == "environment":
        data[field]["gpu"] = "mps"
    elif field == "precision":
        data["args"][field] = "fp64"
    elif field == "max_atoms":
        data["rows"][1][field] = 128
    else:
        files[1] = files[0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differ|more than once"):
        repeat_stats.summarize(tmp_path, files)

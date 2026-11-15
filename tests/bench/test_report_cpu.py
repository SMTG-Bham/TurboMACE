"""bench/report.py: the CPU engine tables come from cpu_gate reports, and the A100 output does not change with them."""

import json
import os

from bench import report


def _gate_report(times):
    """A minimal bench.suite report as bench/cpu_gate.py writes it: {(precision, atoms, threads): seconds}."""
    results = []
    for (prec, atoms, thr), s in times.items():
        results.append({"status": "success", "atoms": atoms,
                        "case": {"name": f"real-{atoms}-t{thr}-{prec}", "precision": prec, "threads": thr},
                        "timing": {"median_seconds": s, "round_spread_fraction": 0.05 if atoms == 40 else 0.01}})
    results.append({"status": "failure", "atoms": 7, "case": {"name": "broken", "precision": "fp64", "threads": 1}})
    return {"results": results}


def _write_set(tmp_path):
    v4 = {("fp64", 40, 16): 0.004, ("fp32", 40, 16): 0.002, ("fp64", 1080, 16): 0.080, ("fp32", 1080, 16): 0.044}
    base = {k: 1.5 * s for k, s in v4.items()}
    ref = {k: 1.25 * s for k, s in v4.items()}
    for run, times in (("v4", v4), ("base", base)):
        os.makedirs(tmp_path / run)
        (tmp_path / run / "base.json").write_text(json.dumps(_gate_report(times)))
    (tmp_path / "ref.json").write_text(json.dumps(_gate_report(ref)))
    manifest = {
        "title": "test", "date": "2026-11-15", "commit": "0123456789abcdef", "jobs": "job 1 on node n1",
        "hardware": "a CPU", "cpu_short": "Test", "model": "a model", "scope": "graph scope", "method": "m.",
        "software": "s", "runs": {"v4": {}, "base": {}}, "table_run": "v4",
        "modules": [["v4", "v4"], ["base", "base"]], "noisy_spread": 0.03,
        "reference": {"report": os.path.relpath(tmp_path / "ref.json", report.ROOT), "label": "the old set",
                      "short": "the old set"}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))


def test_cpu_tables_from_gate_reports(tmp_path):
    _write_set(tmp_path)
    page, cpu = report.generate_cpu(str(tmp_path))
    assert "| 1080 | 16 | 80.0 | 13.5k | 44.0 | 24.5k | 0.55 |" in page
    assert "| 40 | 16 | 4.00* | 10k | 2.00* | 20k | 0.50 |" in page  # spread above 3%: marked
    assert "| fp64 | 1080 | 16 | 80.0 | 1.50 |" in page  # base / v4
    assert "| fp32 | 1080 | 16 | 55.0 | 44.0 | -20.0% | 1.25× |" in page  # against the reference report
    assert "fp32 takes 0.50-0.55 of the fp64 time" in page
    assert "**`base` against `v4`, fp64:** 1.50 times the time." in page
    assert "**Against the old set, fp32:** 1.25× as fast." in page
    block = report.readme_cpu(cpu)
    assert "| 1080 | 80.0 / 44.0 | 13.5k / 24.5k |" in block and "| 40 |" not in block


def test_cpu_block_leaves_the_a100_readme_text_unchanged(tmp_path):
    _write_set(tmp_path)
    _, data = report.generate(report.DEFAULT_SET)
    _, cpu = report.generate_cpu(str(tmp_path))
    a100 = report.readme_block(data)
    both = report.readme_block(data, cpu)
    assert both.startswith(a100) and both[len(a100):] == report.readme_cpu(cpu)

"""bench/report.py: the CPU tables come from archived cpu_gate reports and comparison rows, and the A100 output does
not change with them."""

import json
import os

from bench import report


def _gate_report(times, first=None):
    """A minimal bench.suite report as bench/cpu_gate.py writes it: {(precision, atoms, threads): seconds}."""
    results = []
    for (prec, atoms, thr), s in times.items():
        results.append({"status": "success", "atoms": atoms,
                        "case": {"name": f"real-{atoms}-t{thr}-{prec}", "precision": prec, "threads": thr},
                        "timing": {"median_seconds": s, "round_spread_fraction": 0.05 if atoms == 40 else 0.01,
                                   "first_call_seconds": (first or {}).get((prec, atoms, thr))}})
    results.append({"status": "failure", "atoms": 7, "case": {"name": "broken", "precision": "fp64", "threads": 1}})
    return {"results": results}


V4 = {("fp64", 40, 16): 0.004, ("fp32", 40, 16): 0.002, ("fp64", 1080, 16): 0.080, ("fp32", 1080, 16): 0.044,
      ("fp64", 40, 1): 0.032, ("fp32", 40, 1): 0.020, ("fp64", 1080, 1): 0.9, ("fp32", 1080, 1): 0.5}


def _write_set(path, name, factor=1.0, reference=True):
    os.makedirs(path)
    v4 = {k: factor * s for k, s in V4.items()}
    first = {("fp64", 40, 1): 5.9, ("fp32", 40, 1): 5.0, ("fp64", 40, 16): 0.45, ("fp32", 40, 16): 0.40}
    runs = {"v4": (v4, first), "base": ({k: 1.5 * s for k, s in v4.items()}, None),
            "exact": ({k: 1.8 * s for k, s in v4.items() if k[1] == 1080}, None)}
    for run, (times, f) in runs.items():
        os.makedirs(path / run)
        (path / run / "base.json").write_text(json.dumps(_gate_report(times, f)))
    manifest = {
        "date": "2026-11-15", "commit": "0123456789abcdef", "jobs": "job 1 on node n1", "hardware": "a CPU",
        "cpu_name": name, "cpu_short": name, "method": "m.", "software": "s",
        "runs": {"v4": {}, "base": {}, "exact": {}}, "table_run": "v4", "exact_run": "exact",
        "modules": [["v4", "v4"], ["base", "base"]], "noisy_spread": 0.03}
    if reference:
        (path / "ref.json").write_text(json.dumps(_gate_report({k: 1.25 * s for k, s in v4.items()})))
        manifest["reference"] = {"report": os.path.relpath(path / "ref.json", report.ROOT), "label": "the old set",
                                 "short": "the old set"}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return str(path)


def test_cpu_tables_from_gate_reports(tmp_path):
    a = _write_set(tmp_path / "a", "CPU A")
    b = _write_set(tmp_path / "b", "CPU B", factor=0.5, reference=False)
    page, sets = report.generate_cpu([a, b])
    assert "| 1080 | 16 | 80.0 | 13.5k | 44.0 | 24.5k | 0.55 |" in page
    assert "| 40 | 16 | 4.00* | 10k | 2.00* | 20k | 0.50 |" in page  # spread above 3%: marked
    assert "| CPU A | `v4` | 80.0 / 44.0 | 900 / 500 |" in page and "| CPU B | `v4` | 40.0 / 22.0 | 450 / 250 |" in page
    assert "| fp64 | 1080 | 16 | 1.50 | 1.50 |" in page  # base / v4 on both CPUs
    assert "| CPU A | 5.90 / 5.00 | 0.45 / 0.40 |" in page  # first call
    assert "| fp64 | 1080 | 16 | 80.0 | 144 | 1.80 |" in page  # exact against spline
    assert "| fp32 | 1080 | 16 | 55.0 | 44.0 | -20.0% | 1.25× |" in page  # against the reference report
    assert "**CPU A, `base` against `v4`, fp64:** 1.50 times the time." in page
    assert "**CPU A, against the old set, fp32:** 1.25× as fast." in page
    block = report.readme_cpu(sets)
    assert "1,080 atoms" in block and "22.0-44.0 ms in fp32 and 40.0-80.0 ms in fp64 (CPU A, CPU B)" in block


def test_codes_table_from_rows(tmp_path):
    rows = []
    for rnd, jitter in ((1, 1.0), (2, 1.02), (3, 0.99)):
        for pkg, t in (("tm", 10.0), ("sxc", 12.0), ("sxs", 11.0), ("mt", 500.0)):
            rows.append({"pkg": pkg, "scope": "ase", "precision": "fp64", "atoms": 320, "threads": 16, "tag": f"r{rnd}",
                         "median_ms": t * jitter})
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "fid.json").write_text(json.dumps([{"pkg": "sxc", "scope": "ase", "precision": "fp64", "atoms": 320,
                                                    "dE_atom": 1e-9, "dF_max": 1e-8, "dS_max": 1e-9, "ok": True}]))
    (tmp_path / "manifest.json").write_text(json.dumps({
        "rows": "rows.jsonl", "fidelity": "fid.json", "hardware": "hw", "model": "m", "settings": "s", "versions": "v",
        "commit": "0123456789", "date": "d", "job": 1}))
    page = report.generate_codes(str(tmp_path))
    assert "| 320 | fp64 | **10.0** | 12.0 ms (1.20×) | 11.0 ms (1.10×) | 500 ms (50.00×) |" in page
    assert "every package and size passed the fidelity check" in page and "at most 3%" in page


def test_cpu_block_leaves_the_a100_readme_text_unchanged(tmp_path):
    _, data = report.generate(report.DEFAULT_SET)
    _, sets = report.generate_cpu([_write_set(tmp_path / "a", "CPU A")])
    a100 = report.readme_block(data)
    both = report.readme_block(data, sets)
    assert both.startswith(a100) and both[len(a100):] == report.readme_cpu(sets)


def test_absent_sets_leave_no_old_figures(tmp_path):
    a = _write_set(tmp_path / "a", "CPU A")
    page, sets = report.generate_cpu([a, str(tmp_path / "sapphire-rapids-cpu-controlled-2026-11-15")])
    assert len(sets) == 1 and "Not yet measured on this engine: Xeon Platinum 8480CL (Sapphire Rapids)" in page
    assert "being measured" in report.generate_codes(str(tmp_path / "absent"))
    page, data = report.generate(report.DEFAULT_SET, str(tmp_path / "absent"))
    assert "Xeon 8480CL, 16 threads" not in page and "Xeon 8480CL |" not in page
    assert "The CPU rows (Xeon 8480CL) of these tables are being measured" in page


def test_dispersion_table_from_rows(tmp_path):
    rows = [{"round": r, "threads": 16, "atoms": 40, "mace_cpu_ms": 3.0 + r, "d3_ms": 5.0, "d3_atm_ms": 60.0,
             "d4_ms": 66.0, "d4_noatm_ms": 4.5} for r in (0, 1, 2)]
    os.makedirs(tmp_path / "dispersion")
    (tmp_path / "dispersion" / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"dispersion": {"rows": "dispersion/rows.jsonl", "caption": "c."}}))
    page = report.generate_dispersion(str(tmp_path))
    assert "| 40 | 16 | 4.00 | 5.00 | 60.0 | 4.50 | 66.0 |" in page
    assert "being measured" in report.generate_dispersion(str(tmp_path / "absent"))

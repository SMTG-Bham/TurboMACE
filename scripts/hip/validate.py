#!/usr/bin/env python3
"""Run AMD acceptance checks, failing if the extension or a GPU is missing."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from xml.etree import ElementTree


def qualification_results(path: Path, pytest_status: int) -> dict:
    """Read pytest's JUnit results. Every variant in both radial modes must pass in both precisions."""
    counts = dict(passed=0, skipped=0, failure=0, error=0)
    required = {f"test_all_variants_against_cpu_and_oracle[{radial}-{precision}]": "missing"
                for precision in ("fp64", "fp32") for radial in ("exact", "spline")}
    try:
        report = ElementTree.parse(path)
    except (OSError, ElementTree.ParseError) as exc:
        return {"report_error": f"Could not read pytest JUnit report: {exc}", "exit_code": pytest_status or 1}
    for case in report.iter("testcase"):
        outcome = next((tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed")
        counts[outcome] += 1
        if (case.get("classname", "").split(".")[-1] == "test_hip_inference"
                and case.get("name") in required):
            required[case.get("name")] = outcome
    complete = all(outcome == "passed" for outcome in required.values())
    return {"counts": counts, "required_cases": required, "exit_code": pytest_status or int(not complete)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/hip-validation"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace import _hip
    if not _hip.has_inference or not callable(getattr(_hip, "HipEngine", None)):
        raise RuntimeError("rebuild TurboMACE with HIP inference enabled")
    if _hip.device_count() < 1:
        raise RuntimeError("no AMD device is visible; run inside a GPU allocation")
    # These are the export API and independent numerical oracle, not an inference
    # fallback. Require them up front instead of accepting a skipped test matrix.
    for module in ("pytest", "torch", "mace.modules", "e3nn", "ase"):
        importlib.import_module(module)
    args.output.mkdir(parents=True, exist_ok=True)
    record = {
        "started": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "build": _hip.build_info(), "runtime_version": _hip.runtime_version(),
        "devices": [_hip.device_info(i) for i in range(_hip.device_count())],
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
    }
    print(json.dumps(record, indent=2), flush=True)
    junit = args.output / "pytest.xml"
    junit.write_text("")  # A failed or interrupted pytest invocation must never reuse a previous report.
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "tests/backends/hip", "-m", "hip",
               f"--junitxml={junit}"]
    record["command"] = command
    report = args.output / "environment.json"
    report.write_text(json.dumps(record, indent=2) + "\n")
    log = args.output / "pytest.log"
    print(f"Running AMD acceptance; output: {log}", flush=True)
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        status = process.wait()
    record["pytest_exit_code"] = status
    record.update(qualification_results(junit, status))
    if "report_error" in record:
        print(record["report_error"], file=sys.stderr)
    for case, outcome in record.get("required_cases", {}).items():
        if outcome != "passed":
            print(f"Required HIP qualification {outcome}: {case}", file=sys.stderr)
    record["finished"] = datetime.now(timezone.utc).isoformat()
    report.write_text(json.dumps(record, indent=2) + "\n")
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

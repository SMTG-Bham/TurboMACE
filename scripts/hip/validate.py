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
    parser.add_argument("--expected-gfx", help="require this architecture and any colon-separated features "
                        "on logical device 0 (e.g. gfx90a:xnack-)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace._hip_backend import load_backend

    hip = load_backend()  # share ROCm PyTorch's runtime before the native device query (#457)
    count = hip.device_count()
    if count < 1:
        raise RuntimeError("no AMD device is visible; run inside a GPU allocation")
    args.output.mkdir(parents=True, exist_ok=True)
    devices = [hip.device_info(i) for i in range(count)]
    # The four required inference tests load device="hip", i.e. logical index zero.
    qualification_device = devices[0]
    record = {
        "started": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "build": hip.build_info(), "runtime_version": hip.runtime_version(),
        "devices": devices, "qualification_device": qualification_device, "expected_gfx": args.expected_gfx,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
    }
    report = args.output / "environment.json"
    if args.expected_gfx is not None:
        actual = qualification_device["architecture"]
        architecture, *features = actual.split(":")
        expected, *required_features = args.expected_gfx.split(":")
        if architecture != expected or not set(required_features).issubset(features):
            error = f"Expected {args.expected_gfx}, but the required inference tests use logical HIP device 0 ({actual})"
            record.update(report_error=error, exit_code=1, finished=datetime.now(timezone.utc).isoformat())
            report.write_text(json.dumps(record, indent=2) + "\n")
            print(error, file=sys.stderr)
            return 1
    # Require the export API and numerical oracle before accepting a pytest result.
    for module in ("pytest", "torch", "mace.modules", "e3nn", "ase"):
        importlib.import_module(module)
    print(json.dumps(record, indent=2), flush=True)
    junit = args.output / "pytest.xml"
    junit.write_text("")  # A failed or interrupted pytest invocation must never reuse a previous report.
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "tests/backends/hip", "-m", "hip",
               f"--junitxml={junit}"]
    record["command"] = command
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

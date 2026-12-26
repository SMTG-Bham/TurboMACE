#!/usr/bin/env python3
"""Run AMD acceptance checks, failing if the extension or a GPU is missing."""
from __future__ import annotations

import argparse
import fcntl
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from xml.etree import ElementTree


def qualification_results(path: Path, pytest_status: int, *, polar=False, dispersion=False) -> dict:
    """Read pytest's JUnit results. Every variant in both radial modes must pass in both precisions."""
    counts = dict(passed=0, skipped=0, failure=0, error=0)
    modules = {}
    for precision in ("fp64", "fp32"):
        for radial in ("exact", "spline"):
            modules[f"test_all_variants_against_cpu_and_oracle[{radial}-{precision}]"] = "test_hip_inference"
            modules[f"test_subgroup_workspace_lifetime[{radial}-{precision}]"] = "test_hip_runtime"
    if dispersion:
        for precision in ("fp32", "fp64"):
            for model in ("d3", "d4"):
                modules[f"test_combined_model_on_amd[{precision}-{model}]"] = "test_hip_dispersion"
        for model, suffix in (("d3", "P1"), ("d4", "Q2")):
            name = f"test_native_and_resident_match_pinned_dispersion_oracles[hip-{model}-periodic-skewed_triclinic-{suffix}]"
            modules[name] = "test_dispersion_cuda"
            modules[f"test_resident_stage_report[{model}]"] = "test_hip_dispersion_bench"
        modules["test_d4_minres_charge_update_and_resident_parity[hip]"] = "test_dispersion_cuda"
    if polar:
        for kind in ("synthetic", "trained"):
            for precision in ("fp64", "fp32"):
                modules[f"test_hip_polar[{kind}-{precision}]"] = "test_hip_polar"
    required = dict.fromkeys(modules, "missing")
    skips = []
    try:
        report = ElementTree.parse(path)
    except (OSError, ElementTree.ParseError) as exc:
        return {"report_error": f"Could not read pytest JUnit report: {exc}", "exit_code": pytest_status or 1}
    for case in report.iter("testcase"):
        outcome = next((tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed")
        counts[outcome] += 1
        name = case.get("name")
        if outcome == "skipped":
            skip = case.find("skipped")
            reason = (skip.get("message") or skip.text or "").strip()
            skips.append({"module": case.get("classname"), "case": name, "reason": reason})
        if name in required and case.get("classname", "").split(".")[-1] == modules[name]:
            required[name] = outcome if required[name] == "missing" else "duplicate"
    complete = (all(outcome == "passed" for outcome in required.values())
                and not counts["failure"] and not counts["error"] and all(s["reason"] for s in skips))
    return {"counts": counts, "required_cases": required, "skipped_cases": skips,
            "exit_code": pytest_status or int(not complete)}


def write_record(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def qualify(args, record, report, lock):
    record["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    record["git_status"] = subprocess.check_output(["git", "status", "--short"], text=True)
    from turbomace._hip_backend import load_backend

    hip = load_backend()  # share ROCm PyTorch's runtime before the native device query
    record["build"] = hip.build_info()
    image = Path(hip.__file__) if getattr(hip, "__file__", None) else None
    if image is not None:
        record["extension"] = {"file": image.name, "sha256": digest(image)}
    record["runtime_version"] = hip.runtime_version()
    devices = record["devices"] = []
    for index in range(hip.device_count()):
        devices.append(hip.device_info(index))
        if index == 0:
            record["qualification_device"] = devices[0]
    if not devices:
        raise RuntimeError("no AMD device is visible; run inside a GPU allocation")
    qualification_device = devices[0]  # The required inference tests load device="hip".
    if args.expected_gfx is not None:
        actual = qualification_device["architecture"]
        architecture, *features = actual.split(":")
        expected, *required_features = args.expected_gfx.split(":")
        if architecture != expected or not set(required_features).issubset(features):
            raise RuntimeError(f"Expected {args.expected_gfx}, but the required inference tests use "
                               f"logical HIP device 0 ({actual})")
    if args.expected_wave_size is not None and qualification_device.get("wave_size") != args.expected_wave_size:
        raise RuntimeError(f"Expected wave size {args.expected_wave_size}, but logical HIP device 0 reports "
                           f"{qualification_device.get('wave_size')}")
    # A visible device need not have a compatible image in this wheel.
    hip.check_device(0)
    record["kernel_image_resolved"] = True
    # Require the export API and numerical oracle before accepting a pytest result.
    for module in ("pytest", "torch", "mace.modules", "e3nn", "ase"):
        importlib.import_module(module)
    env = os.environ.copy()
    if args.polar_model:
        path = args.polar_model.resolve(strict=True)
        env["TM_HIP_POLAR_MODEL"] = str(path)
        record["polar_model"] = {"file": path.name, "sha256": digest(path)}
        record["polar_radial"] = "exact"
    print(json.dumps(record, indent=2), flush=True)
    junit = args.output / "pytest.xml"
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "tests/backends/hip", "-m", "hip",
               f"--junitxml={junit}"]
    dispersion = record["build"].get("has_experimental_dispersion", False)
    if dispersion:
        command.extend(["tests/dispersion/test_dispersion_cuda.py", "tests/bench/test_hip_dispersion_bench.py"])
    record["command"] = command
    write_record(report, record)
    log = args.output / "pytest.log"
    print(f"Running AMD acceptance; output: {log}", flush=True)
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   pass_fds=(lock.fileno(),), env=env)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        status = process.wait()
    record["pytest_exit_code"] = status
    record.update(qualification_results(junit, status, polar=bool(args.polar_model), dispersion=dispersion))
    if image is not None and digest(image) != record["extension"]["sha256"]:
        raise ValueError("HIP extension changed during qualification")
    if args.polar_model and digest(path) != record["polar_model"]["sha256"]:
        raise ValueError("POLAR model changed during qualification")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/hip-validation"))
    parser.add_argument("--expected-gfx", help="require this architecture and any colon-separated features "
                        "on logical device 0 (e.g. gfx90a:xnack-)")
    parser.add_argument("--expected-wave-size", type=int, choices=(32, 64),
                        help="require this wave size on logical HIP device 0")
    parser.add_argument("--polar-model", type=Path, default=os.environ.get("TM_HIP_POLAR_MODEL"),
                        help="require MACE-POLAR synthetic and trained cases with this .tmace file")
    args = parser.parse_args()
    if args.polar_model:
        args.polar_model = args.polar_model.absolute()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "environment.json"
    with (args.output / ".validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"AMD qualification already running in {args.output}", file=sys.stderr)
            return 1
        record = dict(status="running", started=datetime.now(timezone.utc).isoformat(), expected_gfx=args.expected_gfx,
                      expected_wave_size=args.expected_wave_size, python=sys.version, platform=platform.platform())
        write_record(report, record)
        try:
            for filename in ("pytest.xml", "pytest.log"):
                (args.output / filename).unlink(missing_ok=True)
            qualify(args, record, report, lock)
        except (Exception, KeyboardInterrupt) as exc:
            record.update(report_error=f"{type(exc).__name__}: {exc}",
                          exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1)
        record.update(status="passed" if record["exit_code"] == 0 else "failed",
                      finished=datetime.now(timezone.utc).isoformat())
        write_record(report, record)
    if "report_error" in record:
        print(record["report_error"], file=sys.stderr)
    for case, outcome in record.get("required_cases", {}).items():
        if outcome != "passed":
            print(f"Required HIP qualification {outcome}: {case}", file=sys.stderr)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

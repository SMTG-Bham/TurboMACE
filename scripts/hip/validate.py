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
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "tests/backends/hip", "-m", "hip"]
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
    record["exit_code"] = status
    record["finished"] = datetime.now(timezone.utc).isoformat()
    report.write_text(json.dumps(record, indent=2) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Capture exact Conda packages and pip-only requirements for this active environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


def capture(*args):
    return subprocess.check_output(args, text=True)


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CONDA_PREFIX") or Path(os.environ["CONDA_PREFIX"]).resolve() != Path(sys.prefix).resolve():
        parser.error("run with Python from the active Conda environment")
    args.output.mkdir(parents=True, exist_ok=True)
    conda = os.environ.get("CONDA_EXE", "conda")
    explicit = capture(conda, "list", "--prefix", sys.prefix, "--explicit", "--md5")
    packages = json.loads(capture(conda, "list", "--prefix", sys.prefix, "--json"))
    freeze = capture(sys.executable, "-m", "pip", "freeze", "--exclude-editable")
    pip_names = {canonical(p["name"]) for p in packages if p.get("channel") == "pypi"}
    pip_lines = [line for line in freeze.splitlines()
                 if canonical(re.split(r"==| @ ", line)[0]) in pip_names]
    # Local Torch versions (+cpu, +cu126, +rocm6.4) need their wheel index.
    torch_line = next((line for line in pip_lines if line.startswith("torch==")), "")
    flavor = re.search(r"\+(cpu|cu\d+|rocm[\d.]+)$", torch_line)
    index = f"--extra-index-url https://download.pytorch.org/whl/{flavor[1]}\n" if flavor else ""
    (args.output / "conda-explicit.txt").write_text(explicit)
    (args.output / "requirements.txt").write_text(index + "\n".join(sorted(pip_lines)) + "\n")
    (args.output / "pip-freeze.txt").write_text(freeze)
    (args.output / "metadata.json").write_text(json.dumps({
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "conda": capture(conda, "--version").strip(),
        "note": "Conda URLs include MD5; pip requirements pin versions, not wheel hashes. Editable checkout excluded.",
    }, indent=2) + "\n")
    print(f"Environment snapshot saved to {args.output}")


if __name__ == "__main__":
    main()

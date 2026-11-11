from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
task_root = root.parent
report = root / "build/hip-validation/15888420-main-2cf975b"
report.mkdir(parents=True, exist_ok=True)
expected_head = "2cf975bc18d08abb5593fbf14f6d00afba090704"
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert head == expected_head, head
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()

import torch
from bench import hip, suite
from turbomace import _core, _hip, load
from turbomace._testing import make_model

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

nonlinear = task_root / "models/synthetic-nonlinear-seed0-2cf975b.model"
if not nonlinear.exists():
    model = make_model(seed=0, block="RealAgnosticResidualNonLinearInteractionBlock",
                       first_block="RealAgnosticResidualNonLinearInteractionBlock")
    with nonlinear.open("xb") as stream:
        torch.save(model, stream)

config = hip.make_config(variants=("residual", "att"), repeats=(1, 2, 4),
                         scopes=("graph", "e2e", "ase"), warmup=3, samples=7, iterations=5)
config["name"] = "hip-mi210-controlled-main-2cf975b"
for precision in ("fp64", "fp32"):
    for radial in ("spline", "exact"):
        for batch in (8, 128):
            config["cases"].append({
                "name": f"residual-{precision}-{radial}-e2e-r2-b{batch}",
                "precision": precision, "radial": radial, "scope": "e2e", "batch": batch,
                "model": {"kind": "synthetic", "variant": "residual", "seed": 0},
                "structure": {"kind": "bulk", "repeat": 2, "seed": 1},
            })
for precision in ("fp64", "fp32"):
    for radial in ("spline", "exact"):
        for scope in ("graph", "e2e", "ase"):
            for repeat in (1, 2, 4):
                config["cases"].append({
                    "name": f"nonlinear-{precision}-{radial}-{scope}-r{repeat}",
                    "precision": precision, "radial": radial, "scope": scope,
                    "spline_tol": 1e-10,
                    "model": {"kind": "checkpoint", "path": str(nonlinear)},
                    "structure": {"kind": "bulk", "repeat": repeat, "seed": 1},
                })
path = report / "baseline-config.json"
path.write_text(json.dumps(config, indent=2) + "\n")
expanded = suite.load_config(path)
assert len(expanded["cases"]) == 116

provenance = {
    "head": head,
    "tree": subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip(),
    "source_clean": True,
    "extensions": {name: {"path": mod.__file__, "sha256": sha256(mod.__file__)}
                   for name, mod in (("_core", _core), ("_hip", _hip))},
    "dependencies": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "mace-torch", "e3nn", "ase", "nanobind")},
    "hip_build": _hip.build_info(),
    "hip_runtime": _hip.runtime_version(),
    "devices": [_hip.device_info(i) for i in range(_hip.device_count())],
    "visible_devices": {name: os.getenv(name) for name in
                        ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
    "nonlinear_checkpoint": {"path": str(nonlinear), "sha256": sha256(nonlinear),
                             "source": "TurboMACE public synthetic fixture factory; seed0; main2cf975b"},
    "config_sha256": sha256(path),
}
(report / "baseline-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(json.dumps(provenance, indent=2), flush=True)

# Check each spline model/precision/size before timing. This rejects an exact
# radial fallback independently of the benchmark's accuracy/repeat checks.
preflight = []
for case in expanded["cases"]:
    if case["scope"] != "graph" or case["radial"] != "spline":
        continue
    program, _, _ = suite._model(case)
    atoms = suite._structures(case, program.meta["atomic_numbers"])
    model = load(program, device=case["device"], radial="spline",
                 precision=case["precision"], spline_tol=case["spline_tol"])
    model.compute(atoms)
    assert not any("falling back to the exact radial MLP" in msg for msg in model.notices), model.notices
    record = {"name": case["name"], "notices": model.notices, "spline_error": model.spline_error,
              "memory": model.engine.memory_report()}
    preflight.append(record)
    print("PREFLIGHT", case["name"], model.spline_error, model.notices, flush=True)
    del model
(report / "spline-preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
print("BASELINE_PREPARED", path, flush=True)

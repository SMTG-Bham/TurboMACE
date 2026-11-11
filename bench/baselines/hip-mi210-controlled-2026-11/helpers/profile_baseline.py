from pathlib import Path
import json
import os
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
assert os.environ.get("TM_PROFILE") == "1"
import torch
from bench import suite
from turbomace import load
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
report = root / "build/hip-validation/15888420-main-2cf975b"
config = suite.load_config(report / "baseline-config.json")
profiles = []
for case in config["cases"]:
    if case["scope"] != "graph" or case["structure"]["repeat"] != 4:
        continue
    print("PROFILE_CASE_BEGIN", case["name"], flush=True)
    program, oracle, source = suite._model(case)
    model = load(program, device=case["device"], radial=case["radial"],
                 precision=case["precision"], spline_tol=case["spline_tol"])
    atoms = suite._structures(case, program.meta["atomic_numbers"])
    graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
    graph.version = 1
    for iteration in range(33):
        print("PROFILE_ITERATION", "warmup" if iteration < 3 else "measured", iteration, flush=True)
        model.compute_graph(graph)
    profiles.append({"name": case["name"], "program_sha256": suite._program_hash(program),
                     "model_source": source, "warmup_calls": 3, "measured_calls": 30,
                     "notices": model.notices, "memory": model.engine.memory_report()})
    print("PROFILE_CASE_END", case["name"], flush=True)
    del model, program, oracle
(report / "profile-index.json").write_text(json.dumps(profiles, indent=2) + "\n")
assert len(profiles) == 12
print("PROFILING_COMPLETE", len(profiles), flush=True)

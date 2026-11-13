"""One fresh-process MACE-POLAR-1-S CPU full-call measurement for #333.

Set OMP/MKL/OpenBLAS thread counts and affinity before starting Python. Use the same
export and this worker with each build; TM_BENCH_ENGINE_ROOT identifies its checkout.
Example: python -m bench.polar_cpu --model polar.tmace --precision fp32 --case water_field --output water.json
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.suite import _EnvironmentWatch, _source_metadata, timing_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--case", choices=("NaCl16", "NaCl128", "ethanol_ion", "water_field"), required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--iterations", type=int, default=3)
    a = p.parse_args()

    import numpy as np
    from ase.build import bulk, molecule
    from turbomace import _isa, load

    if a.case.startswith("NaCl"):
        repeat = 2 if a.case == "NaCl16" else 4
        atoms = bulk("NaCl", "rocksalt", a=5.64) * (repeat, repeat, repeat)
        atoms.rattle(0.05, seed=1)
    elif a.case == "ethanol_ion":
        atoms = molecule("CH3CH2OH")
        atoms.rattle(0.05, seed=2)
        atoms.info.update(charge=1, spin=2)
    else:
        atoms = molecule("H2O")
        atoms.info["external_field"] = [0.0, 0.0, 0.05]
    tm = load(a.model, precision=a.precision, radial="exact")
    assert _isa.cpu.num_threads() == a.threads
    for _ in range(a.warmup):
        expected = tm.compute(atoms)
    watch = _EnvironmentWatch({"device": "cpu", "threads": a.threads})
    samples = []
    for _ in range(a.samples):
        start = time.perf_counter_ns()
        for _ in range(a.iterations):
            result = tm.compute(atoms)
        samples.append((time.perf_counter_ns() - start) * 1e-9 / a.iterations)
    environment = watch.finish()
    for key in ("energy", "forces", "stress"):
        assert np.isfinite(result[key]).all()
        assert np.array_equal(result[key], expected[key]), key
    # Separate scopes: process high-water RSS, then retained operator buffers; profiles are
    # collected afterwards and never enter the timed samples or the RSS measurement.
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    workspace = tm.engine.memory_report()
    affinity = {tid: sorted(os.sched_getaffinity(int(tid))) for tid in os.listdir("/proc/self/task")}
    tm.engine.reset_profile()
    tm.engine.set_profiling(True)
    for _ in range(3):
        tm.compute(atoms)
    profile = tm.engine.profile()
    tm.engine.set_profiling(False)
    report = dict(case=a.case, precision=a.precision, atoms=len(atoms), threads=a.threads,
                  warmup=a.warmup, samples=a.samples, iterations=a.iterations,
                  timing=timing_stats(samples, len(atoms), 1), environment=environment,
                  thread_affinity=affinity, isa=_isa.name, peak_rss_kib=peak_rss_kib,
                  workspace=workspace, profile=profile, source=_source_metadata(),
                  model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                  extension_sha256=hashlib.sha256(Path(_isa.cpu.__file__).read_bytes()).hexdigest(),
                  switches={k: os.environ.get(k) for k in
                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "OMP_PROC_BIND", "OMP_PLACES", "KMP_AFFINITY", "TM_POLAR_PACK", "TM_ACT_SIMD")})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(a.case, a.precision, f"{report['timing']['median_seconds'] * 1e3:.3f} ms", environment)


if __name__ == "__main__":
    main()

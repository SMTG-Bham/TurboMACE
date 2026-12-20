"""Compare the old 512 MiB Metal policy and automatic budgets on MACE-MPA-0 medium."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from bench import suite

ELEMENTS = (8, 12, 13, 14, 20, 22, 26, 28, 23, 24, 25, 27, 3, 4, 5,
            6, 7, 11, 15, 16, 19, 21, 29, 30, 31, 32, 38, 39, 40, 41)
GROWTH = ((3, 8), (8, 12), (12, 30))
CUBIC = 512 << 20


def _fixture(n):
    import numpy as np
    from ase.build import bulk

    atoms = bulk("Al", "fcc", a=4.1, cubic=True) * (8, 8, 6)
    atoms.numbers = np.random.default_rng(968).permutation(np.resize(ELEMENTS[:n], len(atoms)))
    atoms.rattle(stdev=0.02, seed=968)
    return atoms


def _measure(call):
    """Sample just this call. A lifetime high water mark may belong to an earlier transition."""
    before = suite._footprint_bytes()
    if before is None:
        raise RuntimeError("macOS physical footprint unavailable")
    peak = before
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.002):
            peak = max(peak, suite._footprint_bytes() or 0)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        start = time.perf_counter()
        result = call()
        elapsed = time.perf_counter() - start
        after = suite._footprint_bytes()
    finally:
        stop.set()
        sampler.join()
    if after is None:
        raise RuntimeError("macOS physical footprint unavailable")
    return result, dict(seconds=elapsed, before_bytes=before, sampled_peak_bytes=max(peak, after),
                        after_bytes=after, lifetime_peak_bytes=suite._peak_footprint_bytes())


def _memory(tm):
    return {key: value for key, value in tm.engine.memory_report().items()
            if key.startswith("radial ") or key in ("spline_tables", "spline_tables_peak", "op_workspaces")}


def _mode(memory):
    modes = [key.split()[-1] for key in memory if key.startswith("radial ")]
    if len(modes) != 1:
        raise ValueError("expected the MACE-MPA-0 medium export with one radial operator")
    return modes[0]


def _cases(initial, final, threads, samples, md_steps):
    case = dict(name=f"metal-{initial}-{final}", device="metal", precision="fp32", outputs="efs",
                radial="spline", elements=ELEMENTS[:final], initial=initial, threads=threads, samples=samples)
    yield case
    if not initial:
        yield dict(case, name=f"metal-md-{final}", steps=md_steps, timestep_fs=0.05, temperature_K=300)


def _worker(model, initial, final, budget, threads, samples, md_steps):
    import torch
    from turbomace import _core, load
    from turbomace.md import MD, NVE

    if not _core.has_metal or not _core.metal_devices():
        raise SystemExit("metal-splines needs a Metal build and an accessible Apple GPU")
    runtime = suite._runtime_metadata(torch, _core, "metal")
    runtime["gpu"]["total_memory_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    at = _fixture(final)
    provenance = dict(program_sha256=suite._file_hash(model), model_source={"kind": "tmace", "path": model},
                      fixture_sha256=suite._array_hash(dict(numbers=at.numbers, positions=at.positions,
                                                            cell=at.cell.array)), runtime=runtime)
    cases = _cases(initial, final, threads, samples, md_steps)
    case = next(cases)
    kwargs = dict(device="metal", precision="fp32", spline_mem_budget=budget)
    tm = load(model, **kwargs)
    transitions = []
    previous = 0
    for n in ([initial, final] if initial else [final]):
        frame = at if n == final else _fixture(n)
        actual, measurement = _measure(lambda: tm.compute([frame]))
        memory = _memory(tm)
        if memory["spline_tables_peak"] != previous + memory["spline_tables"]:
            raise RuntimeError("unexpected overlap for a single radial operator")
        transitions.append(dict(elements=n, memory=memory, **measurement))
        previous = memory["spline_tables"]
    mode = _mode(memory)
    tm.engine.release_workspace()
    released = _memory(tm)
    if released["spline_tables"] != previous or released["op_workspaces"]:
        raise RuntimeError("release_workspace changed coefficients or retained scratch buffers")
    for _ in range(3):
        tm.compute([at])
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        tm.compute([at])
        times.append(time.perf_counter() - start)
    row = dict(case=case, case_id=suite.case_id(case), provenance=provenance, status="success",
               timing=suite.timing_stats(times, len(at), 1), transitions=transitions, released=released,
               mode=mode, cubic_budget=CUBIC, quintic_budget=tm.spline_mem_budget)
    rows = [row]
    if not initial:
        md_case = next(cases)
        md = MD(tm, ensemble=NVE(), timestep=md_case["timestep_fs"], seed=968)
        result, measurement = _measure(lambda: md.run(at.copy(), steps=md_steps, temperature=md_case["temperature_K"]))
        if result.failed or result.steps != md_steps:
            raise RuntimeError(f"MD stopped at step {result.steps} of {md_steps}")
        rows.append(dict(row, case=md_case, case_id=suite.case_id(md_case), md=measurement,
                         timing=suite.timing_stats([measurement["seconds"] / md_steps], len(at), 1)))
        del md
    del tm

    # Keep reference engines out of all timing and footprint windows.
    if mode != "exact":
        os.environ["TM_METAL_QUINTIC"] = "1" if mode == "quintic" else "0"
    forced = load(model, radial="exact" if mode == "exact" else "spline", **kwargs)
    check = suite._accuracy(actual, forced.compute([at]), [at], case, "forced Metal " + mode)
    if _mode(_memory(forced)) != mode:
        raise RuntimeError("forced path differs from measured path")
    del forced
    ref = load(model, device="cpu", precision="fp64", radial="exact").compute([at])
    accuracy = suite._accuracy(actual, ref, [at], case, "CPU fp64 exact")
    accuracy["forced_path"] = check
    accuracy["passed"] &= check["passed"]
    for result_row in rows:
        result_row["accuracy"] = accuracy
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="MACE-MPA-0 medium .tmace")
    parser.add_argument("--output", type=Path, default=Path("bench/results/metal-splines"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--md-steps", type=int, default=1000)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        suite._write_json(args.worker, _worker(str(args.model.resolve()), **json.load(sys.stdin)))
        return
    if not args.model.is_file() or min(args.threads, args.samples, args.md_steps) < 1:
        parser.error("supply an existing model and positive thread, sample and MD step counts")
    env = suite.worker_env(vars(args))
    for key in ("TM_METAL_QUINTIC", "TM_PROFILE"):
        env.pop(key, None)
    metadata = suite._source_metadata()
    metadata["runner_sha256"] = suite._digest([metadata["runner_sha256"], suite._file_hash(__file__)])
    manifest = [suite.case_id(case) for start, final in GROWTH for initial in (0, start)
                for case in _cases(initial, final, args.threads, args.samples, args.md_steps)]
    reports = {}
    for policy in ("512", "auto"):
        reports[policy] = dict(schema_version=suite.SCHEMA_VERSION, metadata=metadata, policy=policy,
                               results=[], expected_case_ids=manifest, status="running")
    for start, final in GROWTH:
        for initial in (0, start):
            for policy, report in reports.items():
                print(f"{policy}: {initial} -> {final} elements", flush=True)
                path = args.output / f"{policy}-{initial}-{final}.json"
                request = dict(initial=initial, final=final,
                               budget=CUBIC if policy == "512" else None, threads=args.threads,
                               samples=args.samples, md_steps=args.md_steps)
                command = [sys.executable, "-m", "bench.metal_splines", str(args.model), "--worker", str(path)]
                worker = subprocess.run(command, input=json.dumps(request), text=True, env=env)
                if worker.returncode:
                    return worker.returncode
                rows = json.loads(path.read_text())
                report["results"].extend(rows)
    for policy, report in reports.items():
        # Each growth run has a separate process prepared for its final set as a control.
        fresh = {len(r["case"]["elements"]): r for r in report["results"] if not r["case"]["initial"]
                 and "md" not in r}
        for row in report["results"]:
            if row["case"]["initial"]:
                control = fresh[len(row["case"]["elements"])]
                matches = row["mode"] == control["mode"] and (
                    row["released"]["spline_tables"] == control["released"]["spline_tables"])
                row["accuracy"]["matches_fresh_allocation"] = matches
                row["accuracy"]["passed"] &= matches
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report["status"] = "pass" if all(r["accuracy"]["passed"] for r in report["results"]) else "fail"
        suite._write_json(args.output / f"{policy}.json", report)
    comparison = suite.compare_reports(reports["512"], reports["auto"], threshold=0.03, strict=True)
    suite._write_json(args.output / "comparison.json", comparison)
    print(args.output / "comparison.json", comparison["status"])
    return int(comparison["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())

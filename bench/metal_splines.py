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
    methods = [(key.split()[-1], value) for key, value in memory.items() if key.startswith("radial ")]
    if len(methods) != 1:
        raise ValueError("expected the MACE-MPA-0 medium export with one radial operator")
    mode, size = methods[0]
    valid = size == 0 if mode == "exact" else mode in ("cubic", "quintic") and size > 0
    if not valid or size != memory["spline_tables"]:
        raise ValueError(f"inconsistent Metal radial allocation: {memory}")
    return mode


def _transition(memory, previous, quintic_budget):
    mode = _mode(memory)
    size = memory["spline_tables"]
    if size > (CUBIC if mode == "cubic" else quintic_budget):
        raise RuntimeError(f"{mode} table exceeds its budget")
    if memory["spline_tables_peak"] != previous + size:
        raise RuntimeError("unexpected overlap for a single radial operator")
    return mode


def _outputs(result, count):
    """Hash all components before another call can reuse the output buffers."""
    import numpy as np

    arrays = {}
    for key, shape in (("energy", (1,)), ("forces", (count, 3)), ("stress", (1, 3, 3))):
        array = np.asarray(result[key])
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"invalid Metal {key}, expected finite values with shape {shape}")
        arrays[key] = array
    return suite._array_hash(arrays)


def _compare_fresh(rows):
    """Pair a grown engine with the isolated worker for the very same final cell."""
    fresh = {len(r["case"]["elements"]): r for r in rows if not r["case"]["initial"] and "md" not in r}
    for row in rows:
        if not row["case"]["initial"]:
            continue
        control = fresh[len(row["case"]["elements"])]
        same_inputs = all(row["provenance"][k] == control["provenance"][k]
                          for k in ("program_sha256", "fixture_sha256"))
        same_allocation = row["mode"] == control["mode"] and (
            row["released"]["spline_tables"] == control["released"]["spline_tables"])
        same_outputs = row["outputs_sha256"] == control["outputs_sha256"]
        row["accuracy"].update(matches_fresh_inputs=same_inputs, matches_fresh_allocation=same_allocation,
                               matches_fresh_outputs=same_outputs)
        row["accuracy"]["passed"] &= same_inputs and same_allocation and same_outputs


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
        mode = _transition(memory, previous, tm.spline_mem_budget)
        transitions.append(dict(elements=n, mode=mode, previous_table_bytes=previous,
                                memory=memory, **measurement))
        previous = memory["spline_tables"]
    digest = _outputs(actual, len(at))
    tm.engine.release_workspace()
    released = _memory(tm)
    if _mode(released) != mode or released["spline_tables"] != previous or released["op_workspaces"]:
        raise RuntimeError("release_workspace changed coefficients or retained scratch buffers")
    # The first of the existing three warmups doubles as a release/rebuild check.
    after_release = _outputs(tm.compute([at]), len(at))
    for _ in range(2):
        tm.compute([at])
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        tm.compute([at])
        times.append(time.perf_counter() - start)
    row = dict(case=case, case_id=suite.case_id(case), provenance=provenance, status="success",
               outputs_sha256=digest, after_release_sha256=after_release,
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
    control = forced.compute([at])
    check = suite._accuracy(actual, control, [at], case, "forced Metal " + mode)
    check["identical"] = _outputs(control, len(at)) == digest
    if _mode(_memory(forced)) != mode:
        raise RuntimeError("forced path differs from measured path")
    del forced
    ref = load(model, device="cpu", precision="fp64", radial="exact").compute([at])
    accuracy = suite._accuracy(actual, ref, [at], case, "CPU fp64 exact")
    accuracy["forced_path"] = check
    accuracy["identical_after_release"] = digest == after_release
    accuracy["passed"] &= check["passed"] and check["identical"] and accuracy["identical_after_release"]
    for result_row in rows:
        result_row["accuracy"] = accuracy
    return rows


def _worker_results(path, model, request, env, expected):
    # A signal or a zero exit without a write must never pick up data from a previous invocation.
    suite._write_json(path, dict(status="running", request=request))
    command = [sys.executable, "-m", "bench.metal_splines", str(model), "--worker", str(path)]
    worker = subprocess.run(command, input=json.dumps(request), text=True, env=env)
    if worker.returncode:
        raise subprocess.CalledProcessError(worker.returncode, command)
    rows = json.loads(path.read_text())
    expected_ids = [suite.case_id(case) for case in expected]
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError(f"{path.name} does not contain the requested benchmark cases")
    for key, row in zip(expected_ids, rows):
        if not isinstance(row, dict) or row.get("status") != "success":
            raise ValueError(f"{path.name} did not complete {key}")
        case = row.get("case")
        if row.get("case_id") != key or not isinstance(case, dict) or suite.case_id(case) != key:
            raise ValueError(f"{path.name} returned a different case for {key}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="MACE-MPA-0 medium .tmace")
    parser.add_argument("--output", type=Path, default=Path("bench/results/metal-splines"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--md-steps", type=int, default=1000)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        suite._write_json(args.worker, _worker(str(args.model.resolve()), **json.load(sys.stdin)))
        return
    if not args.model.is_file() or min(args.threads, args.samples, args.md_steps) < 1:
        parser.error("supply an existing model and positive thread, sample and MD step counts")
    env = suite.worker_env(vars(args))
    for key in ("TM_METAL_QUINTIC", "TM_PROFILE"):
        env.pop(key, None)
    comparison_path = args.output / "comparison.json"
    suite._write_json(comparison_path, dict(status="running"))
    metadata = suite._source_metadata()
    metadata["runner_sha256"] = suite._digest([metadata["runner_sha256"], suite._file_hash(__file__)])
    manifest = [suite.case_id(case) for start, final in GROWTH for initial in (0, start)
                for case in _cases(initial, final, args.threads, args.samples, args.md_steps)]
    reports = {}
    for policy in ("512", "auto"):
        reports[policy] = dict(schema_version=suite.SCHEMA_VERSION, metadata=metadata, policy=policy,
                               results=[], expected_case_ids=manifest, status="running")
        suite._write_json(args.output / f"{policy}.json", reports[policy])
    for start, final in GROWTH:
        for initial in (0, start):
            for policy, report in reports.items():
                print(f"{policy}: {initial} -> {final} elements", flush=True)
                path = args.output / f"{policy}-{initial}-{final}.json"
                request = dict(initial=initial, final=final,
                               budget=CUBIC if policy == "512" else None, threads=args.threads,
                               samples=args.samples, md_steps=args.md_steps)
                expected = _cases(initial, final, args.threads, args.samples, args.md_steps)
                try:
                    rows = _worker_results(path, args.model, request, env, expected)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    failure = dict(status="fail", policy=policy, request=request, error=str(error),
                                   worker_returncode=getattr(error, "returncode", None))
                    report.update(status="fail", failure=failure)
                    suite._write_json(args.output / f"{policy}.json", report)
                    suite._write_json(comparison_path, failure)
                    print(f"Failed {path.name}: {error}", file=sys.stderr)
                    return 1
                report["results"].extend(rows)
                suite._write_json(args.output / f"{policy}.json", report)
    for policy, report in reports.items():
        _compare_fresh(report["results"])
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report["status"] = "pass" if all(r["accuracy"]["passed"] for r in report["results"]) else "fail"
        suite._write_json(args.output / f"{policy}.json", report)
    comparison = suite.compare_reports(reports["512"], reports["auto"], threshold=0.03, strict=True)
    suite._write_json(comparison_path, comparison)
    print(comparison_path, comparison["status"])
    return int(comparison["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""External mixed-size #219 e2e fixture harness using the unchanged bench.suite.

Copy this exact file to both baseline and candidate checkouts and run it from the
repository root. All timings, numerical gates, native memory accounting, fresh
worker processes and JSON report assembly come from bench.suite. The only fixture
extension is an explicit ordered list of diamond-cell repeat factors.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys


SELF = Path(__file__).resolve()
ROOT = next((path for path in SELF.parents if (path / "bench/suite.py").is_file()), None)
if ROOT is None:
    raise RuntimeError("place this helper inside the benchmarked TurboMACE checkout")
sys.path.insert(0, str(ROOT))
from bench import suite

SUITE_PATH = Path(suite.__file__).resolve()
SUITE_SHA256 = suite._file_hash(SUITE_PATH)
HELPER_SHA256 = suite._file_hash(SELF)
DISTRIBUTIONS = {
    "mixed-small": [1, 2, 1, 3, 2, 1, 2, 3],
    "mixed-large": [1, 2, 3, 4] * 8,
}


def fixtures(case, atomic_numbers):
    from turbomace._testing import bulk_structures

    specification = case["structure"]
    repeats = specification["repeats"]
    if specification["kind"] != "mixed_bulk" or len(repeats) != case["batch"]:
        raise ValueError("mixed fixture manifest is inconsistent")
    return [bulk_structures(8*repeat**3, 1, atomic_numbers, seed=specification["seed"]+index)[0]
            for index, repeat in enumerate(repeats)]


ORIGINAL_WORKER = suite._worker


def worker(case):
    result = ORIGINAL_WORKER(case)
    result["provenance"]["mixed_fixture_harness"] = {
        "helper_sha256": HELPER_SHA256, "bench_suite_sha256": SUITE_SHA256,
        "algorithm": "bulk_structures(8*repeat**3,1,elements,seed=base+index) in manifest order",
        "automatic_batch_budget": True,
    }
    return result


def config(device="hip:0", *, warmup=3, samples=7, iterations=5, threads=1):
    cases = []
    for name, repeats in DISTRIBUTIONS.items():
        for precision in ("fp64", "fp32"):
            for radial in ("spline", "exact"):
                case = copy.deepcopy(suite.DEFAULTS)
                case.update(name=f"{name}-{precision}-{radial}-e2e", device=device, precision=precision,
                            radial=radial, scope="e2e", batch=len(repeats), warmup=warmup,
                            samples=samples, iterations=iterations, threads=threads)
                case["structure"] = {"kind": "mixed_bulk", "repeats": repeats, "seed": 61}
                cases.append(case)
    return dict(schema_version=suite.SCHEMA_VERSION, name="hip-mixed-batch-e2e", cases=cases)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    # run_suite launches its own __file__ in each isolated process. Point that
    # launch back here so the explicit fixture factory exists in every worker.
    # This hash intentionally names this wrapper; the original suite hash is
    # also stored per case and compared by the normal provenance comparison.
    suite._structures = fixtures
    suite._worker = worker
    suite.__file__ = str(SELF)
    if argv and argv[0] == "_worker":
        return suite.main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"hip(?::[0-9]+)?|cpu", args.device):
        parser.error("--device must be hip[:index] or cpu for a host smoke check")
    if min(args.warmup, args.samples, args.iterations, args.threads) < 1:
        parser.error("warmup, samples, iterations and threads must be positive")
    matrix = config(**{key: getattr(args, key) for key in ("device", "warmup", "samples", "iterations", "threads")})
    if args.list:
        print(json.dumps(matrix, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required without --list")
    if args.output.exists():
        parser.error("--output already exists; preserve the previous report")
    return suite.run_suite(matrix, args.output, timeout=args.timeout, require_all=True)


if __name__ == "__main__":
    raise SystemExit(main())

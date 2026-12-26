"""HIP host-array benchmark matrix using the standard reproducible suite reports.

Requires an installed HIP extension and AMD device. Does not use torch.cuda,
resident tensors, graphs or JIT. Run ``python -m bench.suite compare`` on the
resulting baseline/candidate reports; see bench/README.md for memory scope.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from bench import suite


def make_config(*, device="hip:0", precisions=("fp64", "fp32"), radials=("spline", "exact"),
                scopes=("graph",), repeats=(1, 2), variants=("residual",), threads=1,
                warmup=3, samples=7, iterations=5, cache=True):
    return {
        "schema_version": suite.SCHEMA_VERSION,
        "name": "hip-host",
        "defaults": {"device": device, "threads": threads, "warmup": warmup,
                     "samples": samples, "iterations": iterations, "cache": cache},
        "cases": [
            {"name": f"{variant}-{precision}-{radial}-{scope}-r{repeat}",
             "precision": precision, "radial": radial, "scope": scope,
             "model": {"kind": "synthetic", "variant": variant, "seed": 0},
             "structure": {"kind": "bulk", "repeat": repeat, "seed": 1}}
            for variant in variants for precision in precisions for radial in radials
            for scope in scopes for repeat in repeats
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--precisions", nargs="+", choices=("fp64", "fp32"), default=["fp64", "fp32"])
    parser.add_argument("--radials", nargs="+", choices=("spline", "exact"), default=["spline", "exact"])
    parser.add_argument("--scopes", nargs="+", choices=("graph", "e2e", "ase"), default=["graph"])
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--variants", nargs="+", choices=sorted(suite.VARIANTS), default=["residual"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model", help="trusted local checkpoint or .tmace program; never downloads")
    parser.add_argument("--sender", choices=("block", "wave"), help="override TM_HIP_SENDER before loading")
    parser.add_argument("--sender-chunk-rows", type=int, default=0, help="receivers per sender pass (zero for one pass)")
    parser.add_argument("--require-controlled", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--list", action="store_true", help="list cases without importing numerical packages")
    args = parser.parse_args(argv)
    if args.sender_chunk_rows < 0:
        parser.error("--sender-chunk-rows must be nonnegative")
    if not args.device.startswith("hip"):
        parser.error("this matrix requires device hip or hip:index")
    if not args.list and not args.output:
        parser.error("--output is required unless --list is used")
    config = make_config(**{key: getattr(args, key) for key in (
        "device", "precisions", "radials", "scopes", "repeats", "variants", "threads",
        "warmup", "samples", "iterations", "cache")})
    try:
        with tempfile.TemporaryDirectory(prefix="turbomace-hip-config-") as temp:
            path = Path(temp) / "hip.json"
            path.write_text(json.dumps(config))
            config = suite.load_config(path, args.model)
        if args.list:
            for case in config["cases"]:
                print(f"{suite.case_id(case)}  {case['device']} {case['scope']} {case['radial']} {case['precision']}")
            return 0
        def run(case, env, timeout):
            if args.sender:
                env["TM_HIP_SENDER"] = args.sender
            env["TM_BENCH_HIP_CHUNK_ROWS"] = str(args.sender_chunk_rows)
            return suite.run_worker(case, env, timeout)

        return suite.run_suite(config, args.output, args.timeout, require_all=True,
                               require_controlled=args.require_controlled, case_runner=run)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

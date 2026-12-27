"""Benchmark HIP with host arrays or resident ROCm tensors.

Host scopes need the HIP extension and an AMD GPU. The resident and torchsim scopes also
require ROCm PyTorch. For matched runs select CUDA and the same resident,
e2e or ASE scopes on a second machine. Run ``python -m bench.suite compare`` on the
resulting baseline/candidate reports; see bench/README.md for memory scope.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
import tempfile

from bench import suite


def make_config(*, device="hip:0", precisions=("fp64", "fp32"), radials=("spline", "exact"),
                scopes=("graph",), repeats=(1, 2), variants=("residual",), threads=1,
                warmup=3, samples=7, iterations=5, cache=True, batch=1, structure="bulk"):
    return {
        "schema_version": suite.SCHEMA_VERSION,
        "name": "hip-host" if device.startswith("hip") and not {"resident", "torchsim"}.intersection(scopes) else "device-matrix",
        "defaults": {"device": device, "batch": batch, "threads": threads, "warmup": warmup,
                     "samples": samples, "iterations": iterations, "cache": cache},
        "cases": [
            {"name": f"{variant}-{precision}-{radial}-{scope}-r{repeat}",
             "precision": precision, "radial": radial, "scope": scope,
             "model": {"kind": "synthetic", "variant": variant, "seed": 0},
             "structure": {"kind": structure, "repeat": repeat, "seed": 1}}
            for variant in variants for precision in precisions for radial in radials
            for scope in scopes for repeat in repeats
        ],
    }


def _event_table(stderr, calls):
    """Read complete native TM_PROFILE records, excluding warmup and nested event double counting."""
    stage = re.compile(r"hip (.+?) +([0-9]+\.[0-9]+) ms(?: +\((\d+) x\))?")
    total = re.compile(r"hip TOTAL +[0-9.]+ ms +\(device sum; host graph build ([0-9]+\.[0-9]+) ms\)")
    host = re.compile(r"hip host: graph ([0-9.]+) choose ([0-9.]+) tiles ([0-9.]+) plan ([0-9.]+) ms")
    samples = []
    current = None
    for line in stderr.splitlines():
        if line.startswith("TM_HIP_EVENT_BEGIN "):
            if current is not None or line != f"TM_HIP_EVENT_BEGIN {len(samples)}":
                raise ValueError("unexpected HIP event start")
            current = dict(ops_ms={}, parts_ms={}, host_ms={}, engine_calls=0)
            have_op = have_total = False
        elif line.startswith("TM_HIP_EVENT_END "):
            if (current is None or line != f"TM_HIP_EVENT_END {len(samples)}" or not current["engine_calls"]
                    or have_op or have_total):
                raise ValueError("incomplete HIP event record")
            samples.append(current)
            current = None
        elif current is not None and line.startswith("hip "):
            if (m := stage.fullmatch(line)) and not have_total:
                name = m[1]
                key = "parts_ms" if name.startswith(" ") else "ops_ms"
                values = current[key]
                values[name.strip()] = values.get(name.strip(), 0.) + float(m[2])
                have_op = True
            elif total.fullmatch(line) and have_op and not have_total:
                # The engine's displayed TOTAL also includes the nested parts. Never sum it into ops.
                have_total = True
            elif (m := host.fullmatch(line)) and have_total:
                values = current["host_ms"]
                for name, value in zip(("graph", "choose", "tiles", "plan"), m.groups()):
                    values[name] = values.get(name, 0.) + float(value)
                current["engine_calls"] += 1
                have_total = have_op = False
            else:
                raise ValueError(f"unexpected HIP event record {line[:160]}")
    if current is not None or len(samples) != calls or calls < 1:
        raise ValueError(f"expected {calls} HIP profiles, found {len(samples)}")
    return {"calls": calls, "samples": samples, "clock": "HIP events in a separate process, host phases use wall time"}


def _add_profile(row, case, env, timeout, calls):
    prof = suite.run_worker(case, {**env, "TM_PROFILE": "1"}, timeout, hip_events=calls, tail=sys.maxsize)
    try:
        if prof["status"] != "success":
            raise ValueError(prof.get("error") or "profile worker failed")
        # The event worker must measure the same fixture with the same engine and settings.
        left, right = row["provenance"]["runtime"], prof["provenance"]["runtime"]
        if right["environment"].pop("TM_PROFILE", None) != "1":
            raise ValueError("profile worker did not enable TM_PROFILE")
        right["environment"]["TM_PROFILE"] = None
        if (suite._comparable_provenance(row) != suite._comparable_provenance(prof) or
                left["hip_extension_sha256"] != right["hip_extension_sha256"]):
            raise ValueError("profile worker provenance changed")
        if env.get(suite.hip_idle.MARKER) == "1" and not suite.hip_idle.valid(
                prof.get("hip_idle_samples"), case["device"]):
            raise ValueError("missing or invalid profile idle samples")
        row["hip_event_profile"] = _event_table(prof["stderr_tail"], calls)
        if "hip_idle_samples" in prof:
            row["hip_event_profile"]["hip_idle_samples"] = prof["hip_idle_samples"]
        if "hip_radial_layout" in prof:
            row["hip_event_profile"]["radial_layout"] = prof["hip_radial_layout"]
        if prof.get("hip_linear_shapes") is not None:
            row["hip_event_profile"]["linear_shapes"] = prof["hip_linear_shapes"]
    except (KeyError, ValueError) as exc:
        row.update(status="error", error=f"HIP profiling failed: {exc}", profile_stderr_tail=prof["stderr_tail"][-4000:])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--precisions", nargs="+", choices=("fp64", "fp32"), default=["fp64", "fp32"])
    parser.add_argument("--radials", nargs="+", choices=("spline", "exact"), default=["spline", "exact"])
    parser.add_argument("--scopes", nargs="+", choices=("graph", "resident", "e2e", "ase", "torchsim"), default=["graph"])
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--structure", choices=("bulk", "triclinic"), default="bulk",
                        help="rattled diamond cells or a denser two-atom cell with short contacts for ZBL")
    parser.add_argument("--variants", nargs="+", choices=sorted(suite.VARIANTS), default=["residual"])
    parser.add_argument("--batch", type=int, default=1, help="number of independent systems in each case")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model", help="trusted local checkpoint or .tmace program; never downloads")
    parser.add_argument("--graph-builder", choices=("host", "device"),
                        help="require host or hipCUB construction on every uncached graph or resident call")
    parser.add_argument("--replay", choices=("staged", "direct"),
                        help="require experimental HIP graph replay on every timed resident call")
    parser.add_argument("--reductions", choices=tuple(suite.hip_reductions.MODES),
                        help="verify energy, ZBL or force/virial kernel counts, including cached resident replay")
    parser.add_argument("--linear-rows", type=int,
                        help="verify eager HIP small-row launches (1 to 256), or 0 for the hipBLAS control")
    parser.add_argument("--conv", choices=suite.HIP_CONV_MODES,
                        help="require the selected HIP convolution and verify timed launches and buffering")
    parser.add_argument("--symcon", choices=tuple(suite.HIP_SYMCON),
                        help="verify block, generic walk, one-node HIPRTC or paired HIPRTC symmetric contractions")
    parser.add_argument("--sender", choices=("block", "wave"), help="override TM_HIP_SENDER before loading")
    parser.add_argument("--sender-chunk-rows", type=int, default=0, help="receivers per sender pass (zero for one pass)")
    parser.add_argument("--event-calls", type=int, default=0,
                        help="collect per-op HIP event times for this many warm calls in a separate process")
    parser.add_argument("--require-idle-samples", action="store_true",
                        help="require zero Linux amdgpu busy samples before and after each HIP worker")
    parser.add_argument("--require-controlled", action="store_true",
                        help="require observed Linux host pinning and node load for HIP. Check GPU use separately")
    parser.add_argument("--output")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--list", action="store_true", help="list cases without importing numerical packages")
    args = parser.parse_args(argv)
    if args.event_calls < 0:
        parser.error("--event-calls must be nonnegative")
    if args.sender_chunk_rows < 0:
        parser.error("--sender-chunk-rows must be nonnegative")
    cuda = args.device.startswith("cuda")
    if args.graph_builder and (cuda or args.cache or set(args.scopes) - {"graph", "resident"}):
        parser.error("--graph-builder requires --no-cache and HIP graph or resident cases")
    if args.reductions and (cuda or not args.cache or set(args.scopes) - {"graph", "resident"}
                            or args.sender_chunk_rows or args.linear_rows is not None or args.symcon or args.conv
                            or (args.batch > 1 and args.reductions in ("tail-warp", "tail-fused"))):
        parser.error("--reductions requires cached HIP graph or resident EFS, no other kernel experiments, "
                     "and a single system for tail-warp or tail-fused")
    if args.linear_rows is not None and (cuda or args.replay or not 0 <= args.linear_rows <= 256):
        parser.error("--linear-rows requires eager HIP execution and an integer between 0 and 256")
    if args.conv and (cuda or args.replay):
        parser.error("--conv needs eager HIP execution")
    if args.conv in suite.HIP_REVERSE_MODES and (set(args.radials) != {"spline"} or args.scopes != ["graph"]
                                                 or not args.cache or args.sender_chunk_rows):
        parser.error(f"--conv {args.conv} needs --radials spline --scopes graph with caching and no sender chunks")
    if args.conv == "locations" and (set(args.radials) != {"spline"} or set(args.scopes) - {"graph", "resident"}):
        parser.error("--conv locations needs --radials spline and graph or resident scopes")
    if args.symcon and (cuda or args.replay):
        parser.error("--symcon needs eager HIP execution")
    if args.replay and (cuda or args.scopes != ["resident"] or not args.cache or args.event_calls):
        parser.error("--replay needs cached HIP --scopes resident without --event-calls")
    if args.require_idle_samples and cuda:
        parser.error("--require-idle-samples requires HIP on Linux")
    if cuda and ("graph" in args.scopes or args.sender or args.sender_chunk_rows or args.event_calls):
        parser.error("CUDA comparisons require resident, torchsim, e2e or ASE scopes without HIP-specific options")
    if not (args.device.startswith("hip") or cuda):
        parser.error("this matrix requires HIP or a matched CUDA configuration")
    if not args.list and not args.output:
        parser.error("--output is required unless --list is used")
    config = make_config(**{key: getattr(args, key) for key in (
        "device", "precisions", "radials", "scopes", "repeats", "variants", "threads",
        "warmup", "samples", "iterations", "cache", "batch", "structure")})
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
            if args.reductions:
                env.update(suite.hip_reductions.switches(args.reductions, args.replay))
            if args.conv:
                env.update(suite._conv_switches(args.conv, case["precision"]))
                env["TM_HIP_EXPERIMENTAL_GRAPH"] = "0"
            if args.symcon:
                env.update(suite.HIP_SYMCON[args.symcon])
                env["TM_HIP_EXPERIMENTAL_GRAPH"] = "0"
            if args.linear_rows is not None:
                env["TM_HIP_LINEAR_ROWS"] = str(args.linear_rows)
                env["TM_BENCH_HIP_LINEAR"] = "1"
                env["TM_HIP_EXPERIMENTAL_GRAPH"] = "0"
            if args.sender:
                env["TM_HIP_SENDER"] = args.sender
            if not cuda:
                if case["scope"] == "torchsim":
                    env["TM_HIP_TORCHSIM"] = "1"
                env["TM_BENCH_HIP_CHUNK_ROWS"] = str(args.sender_chunk_rows)
            if args.graph_builder:
                env["TM_HIP_DEVICE_GRAPH_EDGES"] = "1" if args.graph_builder == "device" else "0"
            if args.replay:
                env["TM_HIP_EXPERIMENTAL_GRAPH"] = "1"
                env["TM_BENCH_HIP_REPLAY"] = args.replay
            if args.require_idle_samples:
                env[suite.hip_idle.MARKER] = "1"
            row = suite.run_worker(case, env, timeout)
            if args.require_idle_samples and row["status"] == "success":
                if not suite.hip_idle.valid(row.get("hip_idle_samples"), case["device"]):
                    row.update(status="error", error="missing or invalid HIP idle samples")
            if args.event_calls and row["status"] == "success":
                _add_profile(row, case, env, timeout, args.event_calls)
            return row

        return suite.run_suite(config, args.output, args.timeout, require_all=True,
                               require_controlled=args.require_controlled, case_runner=run)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

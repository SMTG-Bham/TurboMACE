"""Capacity bisection: the largest system a package completes (energy + forces + stress) on one device.

Every probe runs in a fresh subprocess (``bench.plan.probe``) with a wall timeout and a host-RSS cap. Sizes grow
exponentially from ``--start`` until a probe exhausts memory, then bisect between the last success and the
first memory limit until they are within ``--tol`` (default 2%).

    python -m bench.plan.capacity --package tm --precision fp32 --start 200000 --out bench/baselines/compete-2026-11/C1-tm.jsonl

Writes one result record per probe plus a final summary record with ``metric.max_atoms`` (common plan schema).
Device allocation failures and the configured host RSS cap supply memory bounds. A crash, timeout or invalid
calculation stops the search and writes a failed summary with ``max_atoms`` null and the last successful size
in ``last_ok_atoms``. Each successful probe completes ``--calls`` evaluations with jittered positions (default 3).
Use ``--md-steps 100`` to require an initial E/F/S evaluation and 100 consecutive velocity-Verlet steps.

Each probe runs inside its package's environment script (``scripts/cluster/envs/<env>.sh``, as
``bench.plan.common`` workers do), so one driver process can bisect every package. Restored from
archive/bench-plan-2026-11/capacity.py for the competitor matrix.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import threading
import time

from bench.plan.common import ENV, ENVS, add_capacity_workload

DEVICE = os.environ.get("TM_BENCH_DEVICE", "A100-80")


def run_probe(args_list, timeout, rss_cap_gb):
    import psutil
    package = args_list[args_list.index("--package") + 1]
    cmd = ["bash", str(ENVS / f"{ENV[package]}.sh"), "python", "-m", "bench.plan.probe", *args_list]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    t0, peak, reason, lines = time.time(), 0.0, "", []

    def reader():
        for ln in p.stdout:
            lines.append(ln)
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    while p.poll() is None:
        try:
            ps = psutil.Process(p.pid)
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss / 2**30)
        except psutil.Error:
            pass
        if peak > rss_cap_gb:
            reason = f"host RSS {peak:.0f} GB above cap {rss_cap_gb} GB"
        elif time.time() - t0 > timeout:
            reason = f"timeout {timeout}s"
        if reason:
            os.killpg(p.pid, signal.SIGKILL)
            break
        time.sleep(0.5)
    p.wait()
    th.join(5)
    if not reason and p.returncode == 0:
        for ln in reversed(lines):
            if ln.startswith("PROBE_JSON "):
                try:
                    d = json.loads(ln[len("PROBE_JSON "):])
                except json.JSONDecodeError:
                    break
                if isinstance(d, dict) and d.get("status") in ("ok", "oom", "failed"):
                    d["host_peak_gb_monitor"] = peak
                    return d
                break
    tail = "".join(lines[-6:])[-500:]
    failure = dict(status="oom" if peak > rss_cap_gb else "failed", host_peak_gb_monitor=peak,
                   reason=reason or f"exit {p.returncode}: {tail}")
    if "--md-steps" in args_list:
        steps = int(args_list[args_list.index("--md-steps") + 1])
        for ln in reversed(lines):
            marker, _, value = ln.strip().partition(" ")
            if marker == "MD_PROGRESS" and (value == "-1" or value.isdecimal()):
                done = int(value)
                failure.update(md_steps_completed=max(0, done), failed_step=done + 1 if done < steps else None)
                break
    return failure


def record(a, d, n_req):
    row = a.row
    status, reason = d["status"], d.get("reason", "")
    calls = d.get("call_s", [])
    calls = calls if isinstance(calls, list) else []
    expected_calls = a.md_steps + 1 if a.md_steps else a.calls
    if status == "ok" and (len(calls) != expected_calls or d.get("outputs") != "efs"):
        status, reason = "failed", f"expected {expected_calls} E+F+S calls, got {len(calls)} with outputs {d.get('outputs')!r}"
    valid_timings = all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in calls)
    if status == "ok" and not valid_timings:
        status, reason = "failed", "probe reported a nonfinite or nonpositive call time"
    md_seconds = d.get("md_wall_s")
    if status == "ok" and a.md_steps:
        if (d.get("md_steps") != a.md_steps or d.get("md_steps_completed") != a.md_steps
                or d.get("failed_step") is not None):
            status, reason = "failed", f"expected {a.md_steps} completed MD steps, got {d.get('md_steps_completed')!r}"
        elif not isinstance(md_seconds, (int, float)) or not math.isfinite(md_seconds) or md_seconds <= 0:
            status, reason = "failed", "missing or invalid MD wall time"
    steady = calls[-1] if calls and valid_timings else None
    n = d.get("atoms") or n_req
    result = {"row": row, "package": a.package, "model": a.model, "device": DEVICE, "precision": a.precision,
            "structure": a.structure, "atoms": n, "batch": 1, "outputs": d.get("outputs", "efs"), "scope": d.get("scope", "e2e"),
            "threads": None, "status": status, "reason": reason,
            "metric": {"atoms_requested": n_req,
                       "atom_steps_per_s": (n / steady) if (status == "ok" and steady) else None,
                       "ms_per_call": steady * 1e3 if steady else None,
                       "first_call_s": d.get("first_call_s"),
                       "peak_mem_mb": d.get("peak_mem_mb"), "bytes_per_atom": d.get("bytes_per_atom"),
                       "host_rss_gb": d.get("host_rss_gb"), "host_peak_gb_monitor": d.get("host_peak_gb_monitor")},
            "samples": len(calls), "fidelity": None,
            "provenance": {"node": os.uname().nodename, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "calls": expected_calls,
                           "neighbour_list": "native GPU cell list" if a.package.startswith("tm")
                           else "package internal (ASE calculator)",
                           "memory_report": d.get("memory_report"),
                           "affinity_cores": d.get("affinity_cores"), "versions": d.get("versions"),
                           "sx_kw": a.sx_kw or None, "load_s": d.get("load_s")}}
    if a.md_steps:
        result["metric"].update(md_steps_completed=d.get("md_steps_completed", 0), failed_step=d.get("failed_step"),
                                md_wall_s=md_seconds,
                                atom_steps_per_s=n * a.md_steps / md_seconds if status == "ok" else None)
        result["provenance"].update(md_steps=a.md_steps, timestep_fs=d.get("timestep_fs"),
                                    initial_temperature_K=d.get("initial_temperature_K"), velocity_seed=d.get("velocity_seed"))
    return result


def bisect(a, emit):
    pa = ["--package", a.package, "--precision", a.precision, "--model", a.model,
          "--structure", a.structure]
    pa += ["--md-steps", str(a.md_steps)] if a.md_steps else ["--calls", str(a.calls)]
    if a.sx_kw:
        pa += ["--sx-kw", a.sx_kw]
    ok_n, bad_n, n = a.known_ok, a.known_bad, min(a.start, a.max_atoms)
    seen = {x for x in (a.known_ok, a.known_bad) if x}
    if ok_n and bad_n:
        n = int((ok_n * bad_n) ** 0.5)
    while True:
        d = run_probe(pa + ["--atoms", str(n)], a.timeout, a.rss_cap)
        rec = record(a, d, n)
        emit(rec)
        got = rec["atoms"] or n
        no_new = got in seen  # sizes are discrete (supercells): a probe landing on a size already tried cannot refine further
        seen.add(got)
        m = rec["metric"]
        print(f"[{a.package} {a.precision}] n={got} {rec['status']} {m['ms_per_call']} ms {m['peak_mem_mb']} MB "
              f"{rec['reason'][:140]}", flush=True)
        if rec["status"] == "ok":
            ok_n = max(ok_n, got)
        elif rec["status"] == "oom":
            bad_n = min(bad_n or 10**18, got)
        else:
            return ok_n, rec
        if bad_n is None:
            if max(n, got) >= a.max_atoms:
                return ok_n, None
            # A requested size can round down to the same supercell more than once.
            # Advance the requests even when the actual size stays unchanged.
            previous = max(n, got)
            n = max(previous + 1, math.ceil(min(a.max_atoms, previous * a.growth)))
        else:
            if ok_n == 0:  # even the start size does not fit: shrink
                if n <= 1000:
                    return 0, rec
                n = max(1000, n // 2)
                continue
            if bad_n <= ok_n * (1 + a.tol) or no_new:
                return ok_n, None
            n = int((ok_n * bad_n) ** 0.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--model", default="omat0")
    ap.add_argument("--structure", default="srtio3")
    ap.add_argument("--start", type=int, default=100_000)
    ap.add_argument("--growth", type=float, default=2.0)
    ap.add_argument("--tol", type=float, default=0.02)
    add_capacity_workload(ap)
    ap.add_argument("--row", default="C1")
    ap.add_argument("--sx-kw", default="", help="JSON of extra Symmetrix() keyword arguments (tiled mode etc.)")
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--rss-cap", type=float, default=170.0, help="host GB; the node has 256 GB")
    ap.add_argument("--max-atoms", type=int, default=40_000_000)
    ap.add_argument("--known-ok", type=int, default=0, help="resume: largest size already ok")
    ap.add_argument("--known-bad", type=int, default=None, help="resume: smallest size that exhausted memory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.start <= 0 or a.max_atoms <= 0 or a.known_ok < 0:
        ap.error("start and max-atoms must be positive, and known-ok must be nonnegative")
    if a.known_bad is not None and a.known_bad <= a.known_ok:
        ap.error("known-bad must exceed known-ok")
    if not math.isfinite(a.growth) or a.growth <= 1:
        ap.error("growth must be finite and greater than one")
    if not math.isfinite(a.tol) or a.tol < 0:
        ap.error("tol must be finite and nonnegative")
    if not a.package.startswith("tm") and os.environ.get("PROBE_NOSTRESS"):
        ap.error("capacity requires stress; unset PROBE_NOSTRESS")

    def emit(rec):
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    best, fail = bisect(a, emit)
    summary = {"row": a.row, "package": a.package, "model": a.model, "device": DEVICE, "precision": a.precision,
          "structure": a.structure, "atoms": best, "batch": 1, "outputs": "efs", "scope": "e2e", "threads": None,
          "status": "failed" if fail else "ok", "reason": fail["reason"] if fail else "summary of bisection",
          "metric": {"max_atoms": None if fail else best, "last_ok_atoms": best or None}, "samples": 0, "fidelity": None,
          "provenance": {"summary": True, "tol": a.tol, "start": a.start, "growth": a.growth,
                         "calls": a.md_steps + 1 if a.md_steps else a.calls}}
    if a.md_steps:
        summary["provenance"]["md_steps"] = a.md_steps
        if fail:
            for key in ("md_steps_completed", "failed_step"):
                summary["metric"][key] = fail["metric"][key]
    emit(summary)
    if fail:
        print("INCONCLUSIVE", a.package, a.precision, fail["reason"])
        return 1
    print("MAX_ATOMS", a.package, a.precision, best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

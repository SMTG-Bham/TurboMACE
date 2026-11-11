"""Capacity bisection: the largest system a package completes (energy + forces + stress) on one device.

Every probe runs in a fresh subprocess (``bench.plan.probe``) with a wall timeout and a host-RSS cap. Sizes grow
exponentially from ``--start`` until a probe fails (OOM, crash, timeout, host RAM: status ``oom`` with the
reason), then bisect between the last ok and the first failure until they are within ``--tol`` (default 5%).

    python -m bench.plan.capacity --package tm --precision fp32 --start 200000 --out bench/baselines/compete-2026-11/C1-tm.jsonl

Writes one result record per probe plus a final summary record with ``metric.max_atoms`` (common plan schema).
A probe that exits without a result line (a crash, a kill) is recorded ``oom`` when it was killed by the host
cap or the timeout (reason says which) and ``failed`` otherwise; a probe whose error text mentions out-of-memory
is ``oom``. Bisection treats both as "does not fit". A probe must complete ``--calls`` evaluations with jittered
positions (default 3), so a size that fits once but fails on a repeated call (fragmentation) does not count.

Each probe runs inside its package's environment script (``scripts/cluster/envs/<env>.sh``, as
``bench.plan.common`` workers do), so one driver process can bisect every package. Restored from
archive/bench-plan-2026-11/capacity.py for the competitor matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

DEVICE = os.environ.get("TM_BENCH_DEVICE", "A100-80")
ENVS = Path(__file__).resolve().parents[2] / "scripts" / "cluster" / "envs"
ENV = {"tm": "tm", "tm-tiled": "tm", "mt": "tm", "mt-cueq": "cueq", "mt-cueq13": "cueq13", "mt-oeq": "cueq13",
       "sx-cap": "sx", "sx-thr": "sx", "sx012-cap": "sx012", "sx012-thr": "sx012"}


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
    for ln in reversed(lines):
        if ln.startswith("PROBE_JSON "):
            d = json.loads(ln[len("PROBE_JSON "):])
            d["host_peak_gb_monitor"] = peak
            return d
    tail = "".join(lines[-6:])[-500:]
    return dict(status="oom" if reason else "failed", host_peak_gb_monitor=peak,
                reason=reason or f"exit {p.returncode}: {tail}")


def record(a, d, n_req):
    row = a.row
    ok = d.get("status") == "ok"
    calls = d.get("call_s", [])
    steady = calls[-1] if calls else None
    n = d.get("atoms") or n_req
    return {"row": row, "package": a.package, "model": a.model, "device": DEVICE, "precision": a.precision,
            "structure": a.structure, "atoms": n, "batch": 1, "outputs": "efs", "scope": d.get("scope", "e2e"),
            "threads": None, "status": d["status"], "reason": d.get("reason", ""),
            "metric": {"atoms_requested": n_req,
                       "atom_steps_per_s": (n / steady) if (ok and steady) else None,
                       "ms_per_call": steady * 1e3 if steady else None,
                       "first_call_s": d.get("first_call_s"),
                       "peak_mem_mb": d.get("peak_mem_mb"), "bytes_per_atom": d.get("bytes_per_atom"),
                       "host_rss_gb": d.get("host_rss_gb"), "host_peak_gb_monitor": d.get("host_peak_gb_monitor")},
            "samples": len(calls), "fidelity": None,
            "provenance": {"node": os.uname().nodename, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "calls": a.calls,
                           "neighbour_list": "native GPU cell list" if a.package.startswith("tm")
                           else "package internal (ASE calculator)",
                           "memory_report": d.get("memory_report"),
                           "affinity_cores": d.get("affinity_cores"), "versions": d.get("versions"),
                           "sx_kw": a.sx_kw or None, "load_s": d.get("load_s")}}


def bisect(a, emit):
    pa = ["--package", a.package, "--precision", a.precision, "--model", a.model,
          "--structure", a.structure, "--calls", str(a.calls)]
    if a.sx_kw:
        pa += ["--sx-kw", a.sx_kw]
    ok_n, bad_n, n = a.known_ok, a.known_bad, a.start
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
        else:
            if rec["status"] == "failed" and not ok_n:
                return ok_n, rec  # a genuine failure at the start: not a capacity limit
            bad_n = min(bad_n or 10**18, got)
        if bad_n is None:
            if got >= a.max_atoms:
                return ok_n, None
            n = int(got * a.growth)
        else:
            if ok_n == 0:  # even the start size does not fit: shrink
                n = max(1000, n // 2)
                bad_n = None if n < 1000 else bad_n
                if n <= 1000:
                    return 0, rec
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
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--row", default="C1")
    ap.add_argument("--sx-kw", default="", help="JSON of extra Symmetrix() keyword arguments (tiled mode etc.)")
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--rss-cap", type=float, default=170.0, help="host GB; the node has 256 GB")
    ap.add_argument("--max-atoms", type=int, default=40_000_000)
    ap.add_argument("--known-ok", type=int, default=0, help="resume: largest size already ok")
    ap.add_argument("--known-bad", type=int, default=None, help="resume: smallest size already failed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    def emit(rec):
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    best, fail = bisect(a, emit)
    emit({"row": a.row, "package": a.package, "model": a.model, "device": DEVICE, "precision": a.precision,
          "structure": a.structure, "atoms": best, "batch": 1, "outputs": "efs", "scope": "e2e", "threads": None,
          "status": "ok" if best else "failed", "reason": fail["reason"] if fail else "summary of bisection",
          "metric": {"max_atoms": best}, "samples": 0, "fidelity": None,
          "provenance": {"summary": True, "tol": a.tol, "start": a.start, "growth": a.growth, "calls": a.calls}})
    print("MAX_ATOMS", a.package, a.precision, best)


if __name__ == "__main__":
    main()

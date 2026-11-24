"""A/B timing of TM_* switches on an attention model (#498), interleaved in one job on one GPU.

As bench/baselines/cuda-density-2026-11-24/ab.py, with ``--model synthetic:<json kwargs>`` for a seeded
``turbomace._testing.make_model`` model, and the engine's memory report (edge values, aliased bytes) in every record.

    python ab.py run --model <checkpoint> --atoms 1080,10985 --prec fp64,fp32 --rounds 3 \
        --variant base: --variant cand:TM_X=1,TM_Y=0 [--prof] [--out results.jsonl]
    python ab.py worker '<case json>'        (one fresh process per variant, round, size and precision)

The structure is rattled SrTiO3 (``bench.suite.perovskite``, 5 k^3 atoms). The worker exports the checkpoint with
``turbomace.export.mace_export.export_model``, prepares the engine-owned graph once (``prepare_graph``) and times
``compute_torch`` with forces and virial: WARM warm-up calls, then CALLS calls timed with CUDA events. It prints one
JSON line: median/min/max ms, and the energy and a force checksum so bit-identity can be read across variants.
With ``--prof`` the worker runs under ``TM_PROFILE=1`` and records the per-op lines (``cuda <op> <ms> (n x)``);
profiles disable graph replay, so they are kept apart from the wall timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def worker(case):
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    import turbomace
    from bench.suite import perovskite
    from turbomace._graph_version import next_graph_version
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import batched_neighbor_list

    k = round((case["atoms"] / 5) ** (1 / 3))
    at = perovskite(k)
    if case["model"].startswith("synthetic:"):
        from turbomace._testing import make_model
        model = make_model(**json.loads(case["model"][len("synthetic:"):]))
    else:
        model = torch.load(case["model"], map_location="cpu", weights_only=False)
    tm = turbomace.load(export_model(model), device="cuda", precision=case["prec"])
    dev = torch.device("cuda")
    f64 = dict(dtype=torch.float64, device=dev)
    pos = torch.as_tensor(at.positions, **f64).contiguous()
    cell = torch.as_tensor(at.cell.array[None], **f64).contiguous()
    pbc = torch.as_tensor(at.pbc[None], dtype=torch.bool, device=dev)
    system = torch.zeros(len(at), dtype=torch.int64, device=dev)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, 1, compact=True)
    species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
    sys32 = system.to(torch.int32)
    version = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, sh, 1, version)
    n_edges = int(snd.numel())
    del snd, rcv, sh

    def call():
        return tm.compute_torch(pos, species, sys32, None, None, None, 1, version, forces=True, virial=True,
                                cells=cell)

    for _ in range(case["warm"]):
        call()
    torch.cuda.synchronize()
    ms = []
    for _ in range(case["calls"]):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        call()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b))
    r = call()
    torch.cuda.synchronize()
    f = r["forces"].double().cpu().numpy()
    mem = {k: int(v) for k, v in tm.engine.memory_report().items() if k in ("edge_values", "edge_values_aliased",
                                                                            "node_values", "total")}
    w = r["dE_dstrain"].double().cpu().numpy().reshape(-1)
    print("AB_JSON " + json.dumps(dict(
        atoms=len(at), edges=n_edges, ms=statistics.median(ms), ms_min=min(ms), ms_max=max(ms), samples=ms,
        energy=float(r["energy"].double().sum().cpu()), fsum=float(np.abs(f).sum()), fmax=float(np.abs(f).max()),
        forces_hex=hashlib.sha1(f.tobytes()).hexdigest(),
        virial=[float(x) for x in w], peak_mb=torch.cuda.max_memory_allocated() / 2**20, mem=mem)), flush=True)


PROF = re.compile(r"^cuda (?!host:)(.+?)\s+([0-9.]+) ms")


def run_one(case, env_extra, prof):
    env = dict(os.environ)
    env.update(env_extra)
    if prof:
        env["TM_PROFILE"] = "1"
    p = subprocess.run([sys.executable, "-u", __file__, "worker", json.dumps(case)], env=env,
                       capture_output=True, text=True, timeout=3600)
    rec = None
    ops = {}
    for line in p.stdout.splitlines():
        if line.startswith("AB_JSON "):
            rec = json.loads(line[8:])
    for line in p.stderr.splitlines():
        m = PROF.match(line)
        if m:
            ops.setdefault(m.group(1).strip(), []).append(float(m.group(2)))
    if rec is None:
        raise RuntimeError(f"worker failed ({p.returncode}):\n{p.stderr[-3000:]}")
    if prof:
        rec["ops"] = {k: statistics.median(v) for k, v in ops.items()}
    return rec


def parse_variant(s):
    name, _, kv = s.partition(":")
    env = {}
    for item in filter(None, kv.split(",")):
        k, _, v = item.partition("=")
        env[k] = v
    return name, env


def run(a):
    variants = [parse_variant(v) for v in a.variant]
    host = socket.gethostname()
    out = open(a.out, "a") if a.out else None
    results = {}
    for rnd in range(a.rounds):
        order = variants if rnd % 2 == 0 else variants[::-1]  # alternate which variant goes first
        for prec in a.prec.split(","):
            for n in [int(x) for x in a.atoms.split(",")]:
                for name, env in order:
                    case = dict(model=a.model, atoms=n, prec=prec, warm=a.warm, calls=a.calls)
                    rec = run_one(case, env, a.prof)
                    rec.update(variant=name, env=env, round=rnd, prec=prec, host=host, prof=a.prof,
                               job=os.environ.get("SLURM_JOB_ID"))
                    results.setdefault((prec, n, name), []).append(rec)
                    if out:
                        out.write(json.dumps(rec) + "\n")
                        out.flush()
                    print(f"r{rnd} {prec} {rec['atoms']:>7} {name:>12} {rec['ms']:9.3f} ms  E={rec['energy']:.12f} "
                          f"fsum={rec['fsum']:.10e}  mem={rec.get('mem')}", flush=True)
    print(f"\nhost {host}  (median over rounds of per-round medians; delta against the first variant)")
    base = variants[0][0]
    for (prec, n, name), recs in sorted(results.items()):
        med = statistics.median(r["ms"] for r in recs)
        b = statistics.median(r["ms"] for r in results[(prec, n, base)])
        same_e = all(r["energy"] == results[(prec, n, base)][0]["energy"] for r in recs)
        same_f = all(r["forces_hex"] == results[(prec, n, base)][0]["forces_hex"] for r in recs)
        rounds = " ".join(f"{r['ms']:.3f}" for r in recs)
        print(f"{prec} {recs[0]['atoms']:>7} {name:>12} {med:9.3f} ms {100 * (med / b - 1):+6.2f}%  [{rounds}]  "
              f"bit-identical E={same_e} F={same_f}")
        if a.prof:
            ops = {}
            for r in recs:
                for k, v in r.get("ops", {}).items():
                    ops.setdefault(k, []).append(v)
            for k, v in sorted(ops.items(), key=lambda kv: -statistics.median(kv[1])):
                print(f"    {k:<34} {statistics.median(v):8.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("case")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--atoms", default="1080")
    r.add_argument("--prec", default="fp64,fp32")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--warm", type=int, default=5)
    r.add_argument("--calls", type=int, default=20)
    r.add_argument("--variant", action="append", required=True)
    r.add_argument("--prof", action="store_true")
    r.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "worker":
        worker(json.loads(a.case))
    else:
        run(a)


if __name__ == "__main__":
    main()

"""Exercise the group-eight sender prototype through native CUDA compute_graph.

Use a fresh Python process per mode. See the accompanying README for building
the benchmark patch and passing a local OMAT, MP-0 or MPA-0 medium .tmace file.
"""

import argparse
import json
import os
import resource
import time

import numpy as np
import torch
from ase.build import bulk

import turbomace
from bench.ase_overhead import srtio3
from turbomace.neighbors import build_graph


def structure(name):
    if name.startswith("si"):
        a = bulk("Si", "diamond", a=5.43, cubic=True) * int(name[2:])
        a.rattle(0.02, seed=0)
    elif name.startswith("cu") or name in ("slab", "disordered"):
        n = int(name[2:]) if name.startswith("cu") else 12
        a = bulk("Cu", "fcc", a=3.615, cubic=True) * n
        a.rattle(0.38 if name == "disordered" else 0.02, seed=0)
        if name == "slab":
            a.pbc = [True, True, False]
            a.center(vacuum=10.0, axis=2)
    elif name in ("odd", "skin", "tile", "shuffled", "chunk"):
        a = srtio3(7)
        if name == "odd":
            del a[-1]
        if name == "shuffled":
            a = a[np.random.default_rng(17).permutation(len(a))]
    else:
        a = srtio3(int(name[3:]))
    return a


def emit(**data):
    print(json.dumps(data), flush=True)


def run(tm, args, case):
    if case.startswith("liquid"):
        from ase.io import read

        if not args.liquid:
            raise ValueError("pass --liquid with the path to a periodic ASE snapshot")
        a = read(args.liquid)
    else:
        a = structure(case)
    skin = 0.35 if case in ("skin", "liquid_skin") else 0.0
    if case == "tile":
        tm.engine.tile_rows = 128
    if case == "chunk":
        tm.engine.sender_chunk_rows = 128
    graph, *_ = build_graph([a], tm.r_max + skin, tm.species_of)
    dg = tm.device_graph(graph, repeated=False)
    rng = np.random.default_rng(772)
    frames = [a.positions.copy() for _ in range(8)]
    if skin:
        for x in frames[1:]:
            x += rng.uniform(-0.04, 0.04, x.shape)

    def step(i):
        dg.positions = frames[i % 8]
        return tm.compute_graph(dg, forces=True, virial=True)

    initial = step(0)
    mem = tm.engine.memory_report()
    rows = mem.get("group8_records", 0)
    ne = len(graph.sender)
    data = dict(case=case, model=os.path.basename(args.model), mode=args.mode, atoms=len(a), edges=ne,
                paired=os.environ.get("TM_BENCH_GROUP8_PAIR") == "1",
                rows=rows, gh_bytes=mem["conv_gh_edge"], metadata=mem.get("group8_metadata", 0),
                device_bytes=mem["device_used"], volume=a.get_volume())
    if case in ("tile", "chunk"):
        assert not rows
    if args.mode == "group" and case in ("sto16", "si14", "sto2"):
        assert rows, ("kernel not selected", data)
    if args.mode != "group":
        assert not rows
    if args.mode != "atomic":
        repeat = step(0)
        for k, v in initial.items():
            assert np.array_equal(repeat[k], v), (case, k, "repeat")
    for v in initial.values():
        assert np.isfinite(v).all()
    if args.save:
        np.savez(f"{args.save}-{case}.npz", **initial,
                 **{"moved_" + k: v for k, v in step(3).items()})
    if args.profile:
        for i in range(30):
            step(i)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as prof:
            for i in range(30):
                step(i)
            torch.cuda.synchronize()
        kernels = {}
        for e in prof.key_averages():
            if any(s in e.key for s in ("conv_recv_", "k_group8_", "k_conv_gh_sum")):
                kernels[e.key] = e.device_time_total / 30000
        emit(**data, kernels=kernels)
    elif args.validate:
        # Rebuild a different graph of the same shape. Permute input edges,
        # then return to the original graph and check its recaptured values.
        old = dg
        ids = rng.permutation(ne)
        for k in ("sender", "receiver", "shifts"):
            setattr(graph, k, getattr(graph, k)[ids])
        dg = tm.device_graph(graph, repeated=False)
        test = step(1)
        for k in initial:
            assert np.isfinite(test[k]).all()
        dg = old
        again = step(0)
        if args.mode != "atomic":
            for k in initial:
                assert np.array_equal(again[k], initial[k]), (case, k, "rebuild")
        if args.save:
            np.savez(f"{args.save}-{case}-rebuild.npz", **test)
        emit(**data, rebuilt=True)
    else:
        for i in range(30):
            step(i)
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        wall = []
        for i in range(args.calls):
            t = time.perf_counter_ns()
            step(i)
            wall.append((time.perf_counter_ns() - t) / 1e6)
        end.record()
        end.synchronize()
        rebuild = []
        for i in range(4):
            t = time.perf_counter_ns()
            dg = tm.device_graph(graph, repeated=False)
            step(i)
            rebuild.append((time.perf_counter_ns() - t) / 1e6)
        ms = float(np.median(wall))
        emit(**data, tag=args.tag, ms=ms, events=start.elapsed_time(end)/args.calls,
             atoms_s=round(1000 * len(a) / ms), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             p10_p90=np.percentile(wall, [10, 90]).tolist(), rebuild_ms=rebuild)
    if case == "tile":
        tm.engine.tile_rows = 0
    if case == "chunk":
        tm.engine.sender_chunk_rows = 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("mode", choices=["atomic", "edge", "group"])
    p.add_argument("cases", nargs="+")
    p.add_argument("--liquid", help="ASE snapshot for liquid and liquid_skin")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--save")
    p.add_argument("--tag", default="")
    p.add_argument("--calls", type=int, default=40)
    args = p.parse_args()
    os.environ["TM_DETERMINISTIC"] = "0" if args.mode == "atomic" else "1"
    # An explicit override can suppress normal automatic scheduling.
    os.environ.pop("TM_CONV_ATOMIC", None)
    os.environ["TM_BENCH_GROUP8"] = "1" if args.mode == "group" else "0"
    tm = turbomace.load(args.model, device="cuda", precision="fp32")
    for case in args.cases:
        run(tm, args, case)


if __name__ == "__main__":
    main()

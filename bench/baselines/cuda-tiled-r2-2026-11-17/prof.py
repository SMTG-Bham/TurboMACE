"""prof.py N PREC [CALLS] -- MACE-OMAT-0 medium on rattled SrTiO3 of >= N atoms, compute() with a new neighbour list
every call (positions jittered, the same sequence in every run, so energy and force checksums compare across builds).

One first call, WARM warm-up calls, CALLS timed calls (wall clock of the whole compute() call). Then, with KPROF=1, one
more call under torch.profiler (CUDA activity): kernel / memcpy totals, CUDA runtime API counts and times (syncs,
allocations), busy time of the device and the idle gaps between its work. Prints 'LG_JSON {...}' and, with KPROF, a
readable 'KP' block; the raw aggregates go to $RAW/kp-<tag>.json.
Environment: TILE_ROWS (engine.tile_rows), MORTON=1 (atoms sorted by a Morton key of their cell bin before the calls),
WARM (default 2), CAP_S (stop the timed calls after this many seconds once 2 ran), ENG_<attr>=value (engine attributes).
"""
import os, sys, time, json, statistics, importlib.util
import numpy as np, torch
spec = importlib.util.spec_from_file_location("probe", "<project>/scratch/2026-11/dev/h-overlap/cap/probe.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
import turbomace


def morton_order(at, bin_a=3.905):
    """Permutation of the atoms by the Morton key of their cell bin (fractional coordinates, bins of about bin_a)."""
    frac = at.get_scaled_positions(wrap=True)
    nb = np.maximum(1, np.floor(np.linalg.norm(at.cell.array, axis=1) / bin_a)).astype(np.int64)
    ijk = np.minimum((frac * nb).astype(np.int64), nb - 1)

    def spread(v):  # 21 bits -> every third bit of 63
        v = v & 0x1FFFFF
        v = (v | (v << 32)) & 0x1F00000000FFFF
        v = (v | (v << 16)) & 0x1F0000FF0000FF
        v = (v | (v << 8)) & 0x100F00F00F00F00F
        v = (v | (v << 4)) & 0x10C30C30C30C30C3
        v = (v | (v << 2)) & 0x1249249249249249
        return v
    key = spread(ijk[:, 0]) | (spread(ijk[:, 1]) << 1) | (spread(ijk[:, 2]) << 2)
    return np.argsort(key, kind="stable")


def kprof(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    path = os.environ.get("TMPDIR", "/tmp") + f"/kp-{os.getpid()}.json"
    p.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]
    os.remove(path)
    kern, rt = {}, {}
    dev = []  # (ts, end, stream, name)
    for e in ev:
        c = e.get("cat")
        if c in ("kernel", "gpu_memcpy", "gpu_memset"):
            n = e["name"]
            for pre in ("(anonymous namespace)::", "void ", "turbomace::f32::", "turbomace::d64::"):
                n = n.replace(pre, "")
            n = n.split("(")[0][:80] if c == "kernel" else "[" + c + "] " + n[:60]
            b = kern.setdefault(n, [0, 0.0]); b[0] += 1; b[1] += e["dur"] / 1e3
            dev.append((e["ts"], e["ts"] + e["dur"], e.get("args", {}).get("stream", e.get("tid")), n))
        elif c in ("cuda_runtime", "cuda_driver"):
            n = e["name"]
            b = rt.setdefault(n, [0, 0.0]); b[0] += 1; b[1] += e["dur"] / 1e3
    dev.sort()
    out = dict(kern=kern, rt=rt)
    if dev:
        span = (max(d[1] for d in dev) - dev[0][0]) / 1e3
        # busy union over all streams, and per stream
        def union(items):
            tot, cur_s, cur_e, gaps = 0.0, None, None, []
            prev_name = None
            for s, e_, _, n in items:
                if cur_e is None:
                    cur_s, cur_e, prev_name = s, e_, n
                elif s > cur_e:
                    tot += cur_e - cur_s
                    gaps.append((s - cur_e, prev_name, n, cur_e))
                    cur_s, cur_e = s, e_
                    prev_name = n
                else:
                    if e_ > cur_e:
                        cur_e, prev_name = e_, n
            if cur_e is not None:
                tot += cur_e - cur_s
            return tot / 1e3, gaps
        busy, gaps = union(dev)
        streams = {}
        for d in dev:
            streams.setdefault(d[2], []).append(d)
        main = max(streams, key=lambda k: len(streams[k]))
        mbusy, mgaps = union(streams[main])
        def hist(g):
            h = {}
            for lo, hi, lab in ((0, 10, "<10us"), (10, 50, "10-50us"), (50, 200, "50-200us"), (200, 1000, "0.2-1ms"),
                                (1000, 1e4, "1-10ms"), (1e4, 1e12, ">10ms")):
                sel = [x[0] for x in g if lo <= x[0] < hi]
                h[lab] = [len(sel), sum(sel) / 1e3]
            return h
        out.update(span_ms=span, busy_ms=busy, idle_ms=span - busy, gap_hist=hist(gaps),
                   main_stream=str(main), main_busy_ms=mbusy, main_n=len(streams[main]), main_gap_hist=hist(mgaps),
                   streams={str(k): [len(v), sum(x[1] - x[0] for x in v) / 1e3] for k, v in streams.items()},
                   top_gaps=[[round(g[0] / 1e3, 3), g[1], g[2], round((g[3] - dev[0][0]) / 1e3, 1)] for g in sorted(gaps, reverse=True)[:25]])
        # idle gaps on the main stream by the kernel that follows them (what the device waited for before it)
        by_next = {}
        for g in mgaps:
            b = by_next.setdefault(g[2], [0, 0.0]); b[0] += 1; b[1] += g[0] / 1e3
        out["main_gap_by_next"] = dict(sorted(by_next.items(), key=lambda kv: -kv[1][1])[:25])
    return out


def main():
    n, prec = int(sys.argv[1]), sys.argv[2]
    calls = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    tag = f"{n}-{prec}" + os.environ.get("TAGX", "")
    at = probe.perovskite(n)
    if os.environ.get("MORTON") == "1":
        at = at[morton_order(at)]
    N = len(at)
    tm = turbomace.load("<project>/omat.tmace", device="cuda", precision=prec, spline_tol=1e-7)
    e = tm.engine
    if os.environ.get("TILE_ROWS"):
        e.tile_rows = int(os.environ["TILE_ROWS"])
    for k, v in os.environ.items():
        if k.startswith("ENG_"):
            setattr(e, k[4:], type(getattr(e, k[4:]))(int(v)) if not isinstance(getattr(e, k[4:]), float) else float(v))
    out = dict(tag=tag, atoms=N, prec=prec, morton=os.environ.get("MORTON") == "1")
    rng = np.random.default_rng(0)
    cap = float(os.environ.get("CAP_S", 900))

    def call(jit=True):
        if jit:
            at.positions += 0.002 * rng.normal(size=at.positions.shape)
        return tm.compute(at, forces=True, stress=True, max_atoms=N)
    t0 = time.perf_counter(); call(False); torch.cuda.synchronize(); out["first_call_s"] = time.perf_counter() - t0
    for _ in range(int(os.environ.get("WARM", "2"))):
        call(); torch.cuda.synchronize()
    ts = []; t_start = time.perf_counter()
    for i in range(calls):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r = call(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
        out["energy_last"] = float(np.asarray(r["energy"], dtype=np.float64).sum())
        out["fabs_sum_last"] = float(np.abs(np.asarray(r["forces"], dtype=np.float64)).sum())
        if time.perf_counter() - t_start > cap and len(ts) >= 2:
            break
    if ts:
        out.update(ncalls=len(ts), calls_s=[round(x, 3) for x in ts], call_s_med=statistics.median(ts), call_s_min=min(ts),
                   atom_steps_per_s=N / statistics.median(ts))
    try:
        mr = dict(e.memory_report())
        out["mem"] = {k: int(v) for k, v in mr.items() if isinstance(v, (int, float))}
    except Exception as ex:
        out["mem_err"] = repr(ex)
    print("LG_JSON " + json.dumps(out), flush=True)
    if os.environ.get("KPROF") == "1":
        t0 = time.perf_counter()
        kp = kprof(lambda: call())
        kp["prof_call_s"] = time.perf_counter() - t0
        raw = os.environ.get("RAW", os.path.dirname(os.path.abspath(__file__)))
        os.makedirs(raw, exist_ok=True)
        json.dump(dict(meta=out, **kp), open(f"{raw}/kp-{tag}.json", "w"))
        print(f"KP {tag}: span {kp.get('span_ms', 0):.0f} ms, busy {kp.get('busy_ms', 0):.0f} ms, idle {kp.get('idle_ms', 0):.0f} ms;"
              f" main stream {kp.get('main_stream')} busy {kp.get('main_busy_ms', 0):.0f} ms over {kp.get('main_n')} items", flush=True)
        print("KP gaps (all streams): " + json.dumps(kp.get("gap_hist")), flush=True)
        print("KP gaps (main stream): " + json.dumps(kp.get("main_gap_hist")), flush=True)
        print("KP streams: " + json.dumps(kp.get("streams")), flush=True)
        for name, (c, ms) in sorted(kp["kern"].items(), key=lambda kv: -kv[1][1])[:45]:
            print(f"KP kern {ms:10.1f} ms {c:8d} x  {name}", flush=True)
        for name, (c, ms) in sorted(kp["rt"].items(), key=lambda kv: -kv[1][1])[:25]:
            print(f"KP rt   {ms:10.1f} ms {c:8d} x  {name}", flush=True)
        for g in kp.get("top_gaps", [])[:15]:
            print(f"KP gap  {g[0]:8.3f} ms at {g[3]} ms: after {g[1]} before {g[2]}", flush=True)
        for name, (c, ms) in list(kp.get("main_gap_by_next", {}).items())[:20]:
            print(f"KP idle-before {ms:9.1f} ms {c:7d} x  {name}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

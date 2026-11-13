#!/usr/bin/env python
"""#286: per-call cost of the CPU engine at 5-200 atoms (graph, compute() and ASE-calculator scope).

One process = one (precision, thread count) with every case and mode inside; threads/pinning come from the
environment. Prints one "R <json>" line per (case, mode) with: unprofiled median/min/quartiles of the call, the
engine time record (stages, ops by name, engine total) of N profiled calls, the Python pieces of the compute()
and ASE paths, and the CPUs the OpenMP threads sit on. Uses only the public Python API plus instance-level
wrappers (no engine or library change).

  python small_bench.py --precision fp64 --cases SrTiO3-40,SrTiO3-200 --modes graph,compute,ase --tag x
"""
import argparse
import json
import os
import statistics as st
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
MODEL = os.environ.get("TM_BENCH_MODEL", "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace")

SR = {"SrTiO3-5": (1, 1, 1), "SrTiO3-10": (2, 1, 1), "SrTiO3-20": (2, 2, 1), "SrTiO3-40": (2, 2, 2),
      "SrTiO3-80": (4, 2, 2), "SrTiO3-135": (3, 3, 3), "SrTiO3-200": (5, 4, 2)}


def structure(name):
    from ase import Atoms
    import math

    def zno():
        a, c, u = 3.25, 5.2, 0.382
        return Atoms("Zn2O2", cell=[[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]], pbc=True,
                     scaled_positions=[(1 / 3, 2 / 3, 0), (2 / 3, 1 / 3, .5), (1 / 3, 2 / 3, u), (2 / 3, 1 / 3, .5 + u)])

    def molecule(n):
        if n == "H2O":
            return Atoms("OH2", positions=[(0, 0, .119), (0, .763, -.477), (0, -.763, -.477)])
        pos = [(1.39 * math.cos(k * math.pi / 3), 1.39 * math.sin(k * math.pi / 3), 0) for k in range(6)]
        pos += [(2.48 * math.cos(k * math.pi / 3), 2.48 * math.sin(k * math.pi / 3), 0) for k in range(6)]
        return Atoms("C6H6", positions=pos)

    if name in SR:
        a = 3.905
        unit = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                     cell=[a, a, a], pbc=True)
        at = unit * SR[name]
        at.rattle(0.02, seed=1)
        return at
    if name == "ZnO-4":
        at = zno()
    elif name == "ZnO-32":
        at = zno() * (2, 2, 2)
    elif name in ("H2O", "C6H6"):
        at = molecule(name)
        at.pbc = False
    else:
        raise SystemExit("unknown case " + name)
    at.rattle(0.02, seed=1)
    return at


def stats(ts):
    import numpy as np

    a = np.asarray(ts) * 1e3
    return {"median_ms": float(np.median(a)), "min_ms": float(a.min()), "max_ms": float(a.max()),
            "q1_ms": float(np.percentile(a, 25)), "q3_ms": float(np.percentile(a, 75)), "n": int(a.size)}


def thread_cpus():
    """CPU each thread of this process last ran on (from /proc), and the process affinity."""
    cpus = {}
    try:
        for t in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{t}/stat") as f:
                s = f.read()
            tail = s[s.rindex(")") + 2:].split()
            cpus[int(t)] = (int(tail[36]), s[s.index("(") + 1:s.rindex(")")])
    except OSError:
        pass
    return {"threads": sorted(c for c, _ in cpus.values()), "affinity": len(os.sched_getaffinity(0))}


class Timers:
    """Accumulating wrappers (perf_counter) around instance or library attributes, reset per call."""

    def __init__(self):
        self.acc = {}
        self.on = False

    def wrap(self, obj, attr, key):
        f = getattr(obj, attr)
        me = self

        def w(*a, **k):
            if not me.on:
                return f(*a, **k)
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                me.acc[key] = me.acc.get(key, 0.0) + (time.perf_counter() - t)
        setattr(obj, attr, w)

    def take(self):
        r, self.acc = self.acc, {}
        return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--cases", default="SrTiO3-40")
    p.add_argument("--modes", default="graph,compute,ase")
    p.add_argument("--budget", type=float, default=0.5, help="seconds of timed calls per case and mode")
    p.add_argument("--min-reps", type=int, default=20)
    p.add_argument("--max-reps", type=int, default=150)
    p.add_argument("--prof-reps", type=int, default=20)
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--piece-reps", type=int, default=40)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    import numpy as np
    import turbomace
    import turbomace.ase as tase
    import turbomace.embedding as emb
    import turbomace.neighbors as nbmod
    from turbomace import _isa, next_graph_version
    from turbomace.neighbors import build_graph

    threads = int(_isa.cpu.num_threads())
    t0 = time.perf_counter()
    model = turbomace.load(MODEL, device="cpu", precision=a.precision)
    load_ms = (time.perf_counter() - t0) * 1e3
    eng = model.engine
    meta = {"threads": threads, "precision": a.precision, "isa": _isa.name, "tag": a.tag,
            "host": os.uname().nodename, "pid": os.getpid(),
            "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND",
                                                    "OMP_WAIT_POLICY", "GOMP_SPINCOUNT")}}
    T = Timers()
    T.wrap(model, "compute_graph", "compute_graph")
    T.wrap(model, "_finish", "finish")
    T.wrap(emb, "features_from_atoms", "features")
    T.wrap(tase, "features_from_atoms", "features_ase")
    T.wrap(nbmod, "build_graph", "build_graph")

    for name in a.cases.split(","):
        at = structure(name)
        n = len(at)
        periodic = bool(np.all(at.pbc))
        g, cells, pbcs = build_graph([at], model.r_max, model.species_of)
        g.version = next_graph_version()
        edges = int(len(g.sender))
        # ASE steps: K position sets within the skin (list reused, calculator recomputes every step)
        rng = np.random.default_rng(7)
        K = 8
        P = [at.positions + rng.normal(0, 0.002, at.positions.shape) for _ in range(K)]
        for mode in a.modes.split(","):
            if mode == "graph":
                def call():
                    return model.compute_graph(g, forces=True, virial=periodic)
            elif mode == "compute":
                work = at.copy()

                def call():
                    return model.compute([work], forces=True, stress=periodic)
            else:
                from turbomace.ase import TurboMACECalculator

                work = at.copy()
                calc = TurboMACECalculator(model)
                work.calc = calc
                it = [0]

                def call():
                    it[0] += 1
                    work.set_positions(P[it[0] % K])
                    return work.get_forces()
            first_t = time.perf_counter()
            call()
            first_ms = (time.perf_counter() - first_t) * 1e3
            for _ in range(5):
                call()
            # timed, unprofiled
            ts = []
            t_end = time.perf_counter() + a.budget
            while len(ts) < a.max_reps and (len(ts) < a.min_reps or time.perf_counter() < t_end):
                t = time.perf_counter()
                call()
                ts.append(time.perf_counter() - t)
            out = {"case": name, "atoms": n, "edges": edges, "mode": mode, "first_ms": first_ms,
                   "load_ms": load_ms, "unprofiled": stats(ts), "cpus": thread_cpus(), **meta}
            try:
                import ctypes

                gf = ctypes.CDLL(None).gompcount_get
                gf.argtypes = [ctypes.POINTER(ctypes.c_long)]
                buf = (ctypes.c_long * 4)()
                cnts = []
                for _ in range(5):
                    gf(buf)
                    c0 = list(buf)
                    call()
                    gf(buf)
                    cnts.append([y - x for x, y in zip(c0, buf)])
                out["gomp_per_call"] = dict(zip(("parallel", "parallel_loop", "barrier", "loop_end"),
                                                [float(st.median(c[i] for c in cnts)) for i in range(4)]))
            except (OSError, AttributeError):
                pass
            # Python pieces (wrappers cost ~0.3 us each; done on a separate set of calls)
            if mode in ("compute", "ase") and a.piece_reps > 0:
                if mode == "ase":
                    calc.neighbors = _Timed(calc.neighbors, T, "neighbors")
                    T.wrap(calc, "check_state", "check_state")
                    T.wrap(calc, "calculate", "calculate")
                T.on = True
                pieces, walls = [], []
                for _ in range(a.piece_reps):
                    T.take()
                    t = time.perf_counter()
                    call()
                    walls.append(time.perf_counter() - t)
                    pieces.append(T.take())
                keys = sorted({k for d in pieces for k in d})
                out["pieces_ms"] = {k: 1e3 * st.median(d.get(k, 0.0) for d in pieces) for k in keys}
                out["pieces_wall_ms"] = 1e3 * st.median(walls)
                T.on = False
            if not a.no_profile:
                eng.reset_profile()
                eng.set_profiling(True)
                recs = []
                for _ in range(a.prof_reps):
                    eng.reset_profile()
                    t = time.perf_counter_ns()
                    call()
                    w = (time.perf_counter_ns() - t) * 1e-6
                    r = eng.profile()
                    ops = {}
                    for op in r["ops"]:
                        ops[f"{op['name']}"] = ops.get(op["name"], 0.0) + op["forward_ms"] + op["backward_ms"]
                    fw = {}
                    bw = {}
                    for op in r["ops"]:
                        fw[op["name"]] = fw.get(op["name"], 0.0) + op["forward_ms"]
                        bw[op["name"]] = bw.get(op["name"], 0.0) + op["backward_ms"]
                    recs.append({"wall": w, "engine": r["total_ms"], "stages": dict(r["stages"]), "fwd": fw,
                                 "bwd": bw, "ncalls": r["calls"]})
                eng.set_profiling(False)
                eng.reset_profile()

                def med(f, keys):
                    return {k: st.median(f(x).get(k, 0.0) for x in recs) for k in keys}

                sk = sorted({k for x in recs for k in x["stages"]})
                ok = sorted({k for x in recs for k in x["fwd"]})
                out["profile"] = {"wall_ms": st.median(x["wall"] for x in recs),
                                  "engine_ms": st.median(x["engine"] for x in recs),
                                  "engine_calls_per_call": recs[-1]["ncalls"],
                                  "stages_ms": med(lambda x: x["stages"], sk),
                                  "fwd_ms": med(lambda x: x["fwd"], ok), "bwd_ms": med(lambda x: x["bwd"], ok),
                                  "n": len(recs)}
            print("R " + json.dumps(out), flush=True)


class _Timed:
    """Delegating timer for the calculator's SkinGraphBuilder (callable object)."""

    def __init__(self, inner, T, key):
        self._inner, self._T, self._key = inner, T, key

    def __call__(self, *a, **k):
        t = time.perf_counter()
        try:
            return self._inner(*a, **k)
        finally:
            self._T.acc[self._key] = self._T.acc.get(self._key, 0.0) + (time.perf_counter() - t)

    def __getattr__(self, n):
        return getattr(self._inner, n)


if __name__ == "__main__":
    main()

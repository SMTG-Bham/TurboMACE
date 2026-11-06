"""One CPU benchmark case in a fresh process (plan rows P1, S1, K9, U1, F3, F4). Appends one JSON record.

Packages: tm (TurboMACE), mt (mace-torch/e3nn), sx-cap / sx-thr (Symmetrix-XL, Kokkos-OpenMP profiles).
Threads come from OMP_NUM_THREADS (set by the caller, never OMP_PROC_BIND/PLACES)."""
import argparse, json, os, resource, statistics, sys, threading, time, platform, subprocess
T0 = time.perf_counter()
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
R = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE"
MODELS = {  # key: (mace-torch model, tmace file, sx json or None)
    "omat0": (f"{R}/models/mace-omat-0-medium.model", f"{R}/omat.tmace", f"{R}/sxl/omat.json"),
    "mpa0": (f"{R}/models/mace-mpa-0-medium.model", f"{R}/models/mpa0.tmace", None),
    "off23s": (f"{R}/models/MACE-OFF23_small.model", f"{R}/models/off_small.tmace", None),
    "off23m": (f"{R}/models/MACE-OFF23_medium.model", f"{R}/models/off_medium.tmace", None),
}
REPEATS = {5: (1, 1, 1), 40: (2, 2, 2), 135: (3, 3, 3), 200: (5, 4, 2), 320: (4, 4, 4), 625: (5, 5, 5),
           1000: (5, 5, 8), 2000: (10, 8, 5), 4000: (10, 10, 8), 8000: (16, 10, 10), 10000: (20, 10, 10), 98415: (27, 27, 27), 1080: (6, 6, 6)}
REFDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")
CAP_GB = float(os.environ.get("BENCH_RSS_CAP_GB", "150"))


def structure(kind, atoms):
    import numpy as np
    from ase import Atoms
    if kind == "srtio3":
        a = 3.905
        cell = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                     cell=[a, a, a], pbc=True)
        at = cell.repeat(REPEATS[atoms])
    elif kind == "water":
        from ase.build import molecule
        n = atoms // 3
        m = molecule("H2O"); m.center()
        side = round(n ** (1 / 3) + 0.49)
        rng = np.random.default_rng(3)
        parts = []
        for i in range(side):
            for j in range(side):
                for k in range(side):
                    if len(parts) >= n: break
                    w = m.copy(); w.rotate(rng.uniform(0, 360), rng.normal(size=3)); w.translate((3.1 * i, 3.1 * j, 3.1 * k)); parts.append(w)
        at = sum(parts[1:], parts[0]); at.set_cell([3.1 * side] * 3); at.set_pbc(True)
    elif kind == "slab":  # SrTiO3 slab, 2 cells thick, vacuum along z (periodic box)
        nx = int(round((atoms / 10) ** 0.5)); assert 10 * nx * nx == atoms, atoms
        a = 3.905
        cell = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                     cell=[a, a, a], pbc=True)
        at = cell.repeat((nx, nx, 2)); at.center(vacuum=8.0, axis=2); at.pbc = True
    elif kind == "triclinic":  # bulk SrTiO3 with a sheared cell (angles about 81-84 deg)
        a = 3.905
        cell = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                     cell=[a, a, a], pbc=True)
        at = cell.repeat(REPEATS[atoms])
        M = np.array([[1, 0, 0], [0.15, 1, 0], [0.1, 0.1, 1.0]])
        at.set_cell(np.asarray(at.cell) @ M.T, scale_atoms=True)
    elif kind == "droplet":  # n water molecules closest to the centre of a lattice, in a vacuum box (molecule in a box)
        from ase.build import molecule
        n = atoms // 3; assert 3 * n == atoms
        m = molecule("H2O"); m.center()
        rng = np.random.default_rng(3)
        side = int(np.ceil(n ** (1 / 3))) + 2
        c0 = 3.1 * (side - 1) / 2
        pts = sorted(((i, j, k) for i in range(side) for j in range(side) for k in range(side)),
                     key=lambda p: (3.1 * p[0] - c0) ** 2 + (3.1 * p[1] - c0) ** 2 + (3.1 * p[2] - c0) ** 2)[:n]
        parts = []
        for (i, j, k) in pts:
            w = m.copy(); w.rotate(rng.uniform(0, 360), rng.normal(size=3)); w.translate((3.1 * i, 3.1 * j, 3.1 * k)); parts.append(w)
        at = sum(parts[1:], parts[0]); at.set_cell([1, 1, 1]); at.center(vacuum=12.0); at.pbc = True
    else:
        raise ValueError(kind)
    at.rattle(0.05, seed=1)
    return at


def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True); ap.add_argument("--pkg", required=True)
    ap.add_argument("--model", default="omat0"); ap.add_argument("--prec", default="fp64")
    ap.add_argument("--atoms", type=int, default=216); ap.add_argument("--struct", default="srtio3")
    ap.add_argument("--scope", default="ase"); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--samples", type=int, default=12); ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--budget", type=float, default=100.0, help="seconds of timed calls to aim for")
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--tm-source", default="tmace"); ap.add_argument("--make-ref", action="store_true")
    ap.add_argument("--no-fid", action="store_true")
    a = ap.parse_args()
    nthr = int(os.environ.get("OMP_NUM_THREADS", "0"))
    aff = len(os.sched_getaffinity(0))
    print(f"affinity={aff} OMP_NUM_THREADS={nthr} pkg={a.pkg} model={a.model} atoms={a.atoms} prec={a.prec}", flush=True)
    rec = {"row": a.row, "package": a.pkg, "model": a.model, "device": "IceLake", "precision": a.prec,
           "structure": a.struct, "atoms": a.atoms, "batch": 1, "outputs": "efs", "scope": a.scope,
           "threads": a.threads, "status": "ok", "reason": "", "tag": a.tag, "metric": {}, "samples": 0, "fidelity": {},
           "provenance": {"host": platform.node(), "affinity_count": aff, "omp_num_threads": nthr,
                          "env": {k: v for k, v in os.environ.items() if k.startswith("TM_") or k.startswith("OMP_") or k.startswith("SYMMETRIX_")},
                          "date": time.strftime("%Y-%m-%d %H:%M:%S")}}
    done = {"v": False}

    def emit(r):
        r["metric"]["peak_rss_mb"] = r["metric"].get("peak_rss_mb", rss_mb())
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "a") as f: f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def watch():
        while not done["v"]:
            try:
                rs = int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
            except Exception: rs = 0
            if rs > CAP_GB:
                rec["status"] = "oom"; rec["reason"] = f"RSS exceeded cap {CAP_GB} GB (watchdog); host has 256 GB shared"
                rec["metric"]["peak_rss_mb"] = rs * 1000
                emit(rec); os._exit(3)
            time.sleep(0.4)
    threading.Thread(target=watch, daemon=True).start()
    try:
        run(a, rec, emit); done["v"] = True
    except MemoryError as e:
        rec["status"] = "oom"; rec["reason"] = f"MemoryError {e}"; emit(rec)
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["status"] = "failed"; msg = f"{type(e).__name__}: {e}"[:500]
        rec["reason"] = msg
        if "out of memory" in msg.lower() or "alloc" in msg.lower() and "bad" in msg.lower(): rec["status"] = "oom"
        emit(rec)


def run(a, rec, emit):
    import numpy as np
    sc = a.scope
    t = time.perf_counter()
    atoms = structure(a.struct, a.atoms)
    assert len(atoms) == a.atoms, (len(atoms), a.atoms)
    mt_path, tm_path, sx_path = MODELS[a.model]
    f32 = a.prec == "fp32"
    setup = {}
    tload = time.perf_counter()
    if a.pkg == "tm":
        import turbomace, turbomace._core as core
        import torch
        setup["import_s"] = time.perf_counter() - tload
        t1 = time.perf_counter()
        if a.tm_source == "model":
            from turbomace.export.mace_export import export_model
            m0 = torch.load(mt_path, map_location="cpu", weights_only=False).double().eval()
            prog = export_model(m0); setup["export_s"] = time.perf_counter() - t1
            t1 = time.perf_counter()
        else:
            prog = tm_path
        model = turbomace.load(prog, device="cpu", precision=a.prec)
        setup["load_s"] = time.perf_counter() - t1
        used = core.num_threads(); rec["provenance"]["engine_threads"] = used
        if sc == "graph":
            from turbomace.neighbors import build_graph
            graph, _, _ = build_graph([atoms], model.r_max, model.species_of, backend="native")
            graph.version = -1
            def ev(at=None):
                r = model.compute_graph(graph, forces=True, virial=True)
                return r
            def getefs(r):
                return float(np.sum(r.energy)) if hasattr(r, "energy") else None, None, None
        else:
            from turbomace.ase import TurboMACECalculator
            calc = TurboMACECalculator(model)
    elif a.pkg == "mt":
        import torch
        from mace.calculators import MACECalculator
        setup["import_s"] = time.perf_counter() - tload
        torch.set_num_threads(a.threads)
        t1 = time.perf_counter()
        m = torch.load(mt_path, map_location="cpu", weights_only=False)
        m = m.float() if f32 else m.double()
        calc = MACECalculator(models=m.eval(), device="cpu", default_dtype="float32" if f32 else "float64")
        setup["load_s"] = time.perf_counter() - t1
        used = torch.get_num_threads(); rec["provenance"]["engine_threads"] = used
    elif a.pkg in ("sx-cap", "sx-thr"):
        if sx_path is None:
            sx_path = None
        t1 = time.perf_counter()
        from symmetrix import Symmetrix
        setup["import_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        if sx_path is None:
            sx_path = extract_sx(mt_path, atoms, setup)
            t1 = time.perf_counter()
        calc = Symmetrix(sx_path, dtype="float32" if f32 else "float64", use_kokkos=True,
                         execution_profile="capacity" if a.pkg == "sx-cap" else "speed")
        setup["load_s"] = time.perf_counter() - t1
        used = int(os.environ.get('OMP_NUM_THREADS', '0'))
    else:
        raise ValueError(a.pkg)
    rec["provenance"]["setup"] = setup
    print("setup", setup, flush=True)

    def efs_calc(at):
        at.calc = calc
        e = float(at.get_potential_energy()); f = np.array(at.get_forces()); s = np.array(at.get_stress())
        return e, f, s

    if a.pkg == "tm" and sc == "graph":
        def call():
            return ev()
        def efs():
            r = model.compute_graph(graph, forces=True, virial=True)
            return r
    else:
        def call():
            at.positions += 0.002 * rng.normal(size=at.positions.shape)
            at.get_potential_energy(); at.get_forces(); at.get_stress()
    rng = np.random.default_rng(0)
    at = atoms.copy()
    at.calc = None
    if not (a.pkg == "tm" and sc == "graph"):
        at.calc = calc
    # first call (also fidelity evaluation)
    t1 = time.perf_counter()
    if a.pkg == "tm" and sc == "graph":
        r = model.compute_graph(graph, forces=True, virial=True)
        e, f, s = tm_graph_efs(r, atoms)
    else:
        e, f, s = efs_calc(at)
    setup["first_call_s"] = time.perf_counter() - t1
    setup["total_to_first_call_s"] = time.perf_counter() - T0
    rec["provenance"]["setup"] = setup
    rec["metric"]["first_call_s"] = setup["first_call_s"]
    print("first call", setup["first_call_s"], "rss MB", rss_mb(), flush=True)
    # fidelity
    os.makedirs(REFDIR, exist_ok=True)
    key = f"{a.model}_{a.struct}_{a.atoms}"
    refmt, reftm = f"{REFDIR}/mt_{key}.npz", f"{REFDIR}/tm_{key}.npz"
    if a.make_ref or (a.pkg == "mt" and not f32 and not os.path.exists(refmt) and not a.no_fid):
        np.savez(refmt, e=e, f=f, s=s)
    if a.pkg == "tm" and not f32 and sc == "ase" and not os.path.exists(reftm):
        np.savez(reftm, e=e, f=f, s=s)
    if not a.no_fid:
        ref, refname = None, ""
        for p, n in ((refmt, "mt-fp64"), (reftm, "tm-fp64")):
            if os.path.exists(p): ref, refname = np.load(p), n; break
        if ref is None:
            rec["fidelity"] = {"ok": None, "ref": "none"}
        else:
            E = abs(e - float(ref["e"])) / a.atoms; F = float(np.abs(f - ref["f"]).max()); S = float(np.abs(s - ref["s"]).max())
            lim = (1e-5, 1e-3, 1e-5) if f32 else (1e-6, 1e-4, 1e-6)
            rec["fidelity"] = {"E": E, "F": F, "S": S, "ok": bool(E < lim[0] and F < lim[1] and S < lim[2]),
                               "ref": refname, "E_unit": "eV/atom", "F_unit": "eV/A", "S_unit": "eV/A^3"}
    if a.make_ref or a.samples == 0:
        emit(rec); return
    # warm-up and timing
    ts = []
    cpu0 = time.process_time(); w0 = time.perf_counter()
    for _ in range(a.warmup):
        tt = time.perf_counter(); call(); ts.append(time.perf_counter() - tt)
    est = max(ts) if ts else 1.0
    n = max(3, min(a.samples, int(a.budget / est)))
    rec["provenance"]["note"] = "" if n >= min(10, a.samples) else f"only {n} samples: call too slow ({est:.1f} s)"
    ts = []
    cpu0 = time.process_time(); w0 = time.perf_counter()
    for _ in range(n):
        tt = time.perf_counter(); call(); ts.append(time.perf_counter() - tt)
    wall = time.perf_counter() - w0; cpu = time.process_time() - cpu0
    rec["provenance"]["cpu_util_threads"] = cpu / wall
    med = statistics.median(ts)
    rec["samples"] = n
    rec["metric"].update({"atom_steps_per_s": a.atoms / med, "ms_per_call": med * 1e3, "ms_min": min(ts) * 1e3,
                          "ms_max": max(ts) * 1e3, "ms_all": [round(x * 1e3, 3) for x in ts], "peak_rss_mb": rss_mb()})
    print(f"median {med*1e3:.2f} ms  {a.atoms/med:.0f} atom-steps/s  cpu_util={cpu/wall:.1f}", flush=True)
    emit(rec)


def tm_graph_efs(r, atoms):
    import numpy as np
    e = float(np.sum(r["energy"])); f = np.asarray(r["forces"]).reshape(-1, 3)
    d = np.asarray(r["dE_dstrain"]).reshape(3, 3) / atoms.get_volume()
    s = np.array([d[0, 0], d[1, 1], d[2, 2], d[1, 2], d[0, 2], d[0, 1]])
    return e, f, s


def extract_sx(mt_path, atoms, setup):
    import glob, shutil, tempfile, torch
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sxcache"); os.makedirs(cache, exist_ok=True)
    out = f"{cache}/{os.path.basename(mt_path)}.json"
    if os.path.exists(out): return out
    t = time.perf_counter()
    zs = sorted(set(int(z) for z in atoms.numbers))
    exe = os.path.join(os.path.dirname(sys.executable), "symmetrix_extract_mace")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        subprocess.run([exe, "--model", mt_path, "--atomic-numbers", *map(str, zs)], cwd=tmp, check=True, capture_output=True, text=True)
        shutil.copy(glob.glob(tmp + "/*.json")[0], out)
    setup["extract_s"] = time.perf_counter() - t
    return out


if __name__ == "__main__":
    main()

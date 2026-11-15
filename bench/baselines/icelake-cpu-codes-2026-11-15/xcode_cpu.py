"""CPU comparison of TurboMACE with mace-torch and Symmetrix-XL, one case per fresh process (#318).

Every package is used through its public API as an installed black box: TurboMACE (``turbomace.load``, the ASE
calculator), mace-torch (``MACECalculator`` and its model's forward on a prebuilt batch) and Symmetrix-XL
(``symmetrix.Symmetrix`` ASE calculator, Kokkos, on a JSON model extracted earlier by its own
``symmetrix_extract_mace``). MACE-OMAT-0 medium on rattled cubic SrTiO3 (``bench.structures.perovskite``),
energy, forces and stress.

Scopes: ``ase`` (calculator call after a fresh 2 mA displacement each step; all three packages) and ``graph``
(TurboMACE ``compute_graph`` on a cached graph; mace-torch forward on a prebuilt batch; Symmetrix has no graph
entry point).

    python xcode_cpu.py --pkg tm|mt|sxc|sxs --prec fp64|fp32 --cells 3 --scope ase --out rows.jsonl --dump dir

Before timing, each process evaluates the unperturbed structure and writes energy, forces and stress to
``dump/<pkg>-<scope>-<prec>-<atoms>.npz``; ``--check`` compares every dump with the mace-torch fp64 one.
"""

import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

import numpy as np

P = Path("<project>")
MT_MODEL = P / "models/mace-omat-0-medium.model"
TM_MODEL = P / "omat.tmace"
SX_MODEL = P / "TurboMACE/bench/plan/cache/sxjson012/omat0.json"
TOL = {"fp32": (1e-3, 5e-3, 5e-4), "fp64": (1e-6, 1e-6, 1e-6)}  # E/atom eV, max |dF| eV/A, max |dS| eV/A^3


def structure(cells):
    sys.path.insert(0, str(Path(os.environ["TM_ROOT"])))
    from bench.structures import perovskite
    return perovskite(cells, seed=0)


def steps_for(n, pkg):
    if n <= 400:
        return 20, 5
    if n <= 2000:
        return 10, 3
    return (3, 1) if pkg == "mt" else (5, 2)


def ase_calc(pkg, prec):
    if pkg == "tm":
        import turbomace
        from turbomace.ase import TurboMACECalculator
        return TurboMACECalculator(turbomace.load(str(TM_MODEL), device="cpu", precision=prec))
    if pkg == "mt":
        import torch
        from mace.calculators import MACECalculator
        m = torch.load(str(MT_MODEL), map_location="cpu", weights_only=False)
        m = m.float() if prec == "fp32" else m.double()
        return MACECalculator(models=m, device="cpu", default_dtype="float32" if prec == "fp32" else "float64")
    from symmetrix import Symmetrix
    return Symmetrix(str(SX_MODEL), dtype="float32" if prec == "fp32" else "float64", use_kokkos=True,
                     execution_profile="capacity" if pkg == "sxc" else "speed")


def graph_call(pkg, prec, at):
    """(call, result) on a cached graph / prebuilt batch."""
    if pkg == "tm":
        import turbomace
        from turbomace import next_graph_version
        from turbomace.neighbors import build_graph
        model = turbomace.load(str(TM_MODEL), device="cpu", precision=prec)
        g, _, _ = build_graph([at], model.r_max, model.species_of)
        g.version = next_graph_version()

        def call():
            return model.compute_graph(g, forces=True, virial=True)

        def result():
            r = call()
            vol = at.get_volume()
            return (float(np.atleast_1d(r["energy"])[0]), np.asarray(r["forces"]),
                    np.asarray(r["dE_dstrain"]).reshape(-1, 3, 3)[0] / vol)
        return call, result
    if pkg == "mt":
        import torch
        from mace import data as mace_data
        from mace.tools import torch_geometric
        from mace.calculators import MACECalculator
        m = torch.load(str(MT_MODEL), map_location="cpu", weights_only=False)
        m = m.float() if prec == "fp32" else m.double()
        calc = MACECalculator(models=m, device="cpu", default_dtype="float32" if prec == "fp32" else "float64")
        cfg = mace_data.config_from_atoms(at)
        d = mace_data.AtomicData.from_config(cfg, z_table=calc.z_table, cutoff=calc.r_max, heads=calc.available_heads)
        dt = torch.float32 if prec == "fp32" else torch.float64
        batch = {k: (v.to(dt) if torch.is_tensor(v) and torch.is_floating_point(v) else v)
                 for k, v in torch_geometric.Batch.from_data_list([d]).to("cpu").to_dict().items()}
        model = calc.models[0]

        def call():
            return model(batch, compute_force=True, compute_stress=True, training=False)

        def result():
            r = call()
            return (float(r["energy"][0]), r["forces"].detach().double().numpy(),
                    r["stress"][0].detach().double().numpy())
        return call, result
    raise SystemExit("Symmetrix-XL has no graph entry point")


def voigt_to_3x3(s):
    s = np.asarray(s, dtype=float)
    if s.shape == (3, 3):
        return s
    xx, yy, zz, yz, xz, xy = s
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    at = structure(args.cells)
    n = len(at)
    steps, warm = steps_for(n, args.pkg)
    t0 = time.perf_counter()
    if args.scope == "ase":
        calc = ase_calc(args.pkg, args.prec)
        a = at.copy()
        a.calc = calc
        setup_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        e = float(a.get_potential_energy())
        f = np.array(a.get_forces())
        s = voigt_to_3x3(a.get_stress())
        first_s = time.perf_counter() - t1
        base = a.positions.copy()
        rng = np.random.default_rng(0)
        disp = [2e-3 * rng.normal(size=base.shape) for _ in range(warm + steps)]
        ts = []
        for i, d in enumerate(disp):
            a.positions = base + d
            tb = time.perf_counter()
            a.get_potential_energy()
            a.get_forces()
            a.get_stress()
            if i >= warm:
                ts.append(time.perf_counter() - tb)
    else:
        call, result = graph_call(args.pkg, args.prec, at)
        setup_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        e, f, s = result()
        first_s = time.perf_counter() - t1
        for _ in range(warm):
            call()
        ts = []
        for _ in range(steps):
            tb = time.perf_counter()
            call()
            ts.append(time.perf_counter() - tb)
    Path(args.dump).mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.dump) / f"{args.pkg}-{args.scope}-{args.prec}-{n}.npz", e=e, f=f, s=s, n=n)
    med = statistics.median(ts)
    vers = {}
    for name in ("turbomace", "mace", "symmetrix", "torch", "ase", "numpy"):
        try:
            mod = __import__(name)
            vers[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    row = dict(pkg=args.pkg, scope=args.scope, precision=args.prec, atoms=n, threads=args.threads, tag=args.tag,
               median_ms=med * 1e3, min_ms=min(ts) * 1e3, max_ms=max(ts) * 1e3, samples=len(ts),
               atom_steps_per_s=n / med, setup_s=setup_s, first_call_s=first_s, energy=e,
               host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), python=platform.python_version(),
               versions=vers, omp=os.environ.get("OMP_NUM_THREADS"), places=os.environ.get("OMP_PLACES"),
               bind=os.environ.get("OMP_PROC_BIND"), affinity_cpus=len(os.sched_getaffinity(0)))
    with open(args.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print("ROW", json.dumps(row), flush=True)


def check(args):
    out = []
    for p in sorted(Path(args.dump).glob("*.npz")):
        pkg, scope, prec, n = p.stem.split("-")
        ref = Path(args.dump) / f"mt-ase-fp64-{n}.npz"
        if not ref.exists():
            continue
        a, r = np.load(p), np.load(ref)
        de = abs(float(a["e"]) - float(r["e"])) / int(n)
        df = float(np.max(np.abs(a["f"] - r["f"])))
        # graph scope: energy and forces only (the stress conventions of the raw outputs differ)
        ds = float(np.max(np.abs(voigt_to_3x3(a["s"]) - voigt_to_3x3(r["s"])))) if scope == "ase" else float("nan")
        tol = TOL[prec]
        ok = de <= tol[0] and df <= tol[1] and (scope != "ase" or ds <= tol[2])
        out.append(dict(pkg=pkg, scope=scope, precision=prec, atoms=int(n), dE_atom=de, dF_max=df, dS_max=ds, ok=ok))
        print(f"FID {pkg:3s} {scope:5s} {prec} {n:>6s} dE/atom {de:.2e} dF {df:.2e} dS {ds:.2e} {'ok' if ok else 'FAIL'}")
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", choices=("tm", "mt", "sxc", "sxs"))
    ap.add_argument("--prec", choices=("fp64", "fp32"))
    ap.add_argument("--cells", type=int)
    ap.add_argument("--scope", choices=("ase", "graph"), default="ase")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check(a) if a.check else run(a)

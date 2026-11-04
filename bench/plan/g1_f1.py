"""F1: accuracy against speed. Variants of the same MACE-OMAT-0 medium call on rattled SrTiO3 (135 and 1080 atoms,
energy+forces+stress, graph scope except Symmetrix): precision, spline tolerance, tiling, graph replay, TF32.
Every record carries the error against mace-torch fp64 (``fidelity``) and ms/call. Run: python -m bench.plan.g1_f1"""
import sys
from bench.plan.common import append, ref_path, run_case, atoms_of

MODEL = "omat0"


def case(pkg, prec, spec, variant=None, scope="graph"):
    n = atoms_of("srtio3", spec)
    return dict(row="F1", package=pkg, model=MODEL, device="A100-80", precision=prec, structure="srtio3", spec=spec,
                atoms=n, batch=1, outputs="efs", scope="ase" if pkg.startswith("sx") else scope, threads=None,
                variant=variant or {})


def go(c):
    if not ref_path(c).exists():
        r = run_case({**c, "package": "ref", "precision": "fp64", "scope": "graph", "variant": {}}, 900)
        print("ref", c["atoms"], r["status"], flush=True)
    rec = run_case(c, 1800)
    m = rec.get("metric") or {}
    print(f"F1 {c['package']:8s} {c['precision']} n={c['atoms']:<5d} {c['variant']} {rec['status']:11s} "
          f"{m.get('ms_per_call', 0):8.3f} ms fid={rec.get('fidelity')} {rec['reason'][:100]}", flush=True)
    append(rec)


for spec in (3, 6):
    for prec in ("fp64", "fp32"):
        if spec == 6:
            for tol in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
                go(case("tm", prec, spec, {"spline_tol": tol}))
            go(case("tm", prec, spec, {"graph": 0}))
            go(case("tm", prec, spec, {"graph": 1}))
            go(case("tm", prec, spec, {"tile": 256}))
        else:
            go(case("tm", prec, spec, {"spline_tol": 1e-7}))
        go(case("tm", prec, spec, {"radial": "exact"}))
        go(case("mt", prec, spec))
        go(case("mt-cueq", prec, spec))
        for pkg in ("sx-cap", "sx-thr"):
            go(case(pkg, prec, spec))
    go(case("mt", "fp32", spec, {"tf32": True}))
    go(case("mt-cueq", "fp32", spec, {"tf32": True}))
    for pkg in ("mt", "mt-cueq"):  # no half-precision path exists
        c = case(pkg, "bf16", spec)
        c["variant"] = {"dtype": "bf16"}
        append({**{k: c[k] for k in ("row", "package", "model", "device", "precision", "structure", "spec", "atoms", "batch", "outputs", "scope", "variant")},
                "status": "unsupported", "reason": "mace-torch 0.3.17 / cuEquivariance 0.11.1 expose only float32 and float64 "
                "as default_dtype for a MACE model; no BF16/FP16 path", "metric": None, "samples": 0, "fidelity": None, "provenance": {}})

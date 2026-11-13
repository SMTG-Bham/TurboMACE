"""Driver rows of the competitor matrix (``bench/baselines/compete-2026-11``): D1 (MD throughput) and D4 (mixed-size
relaxation with refill), TurboMACE against torch-sim (mace-torch ``MaceModel``) and torch-sim driving TurboMACE.

    TM_BENCH_OUT=<dir> python -m bench.plan.compete_drv d1 d4      (inside the tm env)

Same worker and record schema as ``bench.plan.drv`` (one fresh process per case); trimmed from the plan's ``g1_drv.py``.
"""
import sys

from bench.plan.common import OUT_DIR, append, atoms_of, ref_path, run_case
from bench.plan.records import read_jsonl

MODEL = "omat0"


def case(row, pkg, spec, variant, prec="fp32", scope="md", batch=1):
    return dict(row=row, package=pkg, model=MODEL, device="A100-80", precision=prec, structure="srtio3", spec=spec,
                atoms=atoms_of("srtio3", spec) if spec else 0, batch=batch, outputs="efs", scope=scope, threads=None,
                variant=variant, module="bench.plan.drv")


def done(c):
    f = OUT_DIR / f"{c['row']}-{c['package']}.jsonl"
    if not f.exists():
        return None
    for r in read_jsonl(f, skip_blank=False):
        if (r.get("precision"), r.get("atoms"), r.get("variant"), r.get("scope")) == (c["precision"], c["atoms"], c["variant"], c["scope"]) \
                and r["status"] in ("ok", "oom", "unsupported"):
            return r
    return None


def go(c, timeout=3600):
    r0 = done(c)
    if r0:
        print("skip (done)", c["row"], c["package"], c["atoms"], c["variant"], flush=True)
        return r0
    if c["atoms"] and c["atoms"] <= 3000 and not ref_path(c).exists():
        r = run_case({**c, "package": "ref", "precision": "fp64", "scope": "graph", "variant": {}, "module": "bench.plan.common"}, 900)
        print("ref", c["atoms"], r["status"], flush=True)
    rec = run_case(c, timeout)
    m = rec.get("metric") or {}
    print(f"{c['row']} {c['package']:7s} {c['precision']} n={c['atoms']:<6d} {c['variant']} {rec['status']:11s} "
          f"{m.get('atom_steps_per_s', 0):11.4g} at-st/s {m.get('ms_per_call', 0):9.3f} ms fid={(rec.get('fidelity') or {}).get('ok')} "
          f"{rec['reason'][:140]}", flush=True)
    append(rec)
    return rec


def d1(pkgs=("tm", "ts-tm", "ts-mt")):
    """MD throughput: NVE and Langevin at 1080 and 98,415 atoms (fp32)."""
    for pkg in pkgs:
        dead = set()
        for spec in [6, 27]:
            for e in ["nve", "nvt_langevin"]:
                if e in dead:
                    continue
                r = go(case("D1", pkg, spec, {"ensemble": e}))
                if r["status"] in ("oom", "failed"):
                    dead.add(e)


def d4():
    """500 structures of 2-120 atoms, L-BFGS + cell, fmax 0.05: TurboMACE policies against torch-sim's own."""
    v = dict(optimizer="lbfgs", cell=True, fmax=0.05, n=500, repeats=1, max_atoms=120)
    for pol in ["serial", "static32", "eager", "auto"]:
        go(case("D4", "tm", 0, {**v, "policy": pol}))
    for pkg in ["ts-tm", "ts-mt"]:
        go(case("D4", pkg, 0, {**v, "policy": "default"}))


def ts_cueq():
    """#123: torch-sim with mace-torch on cuEquivariance (``ts-mt-cueq13``), the D1 and D4 rows of ``ts-mt``."""
    d1(("ts-mt-cueq13",))
    go(case("D4", "ts-mt-cueq13", 0, dict(optimizer="lbfgs", cell=True, fmax=0.05, n=500, repeats=1, max_atoms=120,
                                          policy="default")))


if __name__ == "__main__":
    for g in sys.argv[1:]:
        globals()[g]()

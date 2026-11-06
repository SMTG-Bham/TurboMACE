"""Run driver rows through bench.plan.drv: python -m bench.plan.g1_drv <group> ...  (groups: d1 d2 d3a d3b d3c d4 u2)"""
import sys
from bench.plan.common import append, atoms_of, ref_path, run_case
from bench.plan.records import read_jsonl

MODEL = "omat0"


def case(row, pkg, spec, variant, prec="fp32", scope="md", batch=1):
    return dict(row=row, package=pkg, model=MODEL, device="A100-80", precision=prec, structure="srtio3", spec=spec,
                atoms=atoms_of("srtio3", spec) if spec else 0, batch=batch, outputs="efs", scope=scope, threads=None,
                variant=variant, module="bench.plan.drv")


def done(c):
    from bench.plan.common import OUT_DIR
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


def md_rows(row, specs, ens, pkgs, prec="fp32"):
    for pkg in pkgs:
        dead = set()
        for spec in specs:
            for e in ens:
                if (e,) in dead:
                    continue
                r = go(case(row, pkg, spec, {"ensemble": e}, prec))
                if r["status"] in ("oom", "failed"):
                    dead.add((e,))


PK = ["tm", "ts-tm", "ts-mt", "ase-tm", "ase-mt"]


def d1():
    md_rows("D1", [6, 12, 27], ["nve", "nvt_langevin", "nvt_bussi", "npt_bussi"], PK)
    md_rows("D1", [6, 12], ["nve"], ["tm", "ts-mt"], "fp64")
    md_rows("D1", [6], ["npt_langevin"], ["tm", "ts-tm", "ts-mt"])


def d1fix():
    md_rows("D1", [6, 12, 27], ["npt_bussi"], ["ts-tm"])


def d2():
    md_rows("D2", [3, 6, 12, 27], ["nve", "nvt_langevin"], ["tm", "ts-tm", "ts-mt"])
    md_rows("D2", [6, 12], ["npt_bussi"], ["tm", "ts-tm"])


def relax_group(row, n, pkgs, opts, cells, fmax, reps, pol="default", max_atoms=40, timeout=3600):
    for pkg in pkgs:
        for opt in opts:
            for cell in cells:
                v = dict(optimizer=opt, cell=cell, fmax=fmax, n=n, repeats=reps, policy=pol, max_atoms=max_atoms)
                go(case(row, pkg, 0, v), timeout)


def d3a():
    relax_group("D3", 100, ["tm", "ts-tm", "ts-mt", "ase-tm", "ase-mt"], ["lbfgs", "fire", "fire2", "bfgs"], [True, False], 0.05, 3)


def d3b():
    relax_group("D3", 1000, ["tm", "ts-tm", "ts-mt"], ["lbfgs", "fire", "fire2", "bfgs"], [True, False], 0.05, 1)
    relax_group("D3", 1000, ["tm", "ts-tm", "ts-mt"], ["lbfgs"], [True], 0.01, 1)


def d3c():
    relax_group("D3", 10000, ["tm", "ts-tm"], ["lbfgs"], [True, False], 0.05, 1, timeout=5400)
    relax_group("D3", 10000, ["ts-mt"], ["lbfgs"], [False], 0.05, 1, timeout=7200)


def d4():
    for pol in ["serial", "static32", "eager", "auto", "refill0.5", "static8"]:
        go(case("D4", "tm", 0, dict(optimizer="lbfgs", cell=True, fmax=0.05, n=500, repeats=1, policy=pol, max_atoms=120)))
    for pkg in ["ts-tm", "ts-mt"]:
        for pol in ["serial", "static32", "default"]:
            go(case("D4", pkg, 0, dict(optimizer="lbfgs", cell=True, fmax=0.05, n=500, repeats=1, policy=pol, max_atoms=120)))


def u2():
    sizes = [2, 4, 8, 16]
    variants = {"tm": {}, "tm-d3": {"dispersion": {"model": "d3", "method": "pbe", "atm": False}},
                "tm-d3-atm": {"dispersion": {"model": "d3", "method": "pbe", "atm": True}},
                "tm-d4": {"dispersion": {"model": "d4", "method": "pbe", "atm": False}},
                "tm-d4-atm": {"dispersion": {"model": "d4", "method": "pbe", "atm": True}}}
    for scope in ("e2e", "ase"):
        for name, v in variants.items():
            for s in sizes:
                c = case("U2", "tm", s, {**v, "name": name}, scope=scope)
                go(c)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        globals()[g]()

"""D1 CPU: MD throughput in a fresh process. drivers: tm_md (turbomace.md.md), ase_tm (ASE dynamics + TurboMACECalculator),
ase_sx (ASE dynamics + Symmetrix calculator). Per-step cost from two timed runs of N and 2N steps (difference removes setup)."""
import argparse, json, os, platform, time, resource
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
from cpu_case import structure, MODELS, extract_sx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True); ap.add_argument("--ens", default="nve")
    ap.add_argument("--prec", default="fp64"); ap.add_argument("--atoms", type=int, default=1000)
    ap.add_argument("--model", default="omat0"); ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--dt", type=float, default=1.0); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skin", type=float, default=0.5); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--struct", default="srtio3")
    a = ap.parse_args()
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    f32 = a.prec == "fp32"
    mt_path, tm_path, sx_path = MODELS[a.model]
    atoms = structure(a.struct, a.atoms)
    rec = {"row": "D1", "package": {"tm_md": "tm", "ase_tm": "ase-tm", "ase_sx": "ase-sx"}[a.driver], "model": a.model,
           "device": "IceLake", "precision": a.prec, "structure": a.struct, "atoms": a.atoms, "batch": 1, "outputs": "efs",
           "scope": "md", "threads": a.threads, "status": "ok", "reason": "", "tag": a.tag, "metric": {}, "samples": 0,
           "fidelity": {}, "ensemble": a.ens, "driver": a.driver, "dt_fs": a.dt, "steps": a.steps,
           "provenance": {"host": platform.node(), "affinity_count": len(os.sched_getaffinity(0)),
                          "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "0")), "date": time.strftime("%Y-%m-%d %H:%M:%S")}}
    try:
        N = a.steps
        MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(0))
        if a.driver == "tm_md":
            import turbomace
            from turbomace.md import NVE, NVT, Langevin, md
            model = turbomace.load(tm_path, device="cpu", precision=a.prec)
            ens = {"nve": NVE(), "langevin": NVT(Langevin(friction=0.01))}[a.ens]
            kw = dict(ensemble=ens, temperature=300.0, timestep=a.dt, skin=a.skin, log_interval=max(1, N), return_stats=True)
            t = time.perf_counter(); md(atoms, model, steps=3, **kw); rec["metric"]["warm_s"] = time.perf_counter() - t
            t = time.perf_counter(); _, st1 = md(atoms, model, steps=N, **kw); t1 = time.perf_counter() - t
            t = time.perf_counter(); _, st2 = md(atoms, model, steps=2 * N, **kw); t2 = time.perf_counter() - t
            rec["metric"]["rebuilds_2N"] = getattr(st2, "rebuilds", None)
        else:
            if a.driver == "ase_tm":
                import turbomace
                from turbomace.ase import TurboMACECalculator
                calc = TurboMACECalculator(turbomace.load(tm_path, device="cpu", precision=a.prec))
            else:
                from symmetrix import Symmetrix
                sp = sx_path or extract_sx(mt_path, atoms, {})
                calc = Symmetrix(sp, dtype="float32" if f32 else "float64", use_kokkos=True, execution_profile="speed")
            atoms.calc = calc
            if a.ens == "nve":
                from ase.md.verlet import VelocityVerlet
                dyn = VelocityVerlet(atoms, a.dt * units.fs)
            else:
                from ase.md.langevin import Langevin
                dyn = Langevin(atoms, a.dt * units.fs, temperature_K=300, friction=0.01 / units.fs, rng=np.random.default_rng(1))
            t = time.perf_counter(); dyn.run(3); rec["metric"]["warm_s"] = time.perf_counter() - t
            t = time.perf_counter(); dyn.run(N); t1 = time.perf_counter() - t
            t = time.perf_counter(); dyn.run(2 * N); t2 = time.perf_counter() - t
        per = (t2 - t1) / N
        rec["samples"] = 2
        rec["metric"].update({"ms_per_call": per * 1e3, "ms_per_step": per * 1e3, "steps_per_s": 1 / per,
                              "atom_steps_per_s": a.atoms / per, "ns_per_day": a.dt * 1e-6 * 86400 / per,
                              "t_N_s": t1, "t_2N_s": t2, "ms_per_step_incl_setup_N": t1 / N * 1e3})
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["status"] = "failed"; rec["reason"] = f"{type(e).__name__}: {e}"[:500]
    rec["metric"]["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

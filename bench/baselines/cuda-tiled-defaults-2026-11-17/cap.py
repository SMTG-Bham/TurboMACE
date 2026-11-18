"""Capacity checks for TM_REGEN_ONCE / TM_TILE_DEV_KEEP as defaults (#105): MACE-OMAT-0 medium on rattled SrTiO3.

  cap.py seq PREC N1 N2        compute() in one process: N1 atoms twice, N2 atoms twice, N1 once more
  cap.py md PREC N STEPS       turbomace.md, NVT Langevin 600 K, 2 fs, skin SKIN (default 0.1 A, so lists are rebuilt)
  cap.py relax PREC N OPT STEPS  turbomace.relax with OPT (fire, lbfgs), fixed cell, skin SKIN (default 0.02 A), STEPS
                               steps (fmax unreachable)

Prints one 'CAP_JSON {...}' line: wall times, the drivers' out-of-memory retries and workspace releases, checksums
and the engine's memory report. The switches are read from the environment when the model is loaded.
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
R = "<project>"
spec = importlib.util.spec_from_file_location("probe", R + "/scratch/2026-11/dev/h-overlap/cap/probe.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
import turbomace

KEYS = ("n_nodes", "tile_rows_active", "tile_host_keep_tiles", "tile_host_keep_pinned", "tile_device_keep_tiles",
        "tile_device_keep", "graph_edges_kept", "host_offload_pinned", "device_used", "regen_active", "graph_counts_only",
        "conv_gh_edge")


def mem(tm):
    try:
        m = dict(tm.engine.memory_report())
        out = {k: int(m[k]) for k in KEYS if k in m}
        out["host_offload_active"] = bool(tm.engine.host_offload_active)
        return out
    except Exception as ex:  # noqa: BLE001
        return {"error": repr(ex)}


def main():
    mode, prec = sys.argv[1], sys.argv[2]
    env = {k: os.environ[k] for k in ("TM_REGEN_ONCE", "TM_TILE_DEV_KEEP") if k in os.environ}
    out = dict(mode=mode, prec=prec, env=env, label=os.environ.get("LABEL", ""), host=os.uname().nodename)
    tm = turbomace.load(R + "/omat.tmace", device="cuda", precision=prec, spline_tol=1e-7)
    try:
        if mode == "seq":
            n1, n2 = int(sys.argv[3]), int(sys.argv[4])
            rng = np.random.default_rng(0)
            ats = {n: probe.perovskite(n) for n in (n1, n2)}
            out["calls"] = []
            for n in (n1, n1, n2, n2, n1):
                at = ats[n]
                at.positions += 0.002 * rng.normal(size=at.positions.shape)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                r = tm.compute(at, forces=True, stress=True, max_atoms=len(at))
                torch.cuda.synchronize()
                out["calls"].append(dict(atoms=len(at), s=round(time.perf_counter() - t0, 3),
                                         energy=float(np.asarray(r["energy"], dtype=np.float64).sum()),
                                         fabs=float(np.abs(np.asarray(r["forces"], dtype=np.float64)).sum()),
                                         mem=mem(tm)))
                print("CALL", json.dumps(out["calls"][-1]), flush=True)
        elif mode == "md":
            from turbomace.md import MD, NVT, Langevin
            n, steps = int(sys.argv[3]), int(sys.argv[4])
            at = probe.perovskite(n)
            skin = float(os.environ.get("SKIN", "0.1"))
            md = MD(tm, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, log_interval=1, skin=skin, max_atoms=len(at))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res, st = md.run([at], temperature=600.0, steps=steps, return_stats=True)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            r = res[0]
            out.update(atoms=len(at), steps=steps, wall_s=round(wall, 2), s_per_step=round(wall / steps, 3), skin=skin,
                       rebuilds=int(st.rebuilds), oom_retries=int(st.oom_retries), failed=bool(r.failed),
                       steps_done=int(st.steps), energy=repr(float(r.energy)),
                       pos_abs_sum=repr(float(np.abs(r.atoms.positions).sum())), mem=mem(tm))
        elif mode == "relax":
            from turbomace.relax import FIRE, LBFGS, NoCell, Relaxation
            n, opt, steps = int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
            at = probe.perovskite(n, rattle=0.05)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            skin = float(os.environ.get("SKIN", "0.02"))
            rx = Relaxation(tm, optimizer={"fire": FIRE, "lbfgs": LBFGS}[opt](), cell=NoCell(), skin=skin, max_atoms=len(at))
            res, st = rx.run([at], fmax=1e-9, steps=steps, return_stats=True)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            r = res[0]
            out.update(atoms=len(at), opt=opt, steps=steps, wall_s=round(wall, 2), s_per_step=round(wall / max(int(st.steps), 1), 3),
                       steps_done=int(st.steps), rebuilds=int(st.rebuilds), oom_retries=int(st.oom_retries),
                       workspace_releases=int(st.workspace_releases), failed=bool(getattr(r, "failed", False)),
                       energy=repr(float(r.energy)), pos_abs_sum=repr(float(np.abs(r.atoms.positions).sum())), mem=mem(tm))
        else:
            raise SystemExit("mode must be seq, md or relax")
        out["ok"] = True
    except Exception as ex:  # noqa: BLE001 - a capacity failure is the result
        import traceback
        traceback.print_exc()
        out.update(ok=False, error=repr(ex)[:400], mem=mem(tm))
    print("CAP_JSON " + json.dumps(out), flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

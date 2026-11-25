"""Large-N MD / relaxation probes for #499 (MACE-OMAT-0 medium, rattled SrTiO3, A100-80).

  run.py md PREC N STEPS        turbomace.md NVT Langevin 600 K, 2 fs, skin SKIN (default "auto")
  run.py relax PREC N OPT STEPS turbomace.relax OPT (lbfgs, fire), cell CELL (none|exp), skin SKIN (default 0.02)
  run.py lbfgsmem N STEPS       L-BFGS steps alone on N random rows: torch pool growth (no model)

Prints 'RUN_JSON {...}': wall, per-step time, syncs, rebuilds, OOM retries, rebuild-time releases, final energy and
position checksum, engine memory report. REPEAT=k runs the MD k times in one process (a rerun)."""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch

KEYS = ("n_nodes", "tile_rows_active", "tile_host_keep_tiles", "tile_device_keep_tiles", "graph_edges_kept",
        "host_offload_pinned", "device_used", "regen_active", "graph_counts_only", "reserve_external")


def mem(tm):
    try:
        m = dict(tm.engine.memory_report())
        out = {k: int(m[k]) for k in KEYS if k in m}
        out["host_offload_active"] = bool(tm.engine.host_offload_active)
        out["reserve_external"] = int(tm.engine.reserve_external)
        return out
    except Exception as ex:  # noqa: BLE001
        return {"error": repr(ex)}


def gib():
    f, t = torch.cuda.mem_get_info()
    return dict(free=round(f / 2**30, 2), torch_res=round(torch.cuda.memory_reserved() / 2**30, 2),
                torch_alloc=round(torch.cuda.memory_allocated() / 2**30, 2))


EVENTS = []


def instrument():
    import turbomace._driver_graph as dg
    import turbomace.model as mdl
    real_rb, real_rl = dg._release_for_rebuild, mdl._release_for_list

    def rb(tm, n, per_atom=0):
        before = gib()
        t0 = time.perf_counter()
        real_rb(tm, n, per_atom)
        EVENTS.append(dict(ev="rebuild_release", t=round(time.perf_counter() - T0, 2), before=before, after=gib(),
                           reserve=int(getattr(tm.engine, "reserve_external", 0))))
    dg._release_for_rebuild = rb
    import traceback
    import turbomace.md.driver as mdd
    import turbomace.relax.driver as rxd
    for mod in (mdd, rxd):
        real_oom = mod._is_cuda_oom

        def oom(kind, exc, _real=real_oom):
            r = _real(kind, exc)
            if r:
                tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
                EVENTS.append(dict(ev="oom", t=round(time.perf_counter() - T0, 2), gib=gib(),
                                   where=[ln.strip()[:160] for ln in "".join(tb).splitlines() if "File" in ln][-6:],
                                   msg=str(exc)[:200]))
            return r
        mod._is_cuda_oom = oom


def main():
    global T0
    mode = sys.argv[1]
    out = dict(mode=mode, args=sys.argv[2:], host=os.uname().nodename, torch=torch.__version__, label=os.environ.get("LABEL", ""),
               env={k: v for k, v in os.environ.items() if k.startswith("TM_") and "MODEL" not in k and "TMACE" not in k
                    and "CACHE" not in k})
    if mode == "lbfgsmem":
        from turbomace.relax.optimizers import LBFGS, Layout
        n, steps = int(sys.argv[2]), int(sys.argv[3])
        dev = torch.device("cuda")
        row_sys = torch.zeros(n, dtype=torch.int64, device=dev)
        lay = Layout(row_sys, 1, torch.arange(n, device=dev), n)
        opt = LBFGS()
        g = torch.Generator(device=dev).manual_seed(0)
        st = opt.new_state(n, 1, n, torch.zeros(1, dtype=torch.float64, device=dev))
        x = torch.rand((n, 3), generator=g, dtype=torch.float64, device=dev)
        live = torch.ones(1, dtype=torch.bool, device=dev)
        torch.cuda.synchronize()
        base = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        rows = []
        for i in range(steps):
            f = torch.rand((n, 3), generator=g, dtype=torch.float64, device=dev) - 0.5 - 0.3 * x
            torch.cuda.synchronize(); t0 = time.perf_counter()
            dr = opt.step(st, lay, x, f, live)
            torch.cuda.synchronize()
            rows.append(dict(step=i, ms=round(1e3 * (time.perf_counter() - t0), 2),
                             reserved_vecs=round((torch.cuda.memory_reserved() - base) / (24 * n), 1),
                             peak_vecs=round(torch.cuda.max_memory_allocated() / (24 * n), 1)))
            x = x + dr
            del f, dr
        out.update(n=n, steps=rows, xsum=repr(float(x.abs().sum())))
        print("RUN_JSON " + json.dumps(out), flush=True)
        return
    import turbomace
    from bench.plan.probe import perovskite
    instrument()
    prec = sys.argv[2]
    tm = turbomace.load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=prec, spline_tol=1e-7)
    T0 = time.perf_counter()
    try:
        if mode == "md":
            from turbomace.md import MD, NVT, Langevin
            n, steps = int(sys.argv[3]), int(sys.argv[4])
            at = perovskite(n)
            skin = os.environ.get("SKIN", "auto")
            skin = skin if skin == "auto" else float(skin)
            out["runs"] = []
            for rep in range(int(os.environ.get("REPEAT", "1"))):
                md = MD(tm, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, log_interval=int(os.environ.get("LOG", "10")),
                        skin=skin, max_atoms=len(at), seed=1)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                res, st = md.run([at], temperature=600.0, steps=steps, return_stats=True)
                torch.cuda.synchronize(); wall = time.perf_counter() - t0
                r = res[0]
                run = dict(rep=rep, atoms=len(at), steps=steps, wall_s=round(wall, 2), s_per_step=round(wall / steps, 3),
                           skin=float(st.skin), rebuilds=int(st.rebuilds), oom_retries=int(st.oom_retries),
                           host_syncs=int(st.host_syncs), replays=int(st.replays), graph_chunks=int(st.graph_chunks),
                           failed=bool(r.failed), steps_done=int(st.steps), energy=repr(float(r.energy)),
                           pos_abs_sum=repr(float(np.abs(r.atoms.positions).sum())), mem=mem(tm), gib=gib(),
                           events=list(EVENTS))
                EVENTS.clear()
                out["runs"].append(run)
                print("RUN " + json.dumps(run), flush=True)
        elif mode == "relax":
            from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell, Relaxation
            n, opt, steps = int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
            at = perovskite(n, rattle=0.05)
            skin = float(os.environ.get("SKIN", "0.02"))
            cell = {"none": NoCell, "exp": ExpCell}[os.environ.get("CELL", "none")]()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            rx = Relaxation(tm, optimizer={"fire": FIRE, "lbfgs": LBFGS}[opt](), cell=cell, skin=skin, max_atoms=len(at))
            res, st = rx.run([at], fmax=1e-9, steps=steps, return_stats=True)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            r = res[0]
            out.update(atoms=len(at), opt=opt, steps=steps, wall_s=round(wall, 2),
                       s_per_step=round(wall / max(int(st.steps), 1), 3), steps_done=int(st.steps),
                       rebuilds=int(st.rebuilds), oom_retries=int(st.oom_retries),
                       workspace_releases=int(st.workspace_releases), failed=bool(getattr(r, "failed", False)),
                       energy=repr(float(r.energy)), pos_abs_sum=repr(float(np.abs(r.atoms.positions).sum())),
                       cell_sum=repr(float(np.abs(r.atoms.cell.array).sum())), mem=mem(tm), gib=gib(),
                       peak_torch_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2), events=list(EVENTS))
        out["ok"] = True
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        out.update(ok=False, error=repr(ex)[:600], mem=mem(tm), events=list(EVENTS))
    print("RUN_JSON " + json.dumps(out), flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

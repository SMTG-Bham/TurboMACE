"""cap_dd.py -- #120 capacity: the largest SrTiO3 system that runs domain-decomposed MD on this job's ranks,
untiled and tiled.

Two commands, both started on every rank of an srun step (one rank per GPU, as dd.py):

  cap_dd.py search [--modes off,auto] [--start M] [--budget S] [--tol F] [--steps N] [--tag T]
      Per rank, a light controller (no torch). For each tiling mode in turn (``off``: engine.auto_tile = False, a
      domain's owned rows as one tile, a single-domain run untiled with the automatic checkpointing; ``auto``: the
      default, the engine picks tiles when a call does not fit) it searches the size in atoms per GPU: grown x2 from
      --start (millions, default 4; a later mode starts at twice the earlier mode's largest fit, which it counts as
      fitting) until a probe fails, then bisected until the bracket is within --tol (default 0.1). Each probe is a
      fresh child process (``cap_dd.py probe``) on its own MASTER_PORT. The ranks agree without a collective: each
      writes its child's status to cap/<job>/<step>-<tag>/<mode>.<probe>.<rank> on the shared file system, kills its
      own child as soon as another rank's file says it failed (so no rank waits in NCCL for a dead peer), and waits for
      every rank's file before choosing the next size from the same files. --budget (s, for all modes) stops before a
      probe that would not finish in time (1.5 x the longest probe of the mode so far, at least 240 s). Rank 0 prints
      one ``CAPSEARCH`` line per mode.

  cap_dd.py probe REPS [--tiling off|auto] [--steps N]
      Builds the system (the dd.py set-up: MACE-OMAT-0 medium fp32, NVT Langevin, 2 fs, skin 0.5 A, rattle 0.02 A)
      and runs N MD steps (default 2: three force calls). Rank 0 prints ``CAP {json}`` (peak device memory of every
      rank, owned atoms and ghosts, the tile rows each rank's last call used, step time); every rank exits 0, any
      error exits non-zero.

A probe "fits" when every rank's child exits 0. Neighbour-list rebuilds during MD are not forced, so the peak is
that of the set-up build and the first force calls."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def reps_for(per_gpu, size):
    return max(2, int(round((per_gpu * size / 5) ** (1 / 3))))


def run_probe(k, mode, reps, steps, d, rank, size, port, lim):
    """One probe on every rank; returns (fits, statuses, seconds). Same files read on every rank: same answer."""
    env = dict(os.environ, MASTER_PORT=str(port))
    tp = time.time()
    child = subprocess.Popen([sys.executable, __file__, "probe", str(reps), "--tiling", mode, "--steps", str(steps)],
                             env=env)
    pre = f"{mode}.{k}."
    status = None
    while status is None:
        rc = child.poll()
        if rc is not None:
            status = "ok" if rc == 0 else f"rc{rc}"
            break
        if time.time() - tp > lim:
            child.kill(); child.wait(); status = "timeout"; break
        peers = [f for f in os.listdir(d) if f.startswith(pre) and not f.endswith(".tmp")]
        if any(open(os.path.join(d, f)).read().strip() not in ("ok", "") for f in peers):
            time.sleep(5)  # its own error may be on the way; then stop waiting for the dead peer
            if child.poll() is None:
                child.kill(); child.wait(); status = "killed"
            else:
                status = "ok" if child.returncode == 0 else f"rc{child.returncode}"
            break
        time.sleep(2)
    own = os.path.join(d, f"{pre}{rank}")
    with open(own + ".tmp", "w") as f:
        f.write(status)
    os.replace(own + ".tmp", own)
    while True:
        names = [os.path.join(d, f"{pre}{r}") for r in range(size)]
        if all(os.path.exists(n) for n in names):
            st = [open(n).read().strip() for n in names]
            break
        if time.time() - tp > lim + 120:
            st = ["lost"]
            break
        time.sleep(2)
    return all(s == "ok" for s in st), sorted(set(st)), time.time() - tp


def search(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="off,auto")
    ap.add_argument("--start", type=float, default=4.0, help="millions of atoms per GPU")
    ap.add_argument("--budget", type=float, default=2400.0)
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    rank, size = int(os.environ.get("SLURM_PROCID", "0")), int(os.environ.get("SLURM_NTASKS", "1"))
    job, step = os.environ.get("SLURM_JOB_ID", "nojob"), os.environ.get("SLURM_STEP_ID", "0")
    d = os.path.join(HERE, "cap", job, f"{step}-{a.tag or size}")
    os.makedirs(d, exist_ok=True)
    port0 = int(os.environ.get("MASTER_PORT", "29500")) + 300
    say = (lambda *m: print(*m, flush=True)) if rank == 0 else (lambda *m: None)
    prev_ok = None
    nprobe = 0
    for mode in a.modes.split(","):
        ok_reps, bad_reps, probes, longest = prev_ok, None, [], 0.0
        per_gpu = 2 * 5 * prev_ok ** 3 / size if prev_ok else a.start * 1e6
        k = 0
        while True:
            reps = reps_for(per_gpu, size)
            if (ok_reps is not None and reps <= ok_reps) or (bad_reps is not None and reps >= bad_reps):
                break
            if ok_reps is not None and bad_reps is not None and (bad_reps / ok_reps) ** 3 - 1 <= a.tol:
                break
            left = a.budget - (time.time() - t0)
            need = max(240.0, 1.5 * longest)
            if left < need:
                say(f"CAP {mode} stop: {left:.0f} s left, a probe needs ~{need:.0f} s")
                break
            atoms = 5 * reps ** 3
            say(f"CAP {mode} probe {k}: reps {reps}, {atoms} atoms ({atoms / size / 1e6:.2f}M per GPU), "
                f"{left:.0f} s left")
            fit, st, dt = run_probe(k, mode, reps, a.steps, d, rank, size, port0 + 3 * nprobe, min(a.timeout, left))
            nprobe += 1
            longest = max(longest, dt)
            probes.append(dict(reps=reps, atoms=atoms, per_gpu=atoms // size, fit=fit, s=round(dt), status=st))
            say(f"CAP {mode} probe {k} {'fits' if fit else 'fails'} ({st}) in {dt:.0f} s")
            if fit:
                ok_reps = reps
            else:
                bad_reps = reps
            if bad_reps is None:
                per_gpu *= 2
            elif ok_reps is None:
                per_gpu /= 2
                if per_gpu < 2e5:
                    break
            else:  # bisect in atoms
                per_gpu = (5 * ok_reps ** 3 + 5 * bad_reps ** 3) / 2 / size
            k += 1
        say("CAPSEARCH " + json.dumps(dict(
            tag=a.tag, tiling=mode, gpus=size, nodes=int(os.environ.get("SLURM_JOB_NUM_NODES", "1")),
            max_atoms=5 * ok_reps ** 3 if ok_reps else 0, max_per_gpu=(5 * ok_reps ** 3 // size) if ok_reps else 0,
            first_fail_atoms=5 * bad_reps ** 3 if bad_reps else None, from_earlier_mode=prev_ok is not None,
            wall_s=round(time.time() - t0), probes=probes)))
        prev_ok = ok_reps if ok_reps else prev_ok


def probe(argv):
    import argparse
    import numpy as np
    import torch
    from ase import Atoms
    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md
    from turbomace.md import NVT, Langevin

    ap = argparse.ArgumentParser()
    ap.add_argument("reps", type=int)
    ap.add_argument("--tiling", choices=("off", "auto", "tiled", "tiled-keep", "offload", "untiled", "untiled-offload"),
                    default="auto")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--model", default=os.environ.get("TM_OMAT_TMACE"))
    ap.add_argument("--memrep", action="store_true", help="print every rank's memory_report (MEMREP line)")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    rank, size, device = init_from_slurm()
    tm = load(a.model, device=device, precision="fp32")
    if a.tiling == "off":
        tm.engine.auto_tile = False
        tm.engine.tile_rows = 0
    elif a.tiling in ("untiled", "untiled-offload"):
        # dd.py's fixed untiled mode: no tiles (with a halo, one tile of the owned rows), no checkpointing, every
        # value kept for the backward pass; -offload: the same with the conv inputs in pinned host memory (applies
        # where that single tile exists, i.e. with a halo)
        for k, v in dict(auto_tile=False, tile_rows=0, auto_checkpoint=0, checkpointing=False, keep_tiles=1,
                         host_offload=int(a.tiling == "untiled-offload"), regen_edges=0,
                         lazy_tile_lists=0).items():
            setattr(tm.engine, k, v)
    elif a.tiling == "tiled-keep":  # dd.py's tiled-keep: 32768-row tiles keeping the backward's reads, stored edges
        for k, v in dict(auto_tile=False, tile_rows=32768, auto_checkpoint=0, checkpointing=False, keep_tiles=1,
                         host_offload=0, regen_edges=0, lazy_tile_lists=0, tile_geometry=1, conv_ghbuf=0).items():
            setattr(tm.engine, k, v)
    elif a.tiling in ("tiled", "offload"):  # dd.py's fixed modes: 32768-row tiles, without / with the host offload
        for k, v in dict(auto_tile=False, tile_rows=32768, auto_checkpoint=0, checkpointing=False, keep_tiles=0,
                         host_offload=int(a.tiling == "offload"), regen_edges=1, lazy_tile_lists=1, tile_geometry=1,
                         conv_ghbuf=0).items():
            setattr(tm.engine, k, v)
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * 3.905, pbc=True)
    skin = 0.5
    grid = Grid(unit.cell.array * a.reps, size, tm.r_max + skin)
    atoms = DistributedAtoms.from_unit_cell(unit, (a.reps,) * 3, grid, rank, device, rattle=0.02, seed=0)
    system = DomainSystem(tm, atoms, Comm(), skin=skin)
    t_setup = time.perf_counter() - t0
    marks = []
    run_md(system, a.steps, timestep=2.0, ensemble=NVT(Langevin(friction=0.01)), temperature=300.0, log_interval=1,
           callback=lambda step, *rest: marks.append((step, time.perf_counter())))
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    free, total = torch.cuda.mem_get_info(device)
    rep = tm.engine.memory_report()
    ckpt = float(bool(getattr(tm.engine, "checkpoint_active", False)))
    rec = torch.tensor([peak, (total - free) / 2**30, float(system.n_own), float(system.n_gh),
                        float(rep.get("tile_rows_active", 0)), ckpt, float(bool(getattr(tm.engine, "host_offload_active", False))),
                        float(bool(getattr(system, "counts_graph", False)))],
                       dtype=torch.float64, device=device)
    out = [torch.zeros_like(rec) for _ in range(size)]
    torch.distributed.all_gather(out, rec)
    if rank == 0:
        o = torch.stack(out).cpu().numpy()
        step_s = (marks[-1][1] - marks[-2][1]) if len(marks) > 1 else None
        print("CAP " + json.dumps(dict(
            tiling=a.tiling, reps=a.reps, atoms=5 * a.reps ** 3, gpus=size, grid=list(grid.dims),
            setup_s=round(t_setup, 1), last_step_s=round(step_s, 2) if step_s else None,
            wall_s=round(time.perf_counter() - t0, 1), peak_gib_max=round(float(o[:, 0].max()), 2),
            used_gib_max=round(float(o[:, 1].max()), 2), owned=[int(x) for x in o[:, 2]],
            ghosts=[int(x) for x in o[:, 3]], tile_rows=[int(x) for x in o[:, 4]],
            checkpoint=[int(x) for x in o[:, 5]], host_offload=[int(x) for x in o[:, 6]],
            counts_graph=[int(x) for x in o[:, 7]])), flush=True)
    if a.memrep:  # every rank's engine memory_report (device bytes by category) after the steps, plus torch's peak
        mine = dict(rank=rank, owned=int(system.n_own), ghosts=int(system.n_gh), torch_peak_gib=round(peak, 3),
                    used_gib=round((total - free) / 2**30, 3),
                    report={k: (v if isinstance(v, (int, float, bool, str)) else str(v)) for k, v in rep.items()})
        allrep = [None] * size
        torch.distributed.all_gather_object(allrep, mine)
        if rank == 0:
            print("MEMREP " + json.dumps(dict(tiling=a.tiling, reps=a.reps, atoms=5 * a.reps ** 3, gpus=size,
                                              grid=list(grid.dims), ranks=allrep)), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    {"search": search, "probe": probe}[sys.argv[1]](sys.argv[2:])

"""dd.py REPS STEPS [--prof] [--tag TAG] -- md over domains (NCCL or host-staged Gloo, one rank per GPU) on SrTiO3 REPS^3 x 5 atoms,
MACE-OMAT-0 medium fp32, NVT Langevin (0.01/fs), 2 fs, skin 0.5 A, rattle 0.02 A.

The rate runs from the step-10 log to the last log (start-up and NVRTC compiles excluded, neighbour-list rebuilds
included). Rank 0 prints one ``DD {json}`` line. With --prof every rank also wraps DomainSystem.compute /
update_ghosts / build with synchronised timers (from step 10 on) and prints ``DDPROF {json}``; the syncs perturb the
step slightly, so --prof runs are not used for the rates.
The timed interval is the slowest rank's elapsed time. See bench/README.md for the scaling report."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ase import Atoms

from turbomace import _core, load
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md
from turbomace.md import NVT, Langevin

if not __package__:  # Also support python bench/domain/dd.py from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.domain.scaling import protocol
from bench.suite import _peak_rss_bytes

ap = argparse.ArgumentParser()
ap.add_argument("reps", type=int)
ap.add_argument("steps", type=int)
ap.add_argument("--prof", action="store_true")
ap.add_argument("--backend", choices=("nccl", "gloo"), default="nccl", help="Gloo stages transfers through host memory")
ap.add_argument("--tag", default="")
ap.add_argument("--model", default=os.environ.get("TM_OMAT_TMACE"), help="the .tmace model (default TM_OMAT_TMACE)")
ap.add_argument("--mode", choices=("auto", "untiled", "tiled", "tiled-keep", "offload"), default="auto",
                help="engine memory mode, the same at every GPU count (see MODES); auto = the engine's own choices")
ap.add_argument("--tile-rows", type=int, default=32768, help="tile rows of --mode tiled")
ap.add_argument("--set", default="", help="engine settings after the mode's, k=v,... (A/B of one setting; -1 = automatic)")
ap.add_argument("--grid", default="",
                help="domain grid PxxPyxPz, e.g. 1x3x6 (default: choose_grid, the fewest ghost atoms per owned atom)")
a = ap.parse_args()
if a.reps <= 0 or a.steps < 20:
    ap.error("supply positive repeats and at least 20 steps including 10 warm-up steps")
if not a.model:
    ap.error("set TM_OMAT_TMACE or supply --model")

# Fixed memory modes, so every GPU count runs the same algorithm per atom (a mode that does not fit fails with
# out of memory instead of switching). Engine settings; TM_TILE_HOST (host keep) is read when the engine is made.
MODES = {
    "untiled": dict(auto_tile=False, tile_rows=0, auto_checkpoint=0, checkpointing=False, keep_tiles=1,
                    host_offload=0, regen_edges=0, lazy_tile_lists=0),
    "tiled": dict(auto_tile=False, tile_rows=None, auto_checkpoint=0, checkpointing=False, keep_tiles=0,
                  host_offload=0, regen_edges=1, lazy_tile_lists=1, tile_geometry=1, conv_ghbuf=0),
    # tiled, keeping what each tile's backward reads instead of recomputing it, with the stored edges and tile lists:
    # the automatic mode's own choices at 1M atoms per A100 40GB; fits about 1.2M rows per GPU at most (check:
    # tiled_keep_fit.slurm)
    "tiled-keep": dict(auto_tile=False, tile_rows=None, auto_checkpoint=0, checkpointing=False, keep_tiles=1,
                       host_offload=0, regen_edges=0, lazy_tile_lists=0, tile_geometry=1, conv_ghbuf=0),
    # tiled with the conv inputs in pinned host memory for the backward (with a domain halo since halo-offload);
    # the halo overlap needs the offload off, so these runs exchange without it
    "offload": dict(auto_tile=False, tile_rows=None, auto_checkpoint=0, checkpointing=False, keep_tiles=0,
                    host_offload=1, regen_edges=1, lazy_tile_lists=1, tile_geometry=1, conv_ghbuf=0),
}
if a.mode != "auto":
    os.environ.setdefault("TM_TILE_HOST", "0")  # (a caller's TM_TILE_HOST wins: A/B)
    a.tag = a.tag or a.mode

rank, size, device = init_from_slurm(a.backend)
collective_device = device if a.backend == "nccl" else "cpu"
tm = load(a.model, device=device, precision="fp32")
if a.mode != "auto":
    for k, v in MODES[a.mode].items():
        setattr(tm.engine, k, a.tile_rows if (k == "tile_rows" and v is None) else v)
for kv in filter(None, a.set.split(",")):
    k, v = kv.split("=")
    setattr(tm.engine, k, type(getattr(tm.engine, k))(int(v)))
unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
             cell=np.eye(3) * 3.905, pbc=True)
skin = 0.5
grid = Grid(unit.cell.array * a.reps, size, tm.r_max + skin,
            dims=tuple(int(x) for x in a.grid.split("x")) if a.grid else None)
atoms = DistributedAtoms.from_unit_cell(unit, (a.reps,) * 3, grid, rank, device, rattle=0.02, seed=0)
system = DomainSystem(tm, atoms, Comm(), skin=skin)

acc = dict(compute=0.0, engine=0.0, exchange=0.0, update=0.0, build=0.0, n_build=0, n_compute=0,
           halo_wait=0.0, halo_xfer=0.0, halo_bytes=0, halo_rounds=0)
on = [False]
if a.prof:
    def sync():
        torch.cuda.synchronize(device)

    def timed(name, fn):
        def wrap(*args, **kw):
            sync()
            t0, busy0 = time.perf_counter(), system._busy
            r = fn(*args, **kw)
            sync()
            if on[0]:
                acc[name] += time.perf_counter() - t0
                if name == "compute":
                    acc["engine"] += system._busy - busy0
                    acc["exchange"] += system._wait
                    acc["n_compute"] += 1
                if name == "build":
                    acc["n_build"] += 1
            return r
        return wrap

    system.compute = timed("compute", system.compute)
    system.update_ghosts = timed("update", system.update_ghosts)
    system.build = timed("build", system.build)

    # Split each per-layer halo round into waiting for the slowest rank to arrive (a one-element all-reduce as a
    # barrier) and the transfer itself, so load imbalance is not counted as communication. The barrier time is
    # added to the system's wait, so the engine time stays this rank's own work. Every rank runs the same rounds
    # (chunk fix), so the extra all-reduce is matched on all ranks.
    _set_halo = system._set_halo
    esize = 4  # fp32 features

    def set_halo_split():
        _set_halo()
        inner = system._exchange
        tok = torch.zeros(1, device=collective_device)

        def exchange(kind, w):
            sync()
            t0 = time.perf_counter()
            torch.distributed.all_reduce(tok)
            sync()
            t1 = time.perf_counter()
            inner(kind, w)
            t2 = time.perf_counter()
            system._wait += t1 - t0
            if on[0]:
                acc["halo_wait"] += t1 - t0
                acc["halo_xfer"] += t2 - t1
                rows = system.send_off[-1] if kind == 0 else system.recv_off[-1]
                acc["halo_bytes"] += int(rows) * int(w) * esize
                acc["halo_rounds"] += 1
        system._exchange = exchange

    system._set_halo = set_halo_split

marks = []


HALO_KEYS = ("halo_gap_fwd_us", "halo_gap_bwd_us", "halo_cb_us", "halo_rounds", "halo_overlap_fwd", "halo_overlap_bwd")
halo0 = {}


def halo_report():
    """TM_HALO_TIME (the halo-overlap build): the engine's halo totals; {} on builds without them."""
    rep = tm.engine.memory_report()
    return {k: rep[k] for k in HALO_KEYS if k in rep}


energies = []  # (step, potential energy eV, kinetic eV): compared across GPU counts (same start, id-hashed noise)


def cb(step, energy, ke, temp):
    marks.append((step, time.perf_counter()))
    energies.append((int(step), float(energy), float(ke)))
    # HX_OVERLAP_FROM=n (warm-up test): switch TM_HALO_OVERLAP to 1 at log step n (every rank at the same step;
    # the engine and DomainSystem read it per call), e.g. after a start in mode 2 (same node order, no overlap)
    if step == int(os.environ.get("HX_OVERLAP_FROM", "-1")):
        os.environ["TM_HALO_OVERLAP"] = "1"
        print(f"rank {rank}: TM_HALO_OVERLAP=1 from step {step}", flush=True)
    if step == 10:
        on[0] = True
        system.reset_timing()
        if os.environ.get("TM_HALO_TIME", "0") not in ("", "0"):
            halo0.update(halo_report())


t_start = time.perf_counter()
run_md(system, a.steps, timestep=2.0, ensemble=NVT(Langevin(friction=0.01)), temperature=300.0, log_interval=10,
       callback=cb)
torch.cuda.synchronize(device)
t_total = time.perf_counter() - t_start
imb = system.imbalance()  # collective
peak = torch.cuda.max_memory_allocated(device) / 2**30

(s0, t0), (s1, t1) = [m for m in marks if m[0] >= 10][0], marks[-1]
nsteps = s1 - s0
if a.prof:
    rec = {k: (round(1e3 * v / nsteps, 3) if isinstance(v, float) else v) for k, v in acc.items()}
    rec.update(rank=rank, gpus=size, atoms=5 * a.reps ** 3, tag=a.tag, step_ms=round(1e3 * (t1 - t0) / nsteps, 2))
    # halo_bytes: what this rank sent over the timed steps; halo_gbps: its rate while transferring (excl. the wait)
    rec["halo_mb_per_step"] = round(acc["halo_bytes"] / nsteps / 2**20, 2)
    rec["halo_gbps"] = round(acc["halo_bytes"] / acc["halo_xfer"] / 1e9, 2) if acc["halo_xfer"] > 0 else None
    print("DDPROF " + json.dumps(rec), flush=True)
if halo0:  # TM_HALO_TIME: per step from step 10, this rank (gap = the GPU's wait for the halo, cb = the transfer call)
    h1 = halo_report()
    d = {k: h1[k] - halo0.get(k, 0) for k in h1}
    print("HALO " + json.dumps(dict(
        tag=a.tag, rank=rank, step_ms=round(1e3 * (t1 - t0) / nsteps, 2),
        gap_fwd_ms=round(d.get("halo_gap_fwd_us", 0) / 1e3 / nsteps, 2),
        gap_bwd_ms=round(d.get("halo_gap_bwd_us", 0) / 1e3 / nsteps, 2),
        gap_ms=round((d.get("halo_gap_fwd_us", 0) + d.get("halo_gap_bwd_us", 0)) / 1e3 / nsteps, 2),
        cb_ms=round(d.get("halo_cb_us", 0) / 1e3 / nsteps, 2),
        rounds_per_step=round(d.get("halo_rounds", 0) / nsteps, 2),
        overlapped=[d.get("halo_overlap_fwd", 0), d.get("halo_overlap_bwd", 0)])), flush=True)
# what the engine did on the last call, every rank (-1: not reported by this build)
MODE_KEYS = ("tile_rows_active", "host_offload_pinned", "regen_active", "graph_counts_only", "tile_host_keep_tiles")
_rep = tm.engine.memory_report()
_mv = [float(_rep.get(k, -1)) for k in MODE_KEYS] + [float(bool(getattr(tm.engine, "checkpoint_active", False))),
                                                      float(getattr(tm.engine, "keep_tiles", -9)),
                                                      float(bool(getattr(tm.engine, "host_offload_active", False)))]
# Collect rank maxima after the timed interval. The Torch allocator only
# covers tensors. Keep its peak distinct from the device-wide snapshot.
_free, _total = torch.cuda.mem_get_info(device)
_metrics = [t1 - t0, t_total, peak, (_total - _free) / 2**30, _peak_rss_bytes() or -1, system.n_own, system.n_gh]
_mt = torch.tensor(_mv + _metrics, dtype=torch.float64, device=collective_device)
_mo = [torch.zeros_like(_mt) for _ in range(size)]
torch.distributed.all_gather(_mo, _mt)
if rank == 0:
    _o = torch.stack(_mo).cpu().numpy()
    seconds, wall, torch_peak, used, rss, max_owned, max_ghosts = _o[:, len(_mv):].max(axis=0)
    names = list(MODE_KEYS) + ["checkpoint_active", "keep_tiles", "host_offload_active"]
    _modeinfo = dict(mode=a.mode, counts_graph=bool(getattr(system, "counts_graph", False)),
                     **{nm: sorted({int(x) for x in _o[:, i]}) for i, nm in enumerate(names)})
    print("MODE " + json.dumps(dict(tag=a.tag, gpus=size, **_modeinfo)), flush=True)
if rank == 0:
    n = 5 * a.reps ** 3
    print("DD " + json.dumps(dict(
        protocol=protocol(a, torch, _core, device),
        peak_torch_gib_max=round(float(torch_peak), 3), device_used_gib_max=round(float(used), 3),
        peak_rss_bytes_max=int(rss) if rss > 0 else None, owned_max=int(max_owned), ghosts_max=int(max_ghosts),
        tag=a.tag, prof=a.prof, atoms=n, reps=a.reps, gpus=size, nodes=int(os.environ.get("SLURM_STEP_NUM_NODES", 1)),
        grid=list(grid.dims), steps=nsteps, ms_per_step=round(1e3 * seconds / nsteps, 2),
        atom_steps_per_s=round(n * nsteps / seconds), wall_s=round(wall, 1), peak_gib_rank0=round(peak, 2),
        engine=_modeinfo,
        energy=[[st, round(e, 6), round(k, 6)] for st, e, k in energies],  # before imbalance: scale_ov.slurm's sed cuts the DD line from "imbalance" on
        imbalance=imb, stats={k: (round(v, 4) if isinstance(v, float) else v) for k, v in system.stats.items()},
        job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)), flush=True)
torch.distributed.destroy_process_group()

"""Fixed-cell MD scheduling on SM100 beyond the 1 fs paths: other thermostats and timesteps (#1025, following #893).

The automatic schedule (a narrower skin and the virial only on logged steps) is enabled for one structure with
Langevin or Bussi NVT, or NVE, at 1 fs. This study forces it for other thermostats and timesteps, by opening those
checks of ``_fixed_cell_tuning`` and leaving the rest, and compares each run with ``TM_MD_NVT_TUNE=0`` (NVE:
``TM_MD_NVE_TUNE=0``) from the same seeded state: wall time per step, rebuilds, replays, the final positions and
velocities, and the logged energy (and stress with ``--log-stress``). One driver per arm is warmed and reused.

    python -m bench.md_schedule MODEL.tmace --precision fp32 fp64 --output OUT.json
    python -m bench.md_schedule MODEL.tmace --thermostats nve --timesteps 0.5 1 2 --output nve.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

THERMOSTATS = ("langevin", "bussi", "berendsen", "nhc", "andersen", "gjf", "nve")


def bath(name):
    from turbomace.md import GJF, Andersen, Berendsen, Bussi, Langevin, NoseHooverChain

    return {"langevin": lambda: Langevin(0.01), "bussi": lambda: Bussi(100.0), "berendsen": lambda: Berendsen(100.0),
            "nhc": lambda: NoseHooverChain(100.0), "andersen": lambda: Andersen(0.01), "gjf": lambda: GJF(0.01)}[name]()


def structure(name):
    from ase.build import bulk

    if name == "si512":
        at = bulk("Si", "diamond", a=5.43, cubic=True) * (4, 4, 4)
        return at, 300.0
    if name == "hea500":  # equiatomic CrMnFeCoNi on fcc
        at = bulk("Ni", "fcc", a=3.59, cubic=True) * (5, 5, 5)
        z = np.array([24, 25, 26, 27, 28] * 100)
        np.random.default_rng(893).shuffle(z)
        at.set_atomic_numbers(z)
        return at, 700.0
    raise ValueError(name)


def forced_tuning():
    """``_fixed_cell_tuning`` with the thermostat, timestep and initial-step checks opened (every other check kept).

    NVT: the initial-displacement check is skipped (``dt`` 0), so cells under ``AUTO_SKIN_ATOMS`` get 0.64 Å. NVE: the
    displacement is predicted over 1 fs, as the shipped policy does at 1 fs."""
    from turbomace.md import NVT, Bussi, Langevin
    from turbomace.md import driver

    original = driver._fixed_cell_tuning

    def forced(cfg, items, dev, model):
        ens = cfg["ensemble"]
        # dt only predicts the first step's displacement here
        relaxed = dict(cfg, timestep=1.0, dt=0.0 if type(ens) is NVT else cfg["dt"] / cfg["timestep"])
        if type(ens) is NVT and type(ens.thermostat) not in (Langevin, Bussi):
            relaxed["ensemble"] = NVT(Langevin())
        return original(relaxed, items, dev, model)

    return original, forced


def make(model, thermostat, dt, seed, log_stress=False):
    from turbomace.md import MD, NVE, NVT

    if thermostat == "nve":  # the NVE schedule needs no COM fixing and a log interval of at least 32
        return MD(model, ensemble=NVE(), timestep=dt, seed=seed, fix_com=False, skin="auto",
                  log_interval=64, trajectory_interval=0, log_stress=log_stress)
    return MD(model, ensemble=NVT(bath(thermostat)), timestep=dt, seed=seed, fix_com=True, skin="auto",
              log_interval=10, trajectory_interval=0, log_stress=log_stress)


def one(md, at, temperature, steps, arm, patch):
    """One timed ``md.run`` with the arm's policy: ``control`` (TM_MD_NVT_TUNE=0), ``forced`` or ``default``."""
    import torch
    from turbomace.md import driver

    original, forced = patch
    for var in ("TM_MD_NVT_TUNE", "TM_MD_NVE_TUNE"):
        if arm == "control":
            os.environ[var] = "0"
        else:
            os.environ.pop(var, None)
    driver._fixed_cell_tuning = forced if arm == "forced" else original
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        results, stats = md.run([at.copy()], steps=steps, temperature=temperature, return_stats=True)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
    finally:
        driver._fixed_cell_tuning = original
        os.environ.pop("TM_MD_NVT_TUNE", None)
        os.environ.pop("TM_MD_NVE_TUNE", None)
    return wall, stats, results[0]


def compare(a, b):
    out = {"dpos": float(np.abs(a.atoms.positions - b.atoms.positions).max()),
           "dvel": float(np.abs(a.atoms.get_velocities() - b.atoms.get_velocities()).max()),
           "denergy": float(np.abs(a.log["energy"] - b.log["energy"]).max())}
    if "stress" in a.log.dtype.names:
        out["dstress_gpa"] = float(np.abs(a.log["stress"] - b.log["stress"]).max())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp64"])
    ap.add_argument("--systems", nargs="+", default=["si512", "hea500"])
    ap.add_argument("--thermostats", nargs="+", default=list(THERMOSTATS[:-1]), choices=THERMOSTATS,
                    help="NVT baths, or nve (default: every NVT bath)")
    ap.add_argument("--timesteps", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2, help="ABBA rounds: 2 runs per arm each")
    ap.add_argument("--seed", type=int, default=19482)
    ap.add_argument("--log-stress", action="store_true", help="log the stress tensor too, and compare it between arms")
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    import torch  # noqa: F401  (import order under CUDA)
    from turbomace import load

    patch = forced_tuning()
    out = {"model": os.path.basename(args.model), "device": torch.cuda.get_device_name(0), "cases": []}
    for precision in args.precision:
        model = load(args.model, device="cuda", precision=precision)
        for sname in args.systems:
            at, temperature = structure(sname)
            seed = args.seed + len(at)
            for thermostat in args.thermostats:
                for dt in args.timesteps:
                    # default: is the shipped policy on for this case? (128 steps, not timed)
                    _, st_default, _ = one(make(model, thermostat, dt, seed, args.log_stress), at, temperature, 128, "default", patch)
                    # One driver per arm, reused across its runs as #893 did; each is warmed twice untimed.
                    mds = {arm: make(model, thermostat, dt, seed, args.log_stress) for arm in ("control", "forced")}
                    for _ in range(2):
                        for arm in mds:
                            one(mds[arm], at, temperature, args.steps, arm, patch)
                    walls = {"control": [], "forced": []}
                    finals, stats = {}, {}
                    for _ in range(args.rounds):
                        for arm in ("control", "forced", "forced", "control"):
                            w, st, r = one(mds[arm], at, temperature, args.steps, arm, patch)
                            walls[arm].append(1e3 * w / args.steps)
                            finals[arm], stats[arm] = r, st
                    c = {"precision": precision, "system": sname, "atoms": len(at), "temperature": temperature,
                         "thermostat": thermostat, "dt": dt, "steps": args.steps, "log_stress": args.log_stress,
                         "default_skin": st_default.skin,
                         "control_ms": statistics.median(walls["control"]),
                         "forced_ms": statistics.median(walls["forced"]), "runs": walls,
                         **{f"{arm}_{k}": getattr(stats[arm], k) for arm in walls
                            for k in ("skin", "rebuilds", "replays", "host_syncs", "graph_chunks")},
                         "failed": bool(finals["control"].failed or finals["forced"].failed),
                         **compare(finals["control"], finals["forced"])}
                    c["saved"] = 1 - c["forced_ms"] / c["control_ms"]
                    out["cases"].append(c)
                    print(f"{precision} {sname} {thermostat:9s} dt {dt:3.1f}  default skin {st_default.skin:.2f}  "
                          f"control {c['control_ms']:.4f}  forced {c['forced_ms']:.4f} ms/step  saved {100 * c['saved']:6.2f}%  "
                          f"rebuilds {c['control_rebuilds']}/{c['forced_rebuilds']}  replays {c['control_replays']}/{c['forced_replays']}  "
                          f"dpos {c['dpos']:.1e} dstress {c.get('dstress_gpa', float('nan')):.1e} GPa", flush=True)
                    if args.output:
                        with open(args.output, "w") as f:
                            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare fixed-cell MD schedules on SM100 (#1025, following #893).

The default pair compares tuning disabled against a study that opens the
thermostat and timestep checks. Automatic skin selection still applies,
including precision checks and the minimum width for packed rows.
For the small NVT alloy check compare the shipped policy against an
explicit 0.64 Å skin with sparse virials. No runtime defaults change.

    python -m bench.md_schedule MODEL.tmace --precision fp32 fp64 --output OUT.json
    python -m bench.md_schedule MODEL.tmace --thermostats nve --timesteps 0.5 1 2 --output nve.json
    python -m bench.md_schedule MODEL.tmace --precision fp32 --systems hea500 --thermostats langevin bussi \
        --timesteps 1 --arms default narrow --rounds 3 --output alloy.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

ARMS = ("control", "forced", "default", "wide-control", "narrow")
SKINS = {"wide-control": 1.0, "narrow": 0.64}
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

    For NVT skip the initial displacement check. The small-cell 0.64 Å choice still requires fp64.
    For NVE predict displacement over 1 fs, as the shipped policy does at 1 fs."""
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


def make(model, thermostat, dt, seed, log_stress=False, arm="default"):
    from turbomace.md import MD, NVE, NVT

    if thermostat == "nve":  # the NVE schedule needs no COM fixing and a log interval of at least 32
        return MD(model, ensemble=NVE(), timestep=dt, seed=seed, fix_com=False, skin="auto",
                  log_interval=64, trajectory_interval=0, log_stress=log_stress)
    return MD(model, ensemble=NVT(bath(thermostat)), timestep=dt, seed=seed, fix_com=True, skin=SKINS.get(arm, "auto"),
              log_interval=10, trajectory_interval=0, log_stress=log_stress)


def one(md, at, temperature, steps, arm, patch):
    """Time a single run and record the tuning decision before the packed-list minimum."""
    import torch
    from turbomace.md import driver

    original, forced = patch
    tune = forced if arm == "forced" else original
    choices = []

    def observe(*args, **kwargs):
        width = tune(*args, **kwargs)
        choices.append(width)
        return width

    previous = {var: os.environ.get(var) for var in ("TM_MD_NVT_TUNE", "TM_MD_NVE_TUNE")}
    try:
        for var in previous:
            if arm in ("control", "wide-control"):
                os.environ[var] = "0"
            else:
                os.environ.pop(var, None)
        driver._fixed_cell_tuning = observe
        torch.cuda.synchronize()
        start = time.perf_counter()
        results, stats = md.run([at.copy()], steps=steps, temperature=temperature, return_stats=True)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
    finally:
        driver._fixed_cell_tuning = original
        for var, value in previous.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value

    result = results[0]
    if (result.failed or result.steps != steps or stats.atom_steps != len(at) * steps
            or len(choices) != 1 or stats.oom_retries):
        raise RuntimeError(f"{arm} did not complete a single uninterrupted trajectory")
    choice = choices[0]
    if arm in SKINS and (stats.skin != SKINS[arm] or choice != (0.64 if arm == "narrow" else None)):
        raise RuntimeError(f"{arm} schedule unavailable, tuning returned {choice} and actual skin was {stats.skin}")
    if arm == "forced" and choice is None:
        raise RuntimeError("forced schedule unavailable, check the device, model and TM_DETERMINISTIC")
    return wall, stats, result, choice


def compare(a, b):
    if not np.array_equal(a.log["step"], b.log["step"]) or not len(a.log):
        raise RuntimeError("expected matching, nonempty logs")
    out = {"dpos": float(np.abs(a.atoms.positions - b.atoms.positions).max()),
           "dvel": float(np.abs(a.atoms.get_velocities() - b.atoms.get_velocities()).max()),
           "denergy": float(np.abs(a.log["energy"] - b.log["energy"]).max())}
    if ("stress" in a.log.dtype.names) != ("stress" in b.log.dtype.names):
        raise RuntimeError("inconsistent stress logs")
    if "stress" in a.log.dtype.names:
        out["dstress_gpa"] = float(np.abs(a.log["stress"] - b.log["stress"]).max())
    if not all(np.isfinite(v) for v in out.values()):
        raise RuntimeError("non-finite trajectory difference")
    return out


def measure(args, model, at, temperature, thermostat, dt, seed, patch):
    """Compare adjacent AB and BA trajectories in each round, preserving all samples."""
    a, b = args.arms
    drivers = {arm: make(model, thermostat, dt, seed, args.log_stress, arm) for arm in (a, b)}
    default = make(model, thermostat, dt, seed, args.log_stress)
    _, st_default, _, default_choice = one(default, at, temperature, args.steps, "default", patch)
    for _ in range(2):
        for arm, md in drivers.items():
            one(md, at, temperature, args.steps, arm, patch)

    rows = []
    walls = {a: [], b: []}
    checks = []
    policies = {}
    fields = ("skin", "rebuilds", "replays", "host_syncs", "graph_chunks")
    for _ in range(args.rounds):
        for pair in ((a, b), (b, a)):
            results = {}
            for arm in pair:
                wall, st, results[arm], choice = one(drivers[arm], at, temperature, args.steps, arm, patch)
                policy = (choice, st.skin)
                if policies.setdefault(arm, policy) != policy:
                    raise RuntimeError(f"{arm} changed policy between runs")
                ms = 1e3 * wall / args.steps
                walls[arm].append(ms)
                rows.append({"arm": arm, "ms": ms, "tuned_skin": choice, **{k: getattr(st, k) for k in fields}})
            checks.append(compare(results[a], results[b]))
            if args.log_stress and "dstress_gpa" not in checks[-1]:
                raise RuntimeError("missing requested stress log")

    # Only the presence of tuning and the final width reach the stepper.
    if (policies[a][0] is None) == (policies[b][0] is None) and policies[a][1] == policies[b][1]:
        raise RuntimeError(f"{a} and {b} selected the same schedule {policies[a]}")
    medians = {arm: statistics.median(ms) for arm, ms in walls.items()}
    # Keep the original flat summaries and the last counters for each arm.
    last = {row["arm"]: row for row in rows[-2:]}
    return {"default_skin": st_default.skin, "default_tuned_skin": default_choice, "seed": seed,
            "runs": walls, "samples": rows, "checks": checks, "failed": False,
            **{f"{arm}_{k}": last[arm][k] for arm in walls for k in fields},
            **{f"{arm}_ms": medians[arm] for arm in walls},
            **{f"{arm}_atom_steps_s": 1000 * len(at) / medians[arm] for arm in walls},
            **{key: max(c[key] for c in checks) for key in checks[0]},
            "saved": 1 - medians[b] / medians[a]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp64"])
    ap.add_argument("--systems", nargs="+", default=["si512", "hea500"])
    ap.add_argument("--thermostats", nargs="+", default=list(THERMOSTATS[:-1]), choices=THERMOSTATS,
                    help="NVT baths, or nve (default: every NVT bath)")
    ap.add_argument("--timesteps", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--arms", choices=ARMS, nargs=2, default=["control", "forced"],
                    help="reference and trial in ABBA order. Explicit wide-control and narrow require 1 fs Langevin or Bussi")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2, help="ABBA rounds: 2 runs per arm each")
    ap.add_argument("--seed", type=int, default=19482)
    ap.add_argument("--log-stress", action="store_true", help="log the stress tensor too, and compare it between arms")
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    if args.rounds < 1 or args.steps < 128 or any(not np.isfinite(dt) or dt <= 0 for dt in args.timesteps):
        ap.error("use at least one round, 128 or more steps and finite positive timesteps")
    a, b = args.arms
    if a == b:
        ap.error("choose two different arms")
    if any(arm in SKINS for arm in args.arms) and (
            set(args.thermostats) - {"langevin", "bussi"} or set(args.timesteps) != {1.}):
        ap.error("explicit widths require --timesteps 1 and --thermostats langevin bussi or one of those baths")
    import torch
    from turbomace import load

    patch = forced_tuning()
    path = Path(args.model)
    if args.output and Path(args.output).exists() and path.samefile(args.output):
        ap.error("use an output path different from the model")
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    out = {"model": path.name, "sha256": digest.hexdigest(), "device": torch.cuda.get_device_name(),
           "capability": torch.cuda.get_device_capability(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
           "arms": args.arms, "rounds": args.rounds, "cases": [],
           "environment": {k: os.environ[k] for k in ("TM_SKIN_ROWS", "TM_JIT", "TM_CONV_ATOMIC",
                                                       "TM_MD_PLAN_SAFETY", "TM_DETERMINISTIC") if k in os.environ}}
    for precision in args.precision:
        model = load(args.model, device="cuda", precision=precision)
        for sname in args.systems:
            at, temperature = structure(sname)
            seed = args.seed + len(at)
            for thermostat in args.thermostats:
                for dt in args.timesteps:
                    c = {"precision": precision, "system": sname, "atoms": len(at), "temperature": temperature,
                         "thermostat": thermostat, "dt": dt, "steps": args.steps, "log_stress": args.log_stress,
                         **measure(args, model, at, temperature, thermostat, dt, seed, patch)}
                    out["cases"].append(c)
                    print(f"{precision} {sname} {thermostat:9s} dt {dt:3.1f}  default skin {c['default_skin']:.2f}  "
                          f"{a} {c[a + '_ms']:.4f}  {b} {c[b + '_ms']:.4f} ms/step  saved {100 * c['saved']:6.2f}%  "
                          f"rebuilds {c[a + '_rebuilds']}/{c[b + '_rebuilds']}  replays {c[a + '_replays']}/{c[b + '_replays']}  "
                          f"dpos {c['dpos']:.1e} dstress {c.get('dstress_gpa', float('nan')):.1e} GPa", flush=True)
                    if args.output:
                        with open(args.output, "w") as f:
                            json.dump(out, f, indent=1, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

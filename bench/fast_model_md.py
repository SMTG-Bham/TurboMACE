"""Fit a fast model, then time and check MD that calls the full model every few steps (#1021).

``prepare`` equilibrates a small cell with ordinary MD, samples it, fits the fast model and equilibrates the
production cell. ``speed`` times ordinary and split Langevin runs of that cell. ``check`` compares split NVE runs with
an ordinary run at the reference step from the same starts, using the limits that ``liquid_mts_assess`` fixed for
#1021 before any of these runs. Every stage updates one JSON report in the output directory.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write

from bench.compare_common import environment
from bench.liquid_mts_assess import LIMITS, _spectrum

EXCURSION = 2.0  # meV/atom, the water limit of liquid_mts_assess


def structure(name, seed=0):
    """A starting cell for the fit: a file, or one of the built-in systems."""
    if Path(name).exists():
        return read(name)
    from ase.build import bulk
    from ase.spacegroup import crystal

    if name == "srtio3":
        return crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221,
                       cellpar=[3.945] * 3 + [90] * 3) * (3, 3, 3)
    if name == "copper":
        return bulk("Cu", "fcc", a=3.65, cubic=True) * (4, 4, 4)
    if name == "water":
        from bench.pimd import water_box

        return water_box(64, seed)
    raise ValueError(f"unknown system {name}: give a structure file, srtio3, copper or water")


def _md(args, timestep, every=1, fast=None, **kw):
    from turbomace.md import MD, NVE, NVT, Langevin

    kw.setdefault("ensemble", NVT(Langevin(friction=args.friction)))
    if kw["ensemble"] == "nve":
        kw["ensemble"] = NVE()
    if every > 1:
        kw.update(fast_model=fast, full_every=every)
    return MD(args.engine, timestep=timestep, **kw)


def prepare(args, out):
    from turbomace.md import fit_fast_model, repartition_masses, sample_frames

    at = structure(args.system, args.seed)
    if args.hydrogen_mass:
        at = repartition_masses(at, args.hydrogen_mass)
    steps = round(args.equilibrate_ps * 1000 / args.reference_fs)
    small = _md(args, args.reference_fs, seed=args.seed, log_interval=100).run(
        at, temperature=args.temperature, steps=steps)
    assert not small.failed
    t0 = time.perf_counter()
    frames = sample_frames(args.engine, small.atoms, temperature=args.temperature, timestep=args.reference_fs,
                           spacing=round(150 / args.reference_fs), seed=args.seed + 1)
    t1 = time.perf_counter()
    fast = fit_fast_model(args.engine, frames)
    t2 = time.perf_counter()
    fast.program.save(out / "fast.tmace")
    starts = []
    big = small.atoms * tuple(args.repeat)
    for k in range(args.starts):
        a = big.copy()
        a.set_momenta(None)
        r = _md(args, args.reference_fs, seed=args.seed + 10 + k, log_interval=100).run(
            a, temperature=args.temperature, steps=steps)
        assert not r.failed
        starts.append(r.atoms)
    write(out / "starts.traj", starts)
    return dict(fit_atoms=len(at), atoms=len(big), sample_seconds=t1 - t0, fit_seconds=t2 - t1,
                **fast.program.meta["fast_fit"])


def _used_bytes():
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return total - free


def speed(args, out):
    """Median rate of every setting over ``--timing-repeats`` runs of ``--timing-steps`` full evaluations each."""
    import turbomace

    at = read(out / "starts.traj", index=0)
    fast = turbomace.load(out / "fast.tmace", device=args.device, precision=args.precision)
    settings = [(dt, 1) for dt in args.full_fs] + [(args.inner_fs, k) for k in args.ratios]
    runs = {s: [] for s in settings}
    for repeat in range(args.timing_repeats + 1):  # the first round compiles and is dropped
        for dt, k in settings if repeat % 2 else settings[::-1]:
            n = args.timing_steps * k
            _, st = _md(args, dt, k, fast, log_interval=20 * k, seed=repeat).run(
                at, temperature=args.temperature, steps=n, return_stats=True)
            if repeat:
                runs[dt, k].append((st.wall / n, st.rebuilds, st.graph_fallbacks))
    rows = []
    for (dt, k), r in runs.items():
        step = float(np.median([w for w, _, _ in r]))
        rows.append(dict(inner_fs=dt, full_every=k, outer_fs=dt * k, ms_per_step=step * 1e3,
                         ns_per_day=dt * 1e-6 / step * 86400, atom_steps_per_s=len(at) / step,
                         spread=float(np.ptp([w for w, _, _ in r]) / step), rebuilds=r[-1][1],
                         graph_fallbacks=r[-1][2]))
    inner = _seconds(args, fast, at)
    return dict(rows=rows, fast_ms=inner * 1e3, device_bytes_used=_used_bytes())


def _seconds(args, model, at):
    """Seconds per step of ordinary MD with ``model`` alone, integrator included."""
    from turbomace.md import MD, NVT, Langevin

    md = MD(model, ensemble=NVT(Langevin(friction=args.friction)), timestep=args.inner_fs, log_interval=100)
    for _ in range(2):
        _, st = md.run(at, temperature=args.temperature, steps=4 * args.timing_steps, return_stats=True)
    return st.wall / st.steps


def _distances(x, cell, rng_atoms, cutoff, bins=400):
    """Cumulative distribution of the distances below ``cutoff`` from a fixed subset of atoms."""
    hist = np.zeros(bins)
    inverse = np.linalg.inv(cell)
    for frame in x:
        d = frame[:, None] - frame[None, rng_atoms]
        s = d @ inverse
        d = (s - np.rint(s)) @ cell
        r = np.linalg.norm(d, axis=-1)
        hist += np.histogram(r[(r > 1e-8) & (r < cutoff)], bins=bins, range=(0, cutoff))[0]
    return np.cumsum(hist) / hist.sum()


def check(args, out):
    """NVE runs of ``--check-ps`` from every start: the ordinary run at ``--inner-fs`` against the others."""
    import turbomace

    starts = read(out / "starts.traj", index=":")
    fast = turbomace.load(out / "fast.tmace", device=args.device, precision=args.precision)
    n_atoms, mass = len(starts[0]), starts[0].get_masses()[:, None]
    cell = starts[0].cell.array
    heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    cutoff = min(10.0, 0.5 * heights.min())
    picked = np.random.default_rng(0).choice(n_atoms, min(n_atoms, 256), replace=False)
    heavy = starts[0].numbers != 1
    dt, reference, rows = args.inner_fs, None, []
    settings = [(dt, 1)] + [(f, 1) for f in args.full_fs if f != dt] + [(dt, k) for k in args.ratios]
    # every run covers the same time: whole outer steps of all settings (counted in units of 0.05 fs)
    common = 0.05 * math.lcm(*(round(step * k / 0.05) for step, k in settings))
    duration = max(1, round(args.check_ps * 1000 / common)) * common
    for step, k in settings:
        n = round(duration / step)
        results = _md(args, step, k, fast, ensemble="nve", log_interval=k, trajectory_interval=1).run(starts, steps=n)
        for i, r in enumerate(results):
            row = dict(inner_fs=step, full_every=k, outer_fs=step * k, start=i, failed=bool(r.failed))
            if r.failed:
                rows.append(dict(row, passed=False, failures=["aborted"]))
                continue
            t = r.log["step"] * step * 1e-3
            e = (r.log["conserved"] - r.log["conserved"][0]) * 1000 / n_atoms
            slope = np.polyfit(t, e, 1)
            path = r.trajectory
            x = path[max(1, round(50 / step)) - 1::max(1, round(50 / step))]
            row.update(excursion_mev_atom=float(np.abs(e).max()), drift_mev_atom_ps=float(slope[0]),
                       scatter_mev_atom=float(np.std(e - np.polyval(slope, t))),
                       temperature=float(r.log["temperature"][len(t) // 4:].mean()),
                       potential_ev_atom=float(r.log["energy"][len(t) // 4:].mean() / n_atoms))
            if k > 1:
                row["fast_error"] = float(r.log["fast_error"].mean())
            quarter = x[len(x) * 3 // 4:] - starts[i].positions
            obs = dict(cdf=_distances(x, cell, picked, cutoff), msd=float((quarter[:, heavy] ** 2).sum(-1).mean()),
                       t=row["temperature"], power=None)
            if step == dt:
                # sqrt(mass) turns the velocity power into the kinetic spectrum
                v = np.diff(path[:, picked], axis=0) / (step * units.fs)
                obs["power"] = _spectrum(v * mass[picked] ** 0.5, step, 0.0025)
            if (step, k) == (dt, 1):
                reference = {**(reference or {}), i: obs}
            ref = reference[i]
            row.update(msd_A2=obs["msd"], temperature_relative=abs(obs["t"] / ref["t"] - 1),
                       distance_ks=float(np.abs(obs["cdf"] - ref["cdf"]).max()))
            if obs["power"] is not None:
                m = max(len(obs["power"]), len(ref["power"]))
                a, b = (np.pad(o["power"], (0, m - len(o["power"]))) for o in (obs, ref))
                row["spectrum_tv"] = float(0.5 * np.abs(a - b).sum())
            failures = [name for name, bad in dict(
                excursion=row["excursion_mev_atom"] > EXCURSION,
                drift=abs(row["drift_mev_atom_ps"]) > LIMITS["drift_mev_atom_ps"],
                temperature=row["temperature_relative"] > LIMITS["temperature_relative"],
                spectrum=row.get("spectrum_tv", 0) > LIMITS["spectrum_tv"],
                distances=row["distance_ks"] > LIMITS["distance_ks"],
                msd=abs(obs["msd"] - ref["msd"]) > max(LIMITS["msd_A2"], LIMITS["msd_relative"] * ref["msd"]),
            ).items() if bad]
            rows.append(dict(row, passed=not failures, failures=failures))
        print(json.dumps(rows[-len(results):]), flush=True)
    return dict(limits=dict(LIMITS, excursion_mev_atom=EXCURSION), ps=duration / 1000, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".tmace file")
    ap.add_argument("--system", required=True, help="srtio3, copper, water or a structure file (the cell of the fit)")
    ap.add_argument("--repeat", type=int, nargs=3, default=(1, 1, 1), help="production cell as a repeat of it")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--hydrogen-mass", type=float, help="repartition masses (amu)")
    ap.add_argument("--reference-fs", type=float, default=1.0, help="step of the equilibration and sampling")
    ap.add_argument("--inner-fs", type=float, default=1.0, help="inner step of the split and step of the reference")
    ap.add_argument("--full-fs", type=float, nargs="+", default=[1.0, 2.0], help="steps of the ordinary runs")
    ap.add_argument("--ratios", type=int, nargs="+", default=[2, 3, 4, 6])
    ap.add_argument("--friction", type=float, default=0.01, help="Langevin friction (1/fs)")
    ap.add_argument("--equilibrate-ps", type=float, default=2.0)
    ap.add_argument("--check-ps", type=float, default=5.0)
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--timing-steps", type=int, default=200, help="full evaluations per timed run")
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--stages", nargs="+", default=["prepare", "speed", "check"], choices=["prepare", "speed", "check"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True, help="directory of the report, the fast model and the starts")
    args = ap.parse_args(argv)
    import turbomace

    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "report.json"
    data = json.loads(report.read_text()) if report.exists() else {}
    data["environment"] = environment()
    args.engine = turbomace.load(args.model, device=args.device, precision=args.precision)
    data.setdefault("arguments", {}).update(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "engine"})
    for stage in args.stages:
        data[stage] = dict(prepare=prepare, speed=speed, check=check)[stage](args, args.output)
        report.write_text(json.dumps(data, indent=2) + "\n")
        print(stage, json.dumps(data[stage])[:4000], flush=True)


if __name__ == "__main__":
    main()

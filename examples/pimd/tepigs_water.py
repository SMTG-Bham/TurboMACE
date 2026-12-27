"""Generate, check or apply a Te-PIGS centroid correction for water.

See docs/guide/pimd-coarse-graining.md for the force-only fit between these two stages.
"""

import numpy as np
from _common import load_model, parser, water_box

import turbomace
from turbomace import units
from turbomace.composition import SumModel
from turbomace.md import MD, NVE, NVT, Langevin
from turbomace.pimd import pimd, rpmd, spectrum
from turbomace.pimd.coarse_graining import export_centroid_forces
from turbomace.pimd.noise import stage_seed
from turbomace.pimd.rpmd import C_CM_PER_FS, autocorrelation


def force_errors(frames, model, correction, *, chunk=32):
    """Component RMSE against the saved centroid force, with a check of the baseline subtraction."""
    from itertools import islice

    if chunk < 1:
        raise ValueError("use a positive chunk size")
    frames = iter(frames)
    squared = {name: np.zeros(2) for name in ("all", "H", "O")}
    counts = dict.fromkeys(squared, 0)
    largest = count = 0
    while batch := list(islice(frames, chunk)):
        for frame in batch:
            if not len(frame) or set(frame.numbers) != {1, 8}:
                raise ValueError("expected water frames with hydrogen and oxygen")
            for key in ("centroid_forces", "REF_forces"):
                values = frame.arrays.get(key)
                if values is None or values.shape != (len(frame), 3) or not np.isfinite(values).all():
                    raise ValueError(f"need finite {key} with shape (atoms, 3)")
        target = np.concatenate([a.arrays["centroid_forces"] for a in batch])
        residual = np.concatenate([a.arrays["REF_forces"] for a in batch])
        numbers = np.concatenate([a.numbers for a in batch])
        base, delta = (np.asarray(m.compute(batch, forces=True, stress=False)["forces"], dtype=float)
                       for m in (model, correction))
        if any(f.shape != target.shape or not np.isfinite(f).all() for f in (base, delta)):
            raise ValueError("need finite predictions for every atom")
        # The extended XYZ file rounds the positions and labels. Report the
        # baseline discrepancy independently of the two errors on those frames.
        largest = max(largest, float(np.max(np.abs(target - residual - base))))
        error = np.stack([base - target, base + delta - target])
        for name, selected in (("all", slice(None)), ("H", numbers == 1), ("O", numbers == 8)):
            diff = error[:, selected]
            squared[name] += np.sum(diff**2, axis=(1, 2))
            counts[name] += diff[0].size
        count += len(batch)
    if not count:
        raise ValueError("no centroid frames")
    return count, largest, {name: np.sqrt(total / counts[name]) for name, total in squared.items()}


def _lag(steps, dt):
    return min((steps - 1) // 2, int(1000 / dt))


def hydrogen_spectrum(runs, hydrogen, steps, dt, temperature):
    """Mean H velocity power and its between-trajectory standard error on a common time grid."""
    lag = _lag(steps, dt)
    times = np.arange(lag + 1) * dt
    powers = []
    for run in runs:
        # MD saves steps 1..N; PIMD also includes step 0. Use identical time origins.
        if not np.array_equal(run.trajectory_steps[-steps:], np.arange(1, steps + 1)):
            raise ValueError("spectra require consecutive positions at all production steps")
        positions = run.trajectory[-steps:, hydrogen, :]
        velocity = np.diff(positions, axis=0) / (dt * units.fs)
        nu, power = spectrum(times, autocorrelation(velocity, lag), temperature=temperature)
        powers.append(power)
    sem = np.std(powers, axis=0, ddof=1) / np.sqrt(len(powers)) if len(powers) > 1 else None
    return nu, np.mean(powers, axis=0), sem


def main():
    p = parser(__doc__.splitlines()[0], steps=8000)
    p.add_argument("--labels", default="centroids.xyz", help="force-matching output (sampling stage)")
    p.add_argument("--correction", help="fitted .tmace model for the label check or spectrum")
    p.add_argument("--check-labels", nargs="+", metavar="PATH",
                   help="compare physical and corrected forces to each centroid file without running dynamics")
    p.add_argument("--spectrum", default="tepigs-spectrum.txt")
    p.add_argument("--compare-trpmd", action="store_true",
                   help="include a physical-model TRPMD spectrum at the same temperature, timestep and length")
    p.add_argument("--trajectories", type=int, default=1, help="independent replicas per spectrum")
    p.add_argument("--temperature", type=float, default=298.15, help="production temperature (K)")
    p.add_argument("--elevated", type=float, default=600.0, help="force-matching temperature (K)")
    p.add_argument("--beads", type=int, default=16)
    p.add_argument("--molecules", type=int, default=32)
    p.add_argument("--equilibration", type=int, default=4000)
    p.add_argument("--box-equilibration", type=int, default=4000, help="initial classical water-box steps")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if min(args.molecules, args.box_equilibration, args.beads) < 1:
        p.error("molecules, beads and box equilibration must be positive")
    if args.steps < 8 or args.equilibration < 1:
        p.error("at least eight production steps and one equilibration step are needed")
    if args.trajectories < 1 or ((args.compare_trpmd or args.trajectories != 1) and args.correction is None):
        p.error("spectral comparisons and multiple trajectories require --correction and a positive trajectory count")
    if args.check_labels and (not args.correction or args.compare_trpmd or args.trajectories != 1):
        p.error("--check-labels needs --correction and runs separately from spectra")
    model = load_model(args)
    dt = 0.25
    if args.correction is None:
        box = water_box(model, args.molecules, args.elevated, seed=args.seed, equilibration=args.box_equilibration)
        box.set_momenta(None)
        runs = pimd([box], model, temperature=args.elevated, beads=args.beads, init="classical",
                    steps=args.steps + args.equilibration, timestep=dt, trajectory_interval=4, seed=args.seed)
        count = export_centroid_forces(args.labels, runs, model, discard=dt * args.equilibration)
        print(f"Saved {count} frames at {args.elevated:g} K in {args.labels}")
        return
    correction = turbomace.load(args.correction, device=model.device, precision=args.precision)
    if args.check_labels:
        from ase.io import iread

        for path in args.check_labels:
            frames, discrepancy, rmse = force_errors(iread(path, index=":"), model, correction)
            unit = "frame" if frames == 1 else "frames"
            print(f"{path} ({frames} {unit})   max baseline discrepancy {discrepancy:.3g} eV/Å")
            for name, (baseline, corrected) in rmse.items():
                print(f"{name:>3} component RMSE (meV/Å)   physical {1000*baseline:.3f}"
                      f"   corrected {1000*corrected:.3f}")
        return
    tm = SumModel(model, correction)
    box = water_box(model, args.molecules, args.temperature, seed=args.seed, equilibration=args.box_equilibration)
    starts = MD(tm, ensemble=NVT(Langevin(friction=0.02)), timestep=dt, seed=args.seed).run(
        [box.copy() for _ in range(args.trajectories)], steps=args.equilibration, temperature=args.temperature)
    if any(r.failed for r in starts):
        raise RuntimeError("Te-PIGS equilibration failed")
    runs = MD(tm, ensemble=NVE(), trajectory_interval=1, timestep=dt).run([r.atoms for r in starts], steps=args.steps)
    if any(r.failed for r in runs):
        raise RuntimeError("Te-PIGS production failed")
    hydrogen = np.flatnonzero(box.numbers == 1)
    series = {"Te-PIGS": runs}
    if args.compare_trpmd:
        reference = rpmd(box, model, beads=args.beads, temperature=args.temperature, method="trpmd",
                         steps=args.steps, trajectories=args.trajectories, timestep=dt, sample_interval=1,
                         select=hydrogen, max_lag=0, init="classical", equilibration=args.equilibration,
                         seed=stage_seed(args.seed, 1))
        series["TRPMD"] = reference.runs
    duration = dt * _lag(args.steps, dt)
    print(f"Maximum correlation lag {duration:g} fs, approximate resolution {1/(duration*C_CM_PER_FS):.0f} cm^-1")
    columns = {}
    for name, trajectories in series.items():
        nu, power, sem = hydrogen_spectrum(trajectories, hydrogen, args.steps, dt, args.temperature)
        columns["wavenumber_cm^-1"] = nu
        label = "H_velocity_power" if name == "Te-PIGS" else "TRPMD_H_velocity_power"
        columns[label] = power
        if sem is not None:
            columns[label + "_sem"] = sem
        band = (nu >= 2800) & (nu <= 4200)
        if np.count_nonzero(band) > 1 and power[band].sum() > 0:
            peak = nu[band][np.argmax(power[band])]
            mean = np.average(nu[band], weights=power[band])
            print(f"{name} O-H stretch maximum {peak:.0f} cm^-1, band mean {mean:.0f} cm^-1")
    np.savetxt(args.spectrum, np.column_stack(list(columns.values())), header=" ".join(columns))
    print(f"Saved the H velocity spectrum at {args.temperature:g} K in {args.spectrum}")


if __name__ == "__main__":
    main()

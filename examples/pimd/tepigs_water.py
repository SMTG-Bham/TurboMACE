"""Learn a Te-PIGS centroid correction for water or run it on top of the physical model.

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
from turbomace.pimd.rpmd import autocorrelation


def hydrogen_spectrum(runs, hydrogen, steps, dt, temperature):
    """Mean H velocity power and its between-trajectory standard error on a common time grid."""
    lag = min((steps - 1) // 2, int(1000 / dt))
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
    p.add_argument("--correction", help="fitted .tmace model (switches to the spectrum stage)")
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
    tm = SumModel(model, turbomace.load(args.correction, device=model.device, precision=args.precision))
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

"""Learn a Te-PIGS centroid correction for water or run it on top of the physical model.

See docs/guide/pimd-coarse-graining.md for the force-only fit between these two stages.
"""

import numpy as np
from _common import load_model, parser, water_box

import turbomace
from turbomace import units
from turbomace.composition import SumModel
from turbomace.md import MD, NVE, NVT, Langevin
from turbomace.pimd import pimd, spectrum
from turbomace.pimd.coarse_graining import export_centroid_forces
from turbomace.pimd.rpmd import autocorrelation


def main():
    p = parser(__doc__.splitlines()[0], steps=8000)
    p.add_argument("--labels", default="centroids.xyz", help="force-matching output (sampling stage)")
    p.add_argument("--correction", help="fitted .tmace model (switches to the spectrum stage)")
    p.add_argument("--spectrum", default="tepigs-spectrum.txt")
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
    start, = MD(tm, ensemble=NVT(Langevin(friction=0.02)), timestep=dt, seed=args.seed).run(
        [box], steps=args.equilibration, temperature=args.temperature)
    if start.failed:
        raise RuntimeError("Te-PIGS equilibration failed")
    run, = MD(tm, ensemble=NVE(), trajectory_interval=1, timestep=dt).run([start.atoms], steps=args.steps)
    if run.failed:
        raise RuntimeError("Te-PIGS production failed")
    # Unwrapped positions at every step give velocities at the intervening half steps in ASE velocity units, as in water_spectra.py.
    velocity = np.diff(run.trajectory[:, box.numbers == 1], axis=0) / (dt * units.fs)
    lag = min(len(velocity) // 2, int(1000 / dt))
    nu, power = spectrum(np.arange(lag + 1) * dt, autocorrelation(velocity, lag), temperature=args.temperature)
    np.savetxt(args.spectrum, np.column_stack([nu, power]), header="wavenumber_cm^-1 H_velocity_power")
    band = (nu >= 2800) & (nu <= 4200)
    if np.count_nonzero(band) > 1 and power[band].sum() > 0:
        peak = nu[band][np.argmax(power[band])]
        mean = np.average(nu[band], weights=power[band])
        print(f"Te-PIGS O-H stretch maximum {peak:.0f} cm^-1, band mean {mean:.0f} cm^-1")
    print(f"Saved the H velocity spectrum at {args.temperature:g} K in {args.spectrum}")


if __name__ == "__main__":
    main()

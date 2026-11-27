"""A single-bead GLE quantum thermostat in classical MD against path-integral water (#135).

Reads a saved ``examples/pimd/eco_water.py`` report (its prepared water box, model settings and the Trotter/PILE
reference at many beads) and runs ``turbomace.md`` on the same box with ``GLE.from_xml`` (a GLE4MD quantum
thermostat, e.g. from ``python -m bench.piglet_xml --quantum``): the same number of independent walkers, the same
length, timestep and discarded equilibration. Reports the potential energy and the kinetic energy from the momenta
per molecule (meV) with correlation-aware standard errors over the walkers, their differences from the reference,
and the classical (equipartition) kinetic energy for scale.

    python -m bench.qt_gle_water water-300K.json qt-300K.xml --output qt-water-300K.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sweep", help="an eco_water.py --out report with its generated_box and reference")
    p.add_argument("fit", help="i-PI XML of a single-bead GLE (quantum thermostat)")
    p.add_argument("--model", help="the sweep's model (default: its recorded path)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=135)
    p.add_argument("--timestep", type=float, help="fs (default: the sweep's); stiff modes need about 0.1 fs")
    p.add_argument("--output")
    args = p.parse_args(argv)

    from ase import Atoms

    from turbomace import load
    from turbomace import units
    from turbomace.md import MD, NVT
    from turbomace.md.gle import GLE
    from turbomace.pimd import mean_and_error

    sweep = json.load(open(args.sweep))
    T, walkers = float(sweep["T"]), int(sweep["walkers"])
    dt = args.timestep or float(sweep["timestep_fs"])
    steps = int(round(float(sweep["ps"]) * 1000 / dt))
    discard = float(sweep["discard_fs"])
    model_path = args.model or sweep["model"]
    model = load(model_path, device=args.device, precision=sweep["precision"])
    box = Atoms(**sweep["generated_box"])
    box.set_momenta(None)
    nmol = int(np.count_nonzero(box.numbers == 8))
    bath = GLE.from_xml(args.fit, temperature=T)
    every = max(1, int(round(2.5 / dt)))  # a log row every 2.5 fs
    md = MD(model, ensemble=NVT(bath), timestep=dt, log_interval=every, seed=args.seed)
    t0 = time.perf_counter()
    runs = md.run([box] * walkers, steps=steps, temperature=T, structure_ids=list(range(walkers)))
    wall = time.perf_counter() - t0
    out = {"sweep": args.sweep, "fit": args.fit, "model": model_path, "T": T, "timestep_fs": dt, "steps": steps,
           "walkers": walkers, "discard_fs": discard, "wall_s": wall, "ms_per_step": 1e3 * wall / steps,
           "classical_kinetic_meV_per_molecule": 1e3 * 1.5 * 3 * units.kB * T}
    for name, field in (("potential", "energy"), ("kinetic", "kinetic")):
        stats = []
        for r in runs:
            log = r.log
            keep = log["step"] * dt >= discard
            stats.append(mean_and_error(1e3 * log[field][keep] / nmol))
        mean = float(np.mean([s[0] for s in stats]))
        sem = float(np.linalg.norm([s[1] for s in stats]) / len(stats))
        out[name] = (mean, sem)
    ref = sweep["reference"]
    for name, ref_name in (("potential", "potential"), ("kinetic", "kinetic_cv")):
        m, s = out[name]
        rm, rs = ref[ref_name]
        out[f"{name}_minus_reference"] = (m - rm, float(np.hypot(s, rs)))
    out["reference"] = {"beads": ref["beads"], "scheme": ref["scheme"], "potential": ref["potential"],
                        "kinetic_cv": ref["kinetic_cv"]}
    print(f"GLE quantum thermostat, {walkers} walkers x {steps} steps of {dt:g} fs at {T:g} K "
          f"({out['ms_per_step']:.2f} ms/step):")
    for name in ("potential", "kinetic"):
        d, e = out[f"{name}_minus_reference"]
        print(f"  {name}: {out[name][0]:.2f} +- {out[name][1]:.2f} meV/molecule, minus P={ref['beads']} "
              f"{ref['scheme']}: {d:+.2f} +- {e:.2f}")
    print(f"  classical kinetic energy {out['classical_kinetic_meV_per_molecule']:.2f} meV/molecule")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()

"""Compare all-bead and contracted D3 on 32 waters at 300 K with MACE-OFF23 small.

    python -m bench.pimd contraction --model model.tmace --steps 4000 --output water.json

The default is four walkers of 1 ps each, discarding the first quarter. Output includes the potential and
centroid-virial kinetic energy per molecule and intermolecular, bead-resolved O-O, O-H and H-H RDFs for each
walker. Corresponding walkers use the same starting box and noise stream in each run.
"""

import json
import time
from pathlib import Path

import numpy as np

if __package__:
    from ._common import load_model, parser, water_box, water_rdf
else:
    from _common import load_model, parser, water_box, water_rdf


def main(argv=None):
    import torch
    from turbomace import Dispersion, load
    from turbomace.pimd import PILE, pimd
    from turbomace.pimd.forces import Contraction

    p = parser(__doc__, steps=4000)
    p.set_defaults(precision="fp32")
    p.add_argument("--walkers", type=int, default=4)
    p.add_argument("--walker-batch", type=int, help="maximum concurrent walkers (default: all)")
    p.add_argument("--output", type=Path, help="write timings and per-walker observables as JSON")
    p.add_argument("--cases", nargs="+", choices=["base", "full", *map(str, range(1, 33))],
                   default=["base", "full", "4", "1"], help="short-range base, full D3 or number of D3 beads")
    args = p.parse_args(argv)
    batch = args.walkers if args.walker_batch is None else args.walker_batch
    if min(args.steps, args.walkers, batch) < 1:
        p.error("--steps, --walkers and --walker-batch must be positive")

    base = load_model(args)
    full = load(base.program, device=base.device, precision=base.precision,
                dispersion=Dispersion(model="d3", method="pbe", skin=2.0))
    box = water_box(base, 32, 300.0)
    length = box.cell.lengths()[0]
    edges = np.linspace(0, length / 2, 51)
    oxygen, hydrogen = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    pairs = {"OO": (oxygen, oxygen), "OH": (oxygen, hydrogen), "HH": (hydrogen, hydrogen)}
    dt, beads, seed = 0.25, 32, 7
    discard = args.steps * dt / 4
    stride = min(80, args.steps)  # one saved bead frame per 20 fs in production
    kw = dict(beads=beads, temperature=300.0, timestep=dt, thermostat=PILE(tau=100.0),
              init="classical", seed=seed)
    report = dict(model="synthetic" if args.synthetic else Path(args.model).name, device=str(base.device),
                  gpu=torch.cuda.get_device_name(base.device) if base.is_cuda else None, precision=base.precision,
                  beads=beads, molecules=32, walkers=args.walkers, steps=args.steps, timestep_fs=dt,
                  temperature_K=300, seed=seed, walker_batch=min(batch, args.walkers), discard_fs=discard, trajectory_interval=stride,
                  dispersion="D3(BJ), PBE, skin 2.0 Å", rdf_edges_A=edges.tolist(), runs={})
    if not args.synthetic:
        from hashlib import sha256
        report["model_sha256"] = sha256(Path(args.model).read_bytes()).hexdigest()
    for case in dict.fromkeys(args.cases):
        label = {"1": "centroid", "4": "four"}.get(case, case)
        model = full if case == "full" else base
        corr = Contraction(full, int(case)) if case.isdigit() else None
        pimd([box] * min(batch, args.walkers), model, steps=min(40, args.steps), contraction=corr, **kw)
        if base.is_cuda:
            torch.cuda.synchronize(base.device)
        start = time.perf_counter()
        results = []
        for first in range(0, args.walkers, batch):
            ids = list(range(first, min(first + batch, args.walkers)))
            results.extend(pimd([box] * len(ids), model, steps=args.steps, structure_ids=ids, contraction=corr,
                                log_interval=min(4, args.steps), trajectory_interval=stride,
                                beads_in_trajectory=True, **kw))
        if base.is_cuda:
            torch.cuda.synchronize(base.device)
        ms = 1000 * (time.perf_counter() - start) / args.steps
        samples = []
        for r in results:
            if r.failed or r.steps != args.steps:
                raise RuntimeError(f"{label} stopped at step {r.steps}")
            frames = r.trajectory[r.trajectory_steps * dt >= discard]
            log = r.log[r.log["time"] >= discard]
            samples.append(dict(kinetic_cv_meV_per_molecule=float(log["kinetic_cv"].mean() * 1000 / 32),
                                potential_meV_per_molecule=float(log["potential"].mean() * 1000 / 32),
                                frames=len(frames),
                                rdf={k: water_rdf(frames, a, b, length, edges).tolist() for k, (a, b) in pairs.items()}))
        report["runs"][label] = dict(ms_per_step=ms, samples=samples)
        kinetic = np.mean([s["kinetic_cv_meV_per_molecule"] for s in samples])
        potential = np.mean([s["potential_meV_per_molecule"] for s in samples])
        print(f"{label} took {ms:.2f} ms/step for {args.walkers} walkers, "
              f"K_cv {kinetic:.3f} and potential {potential:.3f} meV/molecule", flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

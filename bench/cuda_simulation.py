"""Measure complete, fixed-length NVE and FIRE runs with the CUDA workload inputs."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

if __package__:
    from .cuda_workloads import Case, fixture, load_model
else:
    from cuda_workloads import Case, fixture, load_model


def workloads():
    for system, size, batch in (
        ("Si", 64, 1), ("MgO", 216, 1), ("MgO", 1000, 1), ("MgO", 4096, 1),
        ("LiH", 512, 1), ("SrTiO3", 1080, 1), ("sheared", 512, 1),
        ("vacancies", 960, 1), ("MgO", 64, 16),
    ):
        for api in ("nve", "ase_nve", "fire", "cell_fire"):
            if batch > 1 and api == "ase_nve":
                continue
            yield Case(system, size, "simulation", api, "ef" if api != "cell_fire" else "efs", batch)


def initial(c):
    from ase import units

    temp = 900 if c.system == "LiH" else 300
    dt = .25 if c.system == "LiH" else 1.
    systems = []
    h = hashlib.sha256()
    for j in range(c.batch):
        a = fixture(c, j)
        if "nve" in c.api:
            m = a.get_masses()[:, None]
            v = np.random.default_rng(490 + j).normal(size=(len(a), 3)) * np.sqrt(units.kB*temp/m)
            v -= (m*v).sum(axis=0)/m.sum()
            a.set_velocities(v)
            h.update(np.round(v, 11).tobytes())
        h.update(a.numbers.astype("<i4").tobytes())
        for x in (a.positions, a.cell.array):
            h.update(np.round(x, 11).tobytes())
        systems.append(a)
    return systems, h.hexdigest(), temp, dt


def measure(model, c):
    import resource
    import torch
    from ase import units
    from ase.md.verlet import VelocityVerlet
    from turbomace.ase import TurboMACECalculator
    from turbomace.md import MD, NVE
    from turbomace.relax import Relaxation, FIRE, NoCell, ExpCell

    steps = 32
    systems, key, temp, dt = initial(c)
    if c.api == "nve":
        driver = MD(model, ensemble=NVE(), timestep=dt, fix_com=False)
    elif c.api != "ase_nve":
        driver = Relaxation(model, optimizer=FIRE(), cell=ExpCell() if c.api == "cell_fire" else NoCell())

    def run():
        if c.api == "ase_nve":
            x = systems[0].copy()
            x.calc = TurboMACECalculator(model)
            dyn = VelocityVerlet(x, dt * units.fs, logfile=None)
            dyn.run(steps)
            if dyn.nsteps != steps:
                raise ValueError("incomplete ASE trajectory")
            return [x], None
        kw = dict(temperature=temp) if c.api == "nve" else dict(fmax=1e-12)
        result, stats = driver.run(systems, steps=steps, return_stats=True, **kw)
        if len(result) != len(systems) or any(r.failed or r.steps != steps for r in result):
            raise ValueError(f"incomplete run {[(r.failed, r.steps) for r in result]}")
        return [r.atoms for r in result], stats.rebuilds

    torch.cuda.reset_peak_memory_stats()
    times, rebuilds, used, end = [], [], [], []
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        result, count = run()
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-t)/1e6)
        rebuilds.append(count)
        free, total = torch.cuda.mem_get_info()
        used.append(total-free)
        end.append([float(x.get_potential_energy()/len(x)) for x in result])
        if not np.isfinite(end[-1]).all() or any(not np.isfinite(x.positions).all() for x in result):
            raise ValueError("nonfinite trajectory")
    return dict(section="simulation", **vars(c), atoms=c.n*c.batch, fixture=key, steps=steps,
                first_ms={"tm": times[0]/steps}, samples_ms={"tm": [t/steps for t in times[1:]]},
                rebuilds=rebuilds[1:], final_e_atom=end[1:], temp_K=temp if "nve" in c.api else None,
                timestep_fs=dt if "nve" in c.api else None,
                peak_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                torch_peak_B=torch.cuda.max_memory_allocated(), device_used_B=max(used))


def main():
    import torch
    import traceback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--systems", nargs="+", choices=sorted({c.system for c in workloads()}))
    args = parser.parse_args()
    model, meta = load_model(args.model, args.revision, __file__)
    print(json.dumps({"metadata": meta}), flush=True)
    failures = 0
    for c in workloads():
        if args.systems and c.system not in args.systems:
            continue
        try:
            row = measure(model, c)
            row["notices"] = list(model.notices)
            print(json.dumps(row, allow_nan=False), flush=True)
        except Exception as exc:
            failures += 1
            traceback.print_exc()
            print(json.dumps(dict(section="simulation", **vars(c), error=str(exc))), flush=True)
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"{failures} failed cases")


if __name__ == "__main__":
    main()

"""Compare host Verlet reuse with fresh graphs along OMAT silicon NPT and cell-relaxation trajectories."""
import argparse
import importlib.util
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", metavar="MODEL.tmace")
    parser.add_argument("baseline", type=Path, metavar="BASELINE_PYTHON", help="directory containing turbomace/neighbors.py")
    args = parser.parse_args()

import numpy as np
from ase import units
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.neighbors import SkinGraphBuilder


def sample(model, mode):
    atoms = bulk("Si", "diamond", a=5.50, cubic=True) * (2, 2, 1)
    atoms.rattle(0.06, seed=795)
    atoms.calc = TurboMACECalculator(model, skin=0)
    if mode == "NPT":
        MaxwellBoltzmannDistribution(atoms, temperature_K=350, rng=np.random.default_rng(795))
        driver = NPTBerendsen(atoms, timestep=units.fs, temperature_K=350, pressure_au=0,
                              taup=100 * units.fs, compressibility_au=1.5)
    else:
        driver = FIRE(FrechetCellFilter(atoms), logfile=None)
    frames = []
    driver.attach(lambda: frames.append(atoms.copy()), interval=1)
    driver.run(steps=50)
    return frames


def replay(cls, model, frames):
    builder = cls(model.r_max, model.species_of, skin=0.5)
    start = perf_counter()
    for frame in frames:
        builder(frame)
    return builder.n_builds, perf_counter() - start


if __name__ == "__main__":
    base = args.baseline / "turbomace" / "neighbors.py"
    spec = importlib.util.spec_from_file_location("turbomace._original_neighbors", base)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    model = load(args.model, device="cpu", precision="fp64")
    for mode in ("NPT", "cell relaxation"):
        frames = sample(model, mode)
        timings = {"original": [], "candidate": []}
        builders = [("original", original.SkinGraphBuilder), ("candidate", SkinGraphBuilder)]
        for i in range(8):
            for name, cls in builders[::1 if i % 2 == 0 else -1]:
                builds, elapsed = replay(cls, model, frames)
                timings[name].append((builds, elapsed))
        diffs = dict(energy=0., forces=0., stress=0.)
        for frame in frames:
            fresh = model.compute(frame, skin=0, stress=True)
            cached = model.compute(frame, skin=0.5, stress=True)
            for key in diffs:
                diffs[key] = max(diffs[key], np.abs(fresh[key] - cached[key]).max())
        print(mode, len(frames), "frames; builds and median graph time (s):",
              {name: np.median(values, axis=0).tolist() for name, values in timings.items()},
              "max errors", diffs, flush=True)
        assert max(diffs.values()) < 1e-9

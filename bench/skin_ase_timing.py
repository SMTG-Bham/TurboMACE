"""End-to-end host ASE timing and fresh-list parity on physical and rigidly rotated NPT frames."""
import argparse
import importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", metavar="MODEL.tmace")
parser.add_argument("baseline", type=Path, metavar="BASELINE_PYTHON", help="directory containing turbomace/neighbors.py")
args = parser.parse_args()

import numpy as np
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.neighbors import SkinGraphBuilder
if __package__:
    from .skin_trajectories import sample
else:
    from skin_trajectories import sample

baseline = args.baseline / "turbomace/neighbors.py"
spec = importlib.util.spec_from_file_location("turbomace._baseline_neighbors", baseline)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
model = load(args.model, device="cpu", precision="fp64")
raw = sample(model, "NPT")[::4]
for repeat in (1, 2):
    for angle in (0., 2.):
        frames = []
        for i, a in enumerate(raw):
            frame = a.repeat((repeat,)*3)
            frame.rotate(angle*i, "z", rotate_cell=True)
            frames.append(frame)

        def run(cls, skin):
            calc = TurboMACECalculator(model, skin=skin)
            calc.neighbors = cls(model.r_max, model.species_of, skin=skin)
            values = []
            start = perf_counter()
            for a in frames:
                a.calc = calc
                values.append((a.get_forces(), a.get_potential_energy(), a.get_stress()))
            return perf_counter()-start, calc.neighbors.n_builds, values

        oracle = run(old.SkinGraphBuilder, 0)[2]
        times = [[], []]
        builds = [0, 0]
        errors = np.zeros(3)
        for i in range(4):
            for idx in ((0, 1) if i % 2 == 0 else (1, 0)):
                cls = (old.SkinGraphBuilder, SkinGraphBuilder)[idx]
                seconds, builds[idx], values = run(cls, 0.5)
                times[idx].append(seconds)
                for result, fresh in zip(values, oracle):
                    errors = np.maximum(errors, [np.max(abs(a-b)) for a, b in zip(result, fresh)])
        print(len(frames[0]), "atoms", angle, "deg/frame", len(frames), "frames; builds", builds,
              "full ASE median s", [median(t) for t in times], "paired wins",
              sum(a < b for a, b in zip(times[1], times[0])), "max |force,E,stress|", errors, flush=True)
        assert errors.max() < 1e-9

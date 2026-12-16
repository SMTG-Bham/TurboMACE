"""Same physical OMAT NPT and cell-relaxation frames observed in translating or rotating coordinates."""
import sys
from statistics import median

import numpy as np
from turbomace import load
from turbomace.neighbors import SkinGraphBuilder

from skin_trajectories import sample, replay
import importlib.util
from pathlib import Path


def transform(frames, repeats, step, angle):
    output = []
    for i, original in enumerate(frames):
        frame = original.repeat(repeats)
        if angle:
            frame.rotate(i * angle, "z", rotate_cell=True)
        frame.translate([i * step, 0, 0])
        output.append(frame)
    return output


model = load(sys.argv[1], device="cpu", precision="fp64")
base = Path(sys.argv[2]) / "turbomace/neighbors.py"
spec = importlib.util.spec_from_file_location("turbomace._baseline_neighbors", base)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for mode in ("NPT", "cell relaxation"):
    trajectory = sample(model, mode)
    for repeats in [(1, 1, 1), (2, 2, 2)]:
        for step, angle in [(0, 0), (0.005, 0), (0.025, 0), (0.1, 0), (0, 0.5), (0, 2.0)]:
            frames = transform(trajectory, repeats, step, angle)
            # Centre the frames before replay as an optimistic translation-only baseline.
            # Preprocessing time is excluded, and centring leaves cell rotations intact.
            centred = []
            for frame in frames:
                at = frame.copy()
                at.translate(-at.positions.mean(0))
                centred.append(at)
            cases = [(module.SkinGraphBuilder, frames), (module.SkinGraphBuilder, centred),
                     (SkinGraphBuilder, frames)]
            times = [[], [], []]
            counts = [0, 0, 0]
            for round_id in range(7):
                for j in [(round_id + k) % 3 for k in range(3)]:
                    cls, input_frames = cases[j]
                    counts[j], seconds = replay(cls, model, input_frames)
                    times[j].append(seconds)
            print(mode, len(frames[0]), step, angle, counts,
                  [round(1000 * median(t), 3) for t in times],
                  "paired wins", sum(a < b for a, b in zip(times[2], times[0])), flush=True)

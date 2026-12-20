"""Measure shared OPES time to a water hydrogen-exchange symmetry error."""

import argparse
import time

import numpy as np
import torch
from ase.build import molecule
from turbomace import load
from turbomace.cv import Distance
from turbomace.md import MD, NVT, OPES, Langevin


def sample(model, walkers, steps, seed):
    bias = OPES(
        Distance(0, 1),
        0.02,
        300,
        5,
        0.15,
        20,
        walkers=[0] * walkers,
        capacity=walkers * (steps // 20),
        compression=0.0,
    )
    md = MD(
        model,
        ensemble=NVT(Langevin(0.05)),
        timestep=0.5,
        seed=seed,
        noise="hash",
        skin=1.0,
        log_interval=1,
        trajectory_interval=1,
    )
    atoms = [molecule("H2O") for _ in range(walkers)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    results = md.run(atoms, steps=steps, temperature=300, bias=bias)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    differences, weights = [], []
    for result in results:
        if result.failed or result.steps != steps:
            raise RuntimeError("incomplete trajectory")
        xyz = result.trajectory
        distances = np.linalg.norm(xyz[:, 1:] - xyz[:, :1], axis=-1)
        differences.append(distances[:, 0] - distances[:, 1])
        weights.append(result.log["bias"][1:] / bias.kt)
    # Swapping equivalent H labels interchanges these two equally likely basins.
    delta = np.concatenate(differences)
    logw = np.concatenate(weights)
    assert len(delta) == len(logw) == steps * walkers
    gap = np.logaddexp.reduce(logw[delta > 0]) - np.logaddexp.reduce(logw[delta < 0])
    return elapsed, gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, args.model)
    model = load(args.model, device="cuda", precision="fp32")
    for walkers in (1, 4, 16):
        sample(model, walkers, 40, 42)
        for steps in (100, 400, 1600):
            elapsed, gaps = np.array(
                [sample(model, walkers, steps, seed) for seed in (1, 2, 3)]
            ).T
            print(
                walkers,
                steps,
                "median seconds",
                np.median(elapsed),
                "RMSE (kBT)",
                np.sqrt(np.mean(gaps**2)),
                "signed",
                gaps,
                flush=True,
            )


if __name__ == "__main__":
    main()

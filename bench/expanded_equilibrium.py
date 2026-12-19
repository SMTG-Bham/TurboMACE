"""Compare expanded MACE water averages with separate fixed-state simulations."""

import argparse
import os
import time

import numpy as np
import torch
from support.molecules import water_lattice
from turbomace import load
from turbomace.md import (
    MD, NPT, NVT, Bussi, CRescale, MultiThermal, MultiThermalMultiBaric, OPESExpanded,
)

TEMPERATURES = (290, 300, 310)
PRESSURES = (0.05, 0.10, 0.15)


def estimate(values, weights, blocks=8):
    """Delete contiguous blocks, renormalizing the retained sample each time."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    wx = w * values
    mean = wx.sum()
    mass = w.reshape(blocks, -1).sum(axis=1)
    if not np.isfinite(mean) or mass.max() >= 1:
        raise ValueError("invalid samples or all weight in one block")
    leave_out = (mean - wx.reshape(blocks, -1).sum(axis=1)) / (1 - mass)
    return mean, np.sqrt(blocks - 1) * leave_out.std(), 1 / (w @ w)


def run(model, atoms, seed, steps, temperature, pressure=None, bias=None):
    thermostat = Bussi(tau=50)
    ensemble = NVT(thermostat) if pressure is None else NPT(
        thermostat, CRescale(pressure=pressure, tau=250)
    )
    md = MD(model, ensemble=ensemble, timestep=0.5, seed=seed, noise="hash",
            log_interval=5, skin=1.0)
    start = time.monotonic()
    result = md.run(atoms.copy(), steps=steps, temperature=temperature, bias=bias)
    if result.failed or result.steps != steps:
        raise RuntimeError(f"seed {seed} stopped at {result.steps}/{steps}")
    print(f"seed {seed} {time.monotonic() - start:.2f} s", flush=True)
    return result


def compare(model, atoms, steps, baric, offset):
    if baric:
        grid = MultiThermalMultiBaric(300, 0.1, temperatures=[300], pressures=PRESSURES)
        targets = [(300, p) for p in PRESSURES]
        field, seed = "Vol", 7335
    else:
        grid = MultiThermal(300, TEMPERATURES)
        targets = [(t, None) for t in TEMPERATURES]
        field, seed = "U", 7331
    bias = OPESExpanded(grid, pace=20, observation_steps=50)

    def production(i, target, spec=None):
        log = run(model, atoms, seed + offset + i, steps, *target, bias=spec).log
        return log[log["step"] > steps // 5]

    expanded = production(0, targets[1], bias)
    print(field, "T P expanded SE direct SE difference SE Kish")
    for i, target in enumerate(targets, 1):
        direct = production(i, target)["volume" if baric else "energy"]
        x, sx, ess = estimate(expanded[field], bias.weights(expanded, *target))
        y, sy, _ = estimate(direct, np.ones(len(direct)))
        print(*target, f"{x:.5f} {sx:.5f} {y:.5f} {sy:.5f} "
              f"{x-y:.5f} {np.hypot(sx, sy):.5f} {ess:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--replicates", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if args.steps < 5000 or args.steps % 200:
        parser.error("use a multiple of 200 steps, at least 5000")
    os.environ.update(TM_MD_SYNC="16", TM_MD_GRAPH="1", TM_DETERMINISTIC="1")
    print(torch.cuda.get_device_name(), torch.__version__, args)
    model = load(args.model, device="cuda", precision="fp32")
    for replicate in args.replicates:
        offset = 10 * replicate
        atoms = run(model, water_lattice(3, seed=replicate), 7330 + offset, 4000, 300).atoms
        for baric in (False, True):
            compare(model, atoms, args.steps, baric, offset)


if __name__ == "__main__":
    main()

"""Independent 50 ps water trajectories for the expanded-ensemble benchmark."""

import argparse
import time
from pathlib import Path

import numpy as np


def simulate(mode, model_path, folder):
    from support.molecules import water_lattice
    from turbomace import load
    from turbomace.md import (
        MD,
        NPT,
        NVT,
        Bussi,
        CRescale,
        MultiThermal,
        MultiThermalMultiBaric,
        OPESExpanded,
    )

    from .expanded_equilibrium import PRESSURES, TEMPERATURES

    model = load(model_path, device="cuda", precision="fp32")
    baric = mode == "pressure"
    targets = (
        [(300, p) for p in PRESSURES] if baric else [(t, None) for t in TEMPERATURES]
    )
    grid = (
        MultiThermalMultiBaric(300, 0.1, temperatures=[300], pressures=PRESSURES)
        if baric
        else MultiThermal(300, TEMPERATURES)
    )
    bias = OPESExpanded(grid, pace=20, observation_steps=50)
    folder.mkdir(parents=True, exist_ok=True)
    for i, (temperature, pressure) in enumerate([targets[1], *targets]):
        seed = 73300 + 10 * baric + i
        path = folder / f"{mode}-{seed}.npz"
        if path.exists():
            print("Reusing", path)
            continue
        bath = Bussi(tau=50)
        ensemble = (
            NPT(bath, CRescale(pressure=pressure, tau=250)) if baric else NVT(bath)
        )
        md = MD(
            model,
            ensemble=ensemble,
            timestep=0.5,
            seed=seed,
            noise="hash",
            log_interval=10,
            skin=1.0,
        )
        atoms = [water_lattice(3, seed=seed * 100 + j) for j in range(8)]
        start = time.monotonic()
        print("Starting", seed, temperature, pressure, flush=True)
        results = md.run(
            atoms, steps=100000, temperature=temperature, bias=None if i else bias
        )
        if any(r.failed or r.steps != 100000 for r in results):
            raise RuntimeError(f"incomplete batch {seed}")
        logs = [r.log[r.log["step"] > 20000] for r in results]
        if i:
            values = np.stack([log["volume" if baric else "energy"] for log in logs])
            weights = np.ones_like(values)
        else:
            values = np.stack([log["Vol" if baric else "U"] for log in logs])
            weights = np.stack(
                [[bias.weights(log, *target) for log in logs] for target in targets]
            )
        if (
            values.shape != (8, 8000)
            or not np.isfinite(values).all()
            or not np.isfinite(weights).all()
        ):
            raise RuntimeError(f"invalid samples {seed}")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, values=values, weights=weights)
        tmp.replace(path)
        print(
            "Saved",
            path,
            time.monotonic() - start,
            "s",
            values.mean(axis=1),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pressure", "temperature"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    simulate(args.mode, args.model, args.folder)

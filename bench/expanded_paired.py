"""Matched-start 300 K control experiment for the expanded water benchmark."""

import argparse
import time
from pathlib import Path

import numpy as np


def simulate(model_path, folder, batch):
    from support.molecules import water_lattice
    from turbomace import load
    from turbomace.md import MD, NVT, Bussi, MultiThermal, OPESExpanded

    model = load(model_path, device="cuda", precision="fp32")
    seed = 173300 + 10 * batch
    folder.mkdir(exist_ok=True, parents=True)
    atoms = [water_lattice(3, seed=100 * seed + i) for i in range(8)]

    def run(start, stream, steps, ladder=None):
        md = MD(
            model,
            ensemble=NVT(Bussi(tau=50)),
            timestep=0.5,
            seed=stream,
            noise="hash",
            log_interval=10,
            skin=1.0,
        )
        bias = (
            None
            if ladder is None
            else OPESExpanded(MultiThermal(300, ladder), pace=20, observation_steps=50)
        )
        t0 = time.monotonic()
        results = md.run(
            [a.copy() for a in start], steps=steps, temperature=300, bias=bias
        )
        if any(r.failed or r.steps != steps for r in results):
            raise RuntimeError(f"incomplete batch {batch} seed {stream}")
        print(
            stream, ladder, steps, "steps", time.monotonic() - t0, "seconds", flush=True
        )
        logs = np.stack([r.log for r in results])
        return [r.atoms for r in results], logs, bias

    warm, init, _ = run(atoms, seed, 40000)
    np.save(folder / f"warm-{batch}.npy", init)
    # Exchange stream assignments between the two batches.
    _, reference, _ = run(warm, seed + 1 + batch, 100000)
    np.save(folder / f"direct-{batch}.npy", reference)
    _, expanded, bias = run(warm, seed + 2 - batch, 100000, [290, 300, 310])
    weights = np.stack(
        [bias.weights(log[log["step"] > 20000], 300) for log in expanded]
    )
    np.savez(
        folder / f"expanded-{batch}.npz",
        logs=expanded,
        weights=weights,
        df=np.stack([bias.rows[i][1]["df"] for i in range(8)]),
    )
    _, control, _ = run(warm, seed + 1 + batch, 4000, [300])
    np.save(folder / f"control-{batch}.npy", control)
    print(
        "one-state max error",
        np.max(abs(reference["energy"][:, :401] - control["U"])),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("folder", type=Path)
    parser.add_argument("batch", type=int, choices=(0, 1))
    args = parser.parse_args()
    simulate(args.model, args.folder, args.batch)

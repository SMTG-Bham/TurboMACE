"""Fixed-cell liquid trajectories for the omitted-pair replays (#1019).

Each system is melted (or, for water, relaxed) with ASE Langevin dynamics on fresh forces at every step, held at its
target temperature, then sampled for ``--frames`` consecutive 1 fs steps. The archive holds ``positions`` (frames,
atoms, 3), ``numbers`` and ``cell``, as ``replay.py`` expects, plus the sampled temperatures and the mean squared
displacement over the sampled window. These are benchmark inputs: short runs that do not establish equilibration or
validate the potential for the phase.

    python bench/omitted_pairs/liquids.py MODEL.tmace OUTDIR --systems al500 cu500 nacl512 water375
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

# name: (builder, melt K, melt fs, target K, hold fs)
SYSTEMS = {
    "al500": ("al", 5, 2500, 3000, 1700, 2000),
    "al256": ("al", 4, 2500, 3000, 1700, 2000),
    "al864": ("al", 6, 2500, 3000, 1700, 2000),
    "cu500": ("cu", 5, 2800, 3000, 1600, 2000),
    "nacl512": ("nacl", 4, 2000, 3000, 1150, 2000),
    "water375": ("water", 5, 400, 3000, 300, 2000),
}


def build(kind, n, seed):
    from ase import Atoms
    from ase.build import bulk

    rng = np.random.default_rng(seed)
    if kind == "al":  # fcc at the liquid density near the melting point (2.38 g/cm3)
        return bulk("Al", "fcc", a=4.05 * (2.70 / 2.38) ** (1 / 3), cubic=True) * (n, n, n)
    if kind == "cu":  # 7.9 g/cm3
        return bulk("Cu", "fcc", a=3.615 * (8.96 / 7.90) ** (1 / 3), cubic=True) * (n, n, n)
    if kind == "nacl":  # rock salt expanded to the melt's 1.55 g/cm3
        return bulk("NaCl", "rocksalt", a=5.64 * (2.165 / 1.55) ** (1 / 3), cubic=True) * (n, n, n)
    if kind == "water":  # n^3 molecules on a grid at 1 g/cm3, random orientations
        side = (n ** 3 * 18.015 / 0.6022) ** (1 / 3)
        step = side / n
        oh, ang = 0.9572, np.radians(104.52)
        mol = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
        pos, nums = [], []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                    pos.append(mol @ q.T + step * (np.array([i, j, k]) + 0.5))
                    nums += [8, 1, 1]
        return Atoms(numbers=nums, positions=np.concatenate(pos), cell=[side] * 3, pbc=True)
    raise ValueError(kind)


def run(name, model, out, frames, seed, friction, wrap=False):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from turbomace.ase import TurboMACECalculator

    kind, n, t_melt, melt_fs, t_target, hold_fs = SYSTEMS[name]
    atoms = build(kind, n, seed)
    atoms.calc = TurboMACECalculator(model, skin=0)
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=t_melt, rng=rng)
    start = time.perf_counter()
    dyn = Langevin(atoms, units.fs, temperature_K=t_melt, friction=friction / units.fs, rng=rng)
    dyn.run(melt_fs)
    dyn.set_temperature(temperature_K=t_target)
    dyn.run(hold_fs)
    pos, temps = [], []

    def keep():
        pos.append(atoms.get_positions(wrap=False).copy())
        temps.append(atoms.get_temperature())

    dyn.attach(keep, interval=1)
    keep()
    dyn.run(frames - 1)
    x = np.asarray(pos)
    # ASE dynamics leaves positions unwrapped, as in the #796 replays. --wrap folds every frame into the cell, so
    # each boundary crossing is a jump of a cell vector (the worst case for image crossings).
    saved = np.stack([atoms.cell.scaled_positions(p) % 1.0 @ atoms.cell.array for p in x]) if wrap else x
    d2 = ((x[-1] - x[0]) ** 2).sum(axis=1)
    meta = {"system": name, "atoms": len(atoms), "frames": len(x), "target_K": t_target,
            "mean_K": float(np.mean(temps)), "melt_K": t_melt, "melt_fs": melt_fs, "hold_fs": hold_fs,
            "msd_A2": float(d2.mean()), "max_disp_A": float(np.sqrt(d2.max())), "seed": seed,
            "friction_per_fs": friction, "seconds": time.perf_counter() - start, "wrapped": wrap,
            "density_g_cm3": float(atoms.get_masses().sum() / units.mol / (atoms.get_volume() * 1e-24))}
    np.savez(out / f"{name}.npz", positions=saved, numbers=atoms.numbers, cell=atoms.cell.array,
             temperatures=np.asarray(temps), meta=json.dumps(meta))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--frames", type=int, default=1064)
    ap.add_argument("--seed", type=int, default=64219)
    ap.add_argument("--friction", type=float, default=0.01, help="Langevin friction per fs")
    ap.add_argument("--precision", default="fp64")
    ap.add_argument("--wrap", action="store_true", help="fold every saved frame into the cell")
    args = ap.parse_args()
    import torch  # noqa: F401  (import order under CUDA)
    from turbomace import load

    args.out.mkdir(parents=True, exist_ok=True)
    model = load(args.model, device="cuda", precision=args.precision)
    for name in args.systems:
        meta = run(name, model, args.out, args.frames, args.seed, args.friction, args.wrap)
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()

"""Fixed-water-path Suzuki–Chin odd-bead force error versus displacement (#529).

python -m bench.pimd_sc_displacement --model ~/.cache/mace/MACE-OFF23_small.tmace
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench.pimd import water_box
from turbomace import load, units
from turbomace.pimd.config import array_digest
from turbomace.pimd.forces import BeadForces
from turbomace.pimd.state import RingPolymerState
from turbomace.pimd.suzuki_chin import SuzukiChinForces


def action_gradient(model, state, h):
    """Negative Cartesian derivative of 4V/3 + sum(F²/m)/(9 omega_P²) for every odd bead."""
    evaluator = BeadForces(model, state, skin=0.5)
    q = state.q.clone()
    coefficient = (units.hbar / (3 * state.P * state.kt()[0])) ** 2
    result = torch.empty_like(q[1::2])

    def action():
        energy, forces, _ = evaluator(state)
        correction = (forces[1::2].square().sum(-1) / state.masses).sum(-1)
        return 4 / 3 * energy[1::2, 0] + coefficient * correction

    # Odd beads are independent physical structures. Offset one Cartesian
    # coordinate on all of them together and keep their separate action values.
    evaluator.rebuild(state, wrap=False)
    for i in range(state.A):
        for axis in range(3):
            base = q[1::2, i, axis]
            state.q[1::2, i, axis] = base - h
            minus = action()
            state.q[1::2, i, axis] = base + h
            plus = action()
            result[:, i, axis] = (minus - plus) / (2 * h)
            state.q[1::2, i, axis] = base
    return result


def scan(model_path, device, molecules, beads, temperature, seed, epsilons, reference_step, tolerance):
    atoms = water_box(molecules)
    q = atoms.positions + np.random.default_rng(seed).normal(0, 0.015, size=(beads, len(atoms), 3))
    state = RingPolymerState.build([atoms.positions], [atoms.numbers], [atoms.get_masses()], [atoms.cell.array],
                                   [True], [0], [temperature], beads, torch.device(device))
    state.q.copy_(torch.as_tensor(q))
    precise = load(model_path, device=device, precision="fp64")
    coarse = action_gradient(precise, state, reference_step)
    fine = action_gradient(precise, state, reference_step / 2)
    # Richardson extrapolation cancels the leading quadratic difference error.
    target = (4 * fine - coarse) / 3
    ref_change = float((fine - coarse).abs().max())
    if not np.isfinite(ref_change) or ref_change > tolerance:
        raise ValueError(f"fp64 reference changes by {ref_change:g} eV/A on halving its step; check --reference-step")
    single = load(model_path, device=device, precision="fp32")
    rows = []
    for epsilon in epsilons:
        state.q.copy_(torch.as_tensor(q))
        effective = SuzukiChinForces(single, state, epsilon, skin=0.5)
        _, forces, _ = effective(state)
        error = forces[1::2] - target
        maximum = float(error.abs().max())
        if not np.isfinite(maximum):
            raise ValueError(f"nonfinite Suzuki-Chin force at displacement {epsilon:g}")
        rows.append(dict(displacement_A=epsilon, max_abs_eV_A=maximum,
                         rms_eV_A=float(error.square().mean().sqrt()), within_tolerance=maximum <= tolerance))
    return dict(model=Path(model_path).name, device=device, beads=beads, molecules=molecules,
                temperature_K=temperature, seed=seed, path_sha256=array_digest(q), reference_step_A=reference_step,
                reference_max_change_eV_A=ref_change, max_error_tolerance_eV_A=tolerance, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--molecules", type=int, default=2)
    p.add_argument("--beads", type=int, default=4)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--epsilons", nargs="+", type=float, default=[1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    p.add_argument("--reference-step", type=float, default=1e-4)
    p.add_argument("--tolerance", type=float, default=1e-3, help="maximum odd-bead force component error (eV/A)")
    args = p.parse_args()
    scales = [args.temperature, args.reference_step, args.tolerance, *args.epsilons]
    if (args.molecules < 1 or args.beads < 2 or args.beads % 2 or args.seed < 0
            or not np.isfinite(scales).all() or min(scales) <= 0):
        p.error("need an even positive bead count, a nonnegative seed, and positive finite scales")
    report = scan(args.model, args.device, args.molecules, args.beads, args.temperature, args.seed,
                  args.epsilons, args.reference_step, args.tolerance)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

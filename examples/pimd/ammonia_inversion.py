"""Compare J = 0 inversion paths and an instanton on the same ammonia potential.

Supply a trained .tmace model for nitrogen and hydrogen. The defaults exercise
the calculation quickly. For a physical comparison converge the bead counts,
temperature, quadrature and sampling separately and check the potential.
"""

import argparse

import numpy as np
from ase.build import molecule
from scipy.optimize import minimize

import turbomace
from turbomace.pimd import instanton_splitting, pimd_splitting


def wells(model):
    """Relax a pyramidal minimum and reflect it through the plane normal to the symmetry axis."""
    left = molecule("NH3")

    def objective(x):
        left.positions = x.reshape(-1, 3)
        res = model.compute(left, forces=True, stress=False)
        return float(res["energy"]), -res["forces"].reshape(-1)

    optimum = minimize(objective, left.positions.ravel(), method="BFGS", jac=True, tol=1.e-8)
    _, gradient = objective(optimum.x)
    if not np.isfinite(gradient).all() or abs(gradient).max() > 1.e-6:
        raise RuntimeError(f"NH3 well did not converge ({optimum.message})")
    right = left.copy()
    right.positions[:, 2] *= -1
    return left, right


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help=".tmace model with a pyramidal NH3 minimum")
    p.add_argument("--device", default="cpu")
    p.add_argument("--temperature", type=float, default=150., help="temperature in K")
    p.add_argument("--beads", type=int, default=12, help="ring beads")
    p.add_argument("--instanton-beads", type=int, default=24, help="open path beads including endpoints")
    p.add_argument("--initial-path", help="warm start the instanton from a previous .npy path")
    p.add_argument("--save-path", help="write the converged instanton path to this .npy file")
    p.add_argument("--instanton-tol", type=float, default=1.e-7, help="instanton optimizer tolerance")
    p.add_argument("--max-iter", type=int, default=500, help="maximum instanton optimizer iterations")
    p.add_argument("--points", type=int, default=4)
    p.add_argument("--replicas", type=int, default=2)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--timestep", type=float, default=.5, help="timestep in fs")
    p.add_argument("--discard", type=float, default=80., help="initial time to discard in fs")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-atoms", type=int, help="atoms per force microbatch")
    p.add_argument("--run-dir", help="checkpoint and resume the ring sampler in this directory")
    p.add_argument("--checkpoint-interval", type=int, default=0, help="ring steps between checkpoints")
    p.add_argument("--rings-only", action="store_true", help="skip the instanton calculation")
    args = p.parse_args(argv)
    if args.rings_only and (args.initial_path or args.save_path):
        p.error("--rings-only cannot use --initial-path or --save-path")
    if args.checkpoint_interval < 0 or (args.checkpoint_interval and args.run_dir is None):
        p.error("--checkpoint-interval must be nonnegative and requires --run-dir when positive")
    model = turbomace.load(args.model, device=args.device, precision="fp64", radial="exact")
    left, right = wells(model)
    if not args.rings_only:
        initial = None if args.initial_path is None else np.load(args.initial_path, allow_pickle=False)
        instanton = instanton_splitting(left, right, model, args.instanton_beads, args.temperature, initial_path=initial,
                                       step=1.e-4, rigid_rotor=True, max_atoms=args.max_atoms,
                                       tol=args.instanton_tol, max_iter=args.max_iter)
        if args.save_path is not None:
            np.save(args.save_path, instanton.path)
        print(f"Instanton   {8065.544 * instanton.splitting:.4g} cm^-1   action {instanton.action:.4g}", flush=True)
    result = pimd_splitting(left, model, args.beads, args.temperature, steps=args.steps,
                            rotation=np.diag([1., 1., -1.]), project_rotation=True, points=args.points,
                            replicas=args.replicas, timestep=args.timestep, discard=args.discard,
                            seed=args.seed, max_atoms=args.max_atoms, run_dir=args.run_dir,
                            checkpoint_interval=args.checkpoint_interval)
    print("xi   derivative (eV)   error (eV)   minimum acceptance")
    for x, mean, error, rates in zip(result.xi, result.integrand, result.integrand_error, result.acceptance):
        print(f"{x:.6f}  {mean: .6f}  {error:.6f}  {rates.min():.4f}")
    print(f"log ratio   {result.log_ratio:.4g} +/- {result.log_ratio_error:.3g}")
    print(f"Rings       {8065.544 * result.splitting:.4g} +/- {8065.544 * result.error:.3g} cm^-1")
    print("Errors describe sampling only. Check convergence before interpreting the splitting.")


if __name__ == "__main__":
    main()

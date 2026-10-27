"""CPU benchmark: TurboMACE vs mace-torch (same model, same structure, fp64).

Usage: python bench/bench_cpu.py [model_path] [n_rep]
Reports per-call wall time for energy+forces+stress and the max deviation.
"""

import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ase.build import bulk  # noqa: E402

import turbomace  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402


def structure(n_rep):
    at = bulk("Si", "diamond", a=5.43, cubic=True) * (n_rep, n_rep, n_rep)
    rng = np.random.default_rng(0)
    nums = at.numbers.copy()
    nums[rng.random(len(at)) < 0.3] = 8  # SiO-ish mixture: 2 elements
    at.numbers = nums
    at.rattle(0.05, seed=1)
    return at


def timeit(fn, n=5):
    fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts), np.median(ts)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/.cache/mace/20231203mace128L1_epoch199model")
    reps = [int(x) for x in sys.argv[2:]] or [2, 3, 4]
    torch.set_default_dtype(torch.float64)
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    model = calc.models[0]
    prog = export_model(model)
    for n in reps:
        at = structure(n)
        tm = turbomace.load(prog, radial="spline")
        tm_exact = turbomace.load(prog, radial="exact")

        def run_mace():
            at.calc = calc
            at.calc.reset()
            return at.get_potential_energy(), at.get_forces(), at.get_stress(voigt=False)

        def run_tm():
            return tm.compute(at)

        e_ref, f_ref, s_ref = run_mace()
        r = run_tm()
        tmin_m, tmed_m = timeit(run_mace)
        tmin_t, tmed_t = timeit(run_tm)
        print(f"N={len(at):5d}  mace-torch {tmed_m*1e3:8.1f} ms   turbomace {tmed_t*1e3:8.1f} ms"
              f"   speedup x{tmed_m/tmed_t:5.2f}   |dE|/atom {abs(r['energy']-e_ref)/len(at):.1e}"
              f"  |dF| {np.abs(r['forces']-f_ref).max():.1e}"
              f"  |dS| {np.abs(r['stress']-s_ref).max():.1e}  spline_err {tm.spline_error:.1e}")
        re_ = tm_exact.compute(at)
        print(f"          exact-radial check: |dE|/atom {abs(re_['energy']-e_ref)/len(at):.1e}"
              f"  |dF| {np.abs(re_['forces']-f_ref).max():.1e}")


if __name__ == "__main__":
    main()

"""Polar models on CUDA (#511): the cost of the charge/dipole/spin outputs end to end, and the per-op times of a call.

python -m bench.polar_outputs ab   [--atoms 64 216] [--precision fp64 fp32] [--repeat 60]
TM_PROFILE=1 python -m bench.polar_outputs prof [--atoms 64]       (per-op CUDA-event times on stderr)

``ab``: ``compute()`` of a rattled NaCl cell with the outputs read back as now and with the read-back replaced by
zeros (``TurboMACE._polar_multipoles`` and ``_spin_outputs`` patched), interleaved, median and spread of ``repeat``
calls. A synthetic model of the chosen size (no MACE-POLAR-1 checkpoint is needed), so it gives the share of the
read-back, not the absolute time of a released model. Run it on an idle GPU.
"""

import argparse
import os
import time

import numpy as np


def nacl(n_atoms):
    from ase.build import bulk

    n = round((n_atoms / 8) ** (1 / 3))
    a = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (n, n, n)
    a.rattle(0.05, seed=1)
    a.info.update(total_charge=0.0, total_spin=1.0)
    return a


def make(precision, hidden):
    import torch

    from turbomace import load
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    model = make_polar_model(zs=(11, 17), hidden=hidden, r_max=5.0, widths=(1.2, 2.5, 3.5, 4.5),
                             pbc_handling="auto")
    return load(export_model(model), radial="exact", device="cuda", precision=precision)


def sync():
    import torch

    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["ab", "prof", "time"])
    p.add_argument("--atoms", type=int, nargs="*", default=[64])
    p.add_argument("--precision", nargs="*", default=["fp64"])
    p.add_argument("--hidden", default="64x0e+64x1o")
    p.add_argument("--repeat", type=int, default=60)
    a = p.parse_args()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace.model import TurboMACE

    import subprocess

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())
    for prec in a.precision:
        tm = make(prec, a.hidden)
        for n in a.atoms:
            at = nacl(n)
            for i in range(8):  # warm up (graph capture, first calls)
                at.positions[0, 0] += 1e-4
                tm.compute(at)
            if a.mode == "prof":
                for i in range(3):
                    at.positions[0, 0] += 1e-4
                    print(f"--- {prec} {len(at)} atoms, call {i}", flush=True)
                    tm.compute(at)
                continue
            if a.mode == "time":  # median wall time of compute() (set TM_LR_GSUM etc. in the environment)
                ts = []
                for i in range(a.repeat):
                    at.positions[0, 0] += 1e-4
                    sync()
                    t0 = time.perf_counter()
                    r = tm.compute(at)
                    sync()
                    ts.append(1e3 * (time.perf_counter() - t0))
                ts = np.array(ts)
                print(f"{prec} {len(at)} atoms: median {np.median(ts):.3f} ms (q25-q75 {np.percentile(ts, 25):.3f}-"
                      f"{np.percentile(ts, 75):.3f}), energy {float(r['energy']):.10f} eV, "
                      f"max|F| {np.abs(r['forces']).max():.8f}", flush=True)
                continue
            real_mp, real_sp = TurboMACE._polar_multipoles, TurboMACE._spin_outputs

            def no_mp(self, N):
                return np.zeros(N), np.zeros((N, 3))

            def no_sp(self, N):
                return {}

            times = {"with": [], "without": []}
            for i in range(a.repeat):
                for name in (("with", "without") if i % 2 == 0 else ("without", "with")):
                    if name == "with":
                        TurboMACE._polar_multipoles, TurboMACE._spin_outputs = real_mp, real_sp
                    else:
                        TurboMACE._polar_multipoles, TurboMACE._spin_outputs = no_mp, no_sp
                    at.positions[0, 0] += 1e-4
                    sync()
                    t0 = time.perf_counter()
                    tm.compute(at)
                    sync()
                    times[name].append(1e3 * (time.perf_counter() - t0))
            TurboMACE._polar_multipoles, TurboMACE._spin_outputs = real_mp, real_sp
            w, wo = np.array(times["with"]), np.array(times["without"])
            print(f"{prec} {len(at)} atoms: with outputs median {np.median(w):.3f} ms "
                  f"(q25-q75 {np.percentile(w, 25):.3f}-{np.percentile(w, 75):.3f}), without {np.median(wo):.3f} ms "
                  f"({np.percentile(wo, 25):.3f}-{np.percentile(wo, 75):.3f}); difference {np.median(w) - np.median(wo):+.3f} ms "
                  f"({100 * (np.median(w) / np.median(wo) - 1):+.2f}%)", flush=True)


if __name__ == "__main__":
    main()

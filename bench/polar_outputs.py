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


def make(precision, hidden, pbc_handling="auto", open_cell=None, checkpoint=None):
    import torch

    from turbomace import load
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    if checkpoint:  # a released MACE-POLAR-1 model through mace-torch's loader
        from mace.calculators import MACECalculator

        mc = MACECalculator(model_paths=checkpoint, device="cpu", default_dtype="float64", model_type="PolarMACE")
        return load(export_model(mc.models[0]), radial="exact", device="cuda", precision=precision)
    model = make_polar_model(zs=(11, 17), hidden=hidden, r_max=5.0, widths=(1.2, 2.5, 3.5, 4.5),
                             pbc_handling=pbc_handling)
    return load(export_model(model), radial="exact", device="cuda", precision=precision, polar_open_cell=open_cell)


def cluster(n_atoms):
    """An open NaCl cluster whose cell is mace-torch's box around it: the given cell and the box give the same
    k-vectors, so a call in the box differs from one in the given cell by the extent read-back, the k-vector rebuild
    and the missing CUDA graph only."""
    at = nacl(n_atoms)
    at.pbc = False
    at.positions -= at.positions.min(0)
    ext = at.positions.max(0)
    at.set_cell(np.diag(ext + 2 * 5.0 + 1.0))
    return at


def sync():
    import torch

    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["ab", "prof", "time", "box"])
    p.add_argument("--atoms", type=int, nargs="*", default=[64])
    p.add_argument("--precision", nargs="*", default=["fp64"])
    p.add_argument("--hidden", default="64x0e+64x1o")
    p.add_argument("--checkpoint", help="a MACE-POLAR-1 .model file instead of the synthetic model (not for `box`)")
    p.add_argument("--repeat", type=int, default=60)
    a = p.parse_args()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace.model import TurboMACE

    import subprocess

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())
    if a.mode == "box":  # an open cluster in mace-torch's box against the same cluster in the given cell (= that box)
        for prec in a.precision:
            models = {"box": make(prec, a.hidden, "pbc", "box"), "given": make(prec, a.hidden, "pbc", "given")}
            for n in a.atoms:
                at = cluster(n)
                res = {}
                same = {name: tm.compute(at) for name, tm in models.items()}  # the same positions: the box is the cell
                print(f"{prec} {len(at)} atoms: box against the equal given cell at the same positions: energy "
                      f"{abs(float(same['box']['energy']) - float(same['given']['energy'])):.2e} eV, forces "
                      f"{np.abs(same['box']['forces'] - same['given']['forces']).max():.2e} eV/A", flush=True)
                for name, tm in models.items():
                    for i in range(8):
                        at.positions[0, 0] += 1e-4
                        tm.compute(at)
                times = {"box": [], "given": []}
                for i in range(a.repeat):
                    for name in (("box", "given") if i % 2 == 0 else ("given", "box")):
                        at.positions[0, 0] += 1e-4
                        sync()
                        t0 = time.perf_counter()
                        res[name] = models[name].compute(at)
                        sync()
                        times[name].append(1e3 * (time.perf_counter() - t0))
                b, g = np.array(times["box"]), np.array(times["given"])
                print(f"{prec} {len(at)} atoms cluster: box median {np.median(b):.3f} ms (q25-q75 "
                      f"{np.percentile(b, 25):.3f}-{np.percentile(b, 75):.3f}), given cell {np.median(g):.3f} ms "
                      f"({np.percentile(g, 25):.3f}-{np.percentile(g, 75):.3f}), box - given {np.median(b) - np.median(g):+.3f} ms; "
                      f"energy difference {abs(float(res['box']['energy']) - float(res['given']['energy'])):.2e} eV", flush=True)
        return
    for prec in a.precision:
        tm = make(prec, a.hidden, checkpoint=a.checkpoint)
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

            real_torch = TurboMACE._polar_outputs_torch

            def no_mp(self, N):
                return np.zeros(N), np.zeros((N, 3))

            def no_sp(self, N):
                return {}

            def no_torch(self, positions, system, N, S):  # the path compute() takes on CUDA (compute_torch)
                import torch

                f64 = dict(dtype=torch.float64, device=positions.device)
                out = {"charges": torch.zeros(N, **f64), "dipoles": torch.zeros((N, 3), **f64),
                       "dipole": torch.zeros((S, 3), **f64)}
                if self._spin_id is not None:
                    out.update(spins=torch.zeros(N, **f64), spin_charge_density=torch.zeros((N, 2, self._spin_width // 2), **f64))
                return out

            # the arms must differ: the read-back gives charges, the replacement zeros (add_output stays on in both)
            res_with = tm.compute(at)
            TurboMACE._polar_multipoles, TurboMACE._spin_outputs = no_mp, no_sp
            TurboMACE._polar_outputs_torch = no_torch
            res_without = tm.compute(at)
            TurboMACE._polar_multipoles, TurboMACE._spin_outputs = real_mp, real_sp
            TurboMACE._polar_outputs_torch = real_torch
            q_with, q_without = res_with.get("charges"), res_without.get("charges")
            print(f"  check: |charges| max with {np.abs(q_with).max() if q_with is not None else 'n/a'}, without "
                  f"{np.abs(q_without).max() if q_without is not None else 'n/a'}", flush=True)
            assert q_with is not None and np.abs(q_with).max() > 0 and (q_without is None or np.abs(q_without).max() == 0), \
                "the two arms are the same code"

            times = {"with": [], "without": []}
            for i in range(a.repeat):
                for name in (("with", "without") if i % 2 == 0 else ("without", "with")):
                    if name == "with":
                        TurboMACE._polar_multipoles, TurboMACE._spin_outputs = real_mp, real_sp
                        TurboMACE._polar_outputs_torch = real_torch
                    else:
                        TurboMACE._polar_multipoles, TurboMACE._spin_outputs = no_mp, no_sp
                        TurboMACE._polar_outputs_torch = no_torch
                    at.positions[0, 0] += 1e-4
                    sync()
                    t0 = time.perf_counter()
                    tm.compute(at)
                    sync()
                    times[name].append(1e3 * (time.perf_counter() - t0))
            TurboMACE._polar_multipoles, TurboMACE._spin_outputs = real_mp, real_sp
            TurboMACE._polar_outputs_torch = real_torch
            w, wo = np.array(times["with"]), np.array(times["without"])
            print(f"{prec} {len(at)} atoms: with outputs median {np.median(w):.3f} ms "
                  f"(q25-q75 {np.percentile(w, 25):.3f}-{np.percentile(w, 75):.3f}), without {np.median(wo):.3f} ms "
                  f"({np.percentile(wo, 25):.3f}-{np.percentile(wo, 75):.3f}); difference {np.median(w) - np.median(wo):+.3f} ms "
                  f"({100 * (np.median(w) / np.median(wo) - 1):+.2f}%)", flush=True)


if __name__ == "__main__":
    main()

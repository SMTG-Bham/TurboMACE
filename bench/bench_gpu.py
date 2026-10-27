"""GPU benchmark (cluster): TurboMACE CUDA vs mace-torch (eager, optional cuEquivariance).

Usage: python bench/bench_gpu.py model_path [n_rep ...]
"""

import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from bench_cpu import structure  # noqa: E402

import turbomace  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402


def cuda_time(fn, n=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    from mace.calculators import MACECalculator

    path = sys.argv[1]
    reps = [int(x) for x in sys.argv[2:]] or [3, 5, 8]
    torch.set_default_dtype(torch.float64)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    prog = export_model(raw)
    tm = turbomace.load(prog, device="cuda")
    variants = {"mace-eager": dict(enable_cueq=False)}
    try:
        import cuequivariance_torch  # noqa: F401
        variants["mace-cueq"] = dict(enable_cueq=True)
    except ImportError:
        pass
    calcs = {k: MACECalculator(model_paths=path, device="cuda", default_dtype="float64", **v)
             for k, v in variants.items()}
    for n in reps:
        at = structure(n)
        line = f"N={len(at):6d}"
        res = {}
        for k, calc in calcs.items():
            at.calc = calc

            def run():
                calc.reset()
                return at.get_forces()
            res[k] = cuda_time(run, 5)
            line += f"  {k} {res[k]*1e3:8.1f} ms"
        from turbomace.neighbors import build_graph
        g, _, _ = build_graph([at], tm.r_max, tm.species_of)
        dev = torch.device("cuda")
        T = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa
        args = (T(g.positions, torch.float64), T(g.species, torch.int32), T(g.system, torch.int32),
                T(g.sender, torch.int32), T(g.receiver, torch.int32), T(g.shifts, torch.float64), 1)
        tm.compute_torch(*args, version=11)
        t = cuda_time(lambda: tm.compute_torch(*args, version=11), 20)
        out = tm.compute_torch(*args, version=11)
        at.calc = calcs["mace-eager"]
        f_ref = at.get_forces()
        df = np.abs(out["forces"].cpu().numpy() - f_ref).max()
        line += f"  turbomace {t*1e3:7.2f} ms  (x{res['mace-eager']/t:.1f} vs eager)  |dF| {df:.1e}"
        print(line, flush=True)


if __name__ == "__main__":
    main()

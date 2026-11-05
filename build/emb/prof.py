"""Profile what the joint embedding adds per call (embedding agent, #23).

python prof.py <variant> <n_cpu> <n_cuda> [reps]
Prints per engine: _set_features alone, compute_graph (fixed version), compute_torch (CUDA), ASE step.
"""
import os, sys, time, statistics as st
import numpy as np
import torch
from ase.build import bulk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from helpers import make_model  # noqa: E402
from model_cases import VARIANTS  # noqa: E402
import turbomace  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.neighbors import build_graph  # noqa: E402

variant = sys.argv[1] if len(sys.argv) > 1 else "embedding"
n_cpu = int(sys.argv[2]) if len(sys.argv) > 2 else 500
n_cuda = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 15
only = os.environ.get("ONLY", "")
path = os.path.join(os.path.dirname(__file__), f"{variant}_prod.tmace")
if not os.path.exists(path):
    kw = dict(VARIANTS[variant])
    kw.update(hidden="128x0e+128x1o", max_ell=3, r_max=5.0, zs=(1, 6, 7, 8))
    m = make_model(**kw)
    export_model(m, head=(kw.get("heads") or [None])[0]).save(path)


def structure(n, seed=0):
    a0 = bulk("C", "diamond", a=3.57, cubic=True)
    k = max(1, round((n / 8) ** (1 / 3)))
    a = a0 * (k, k, max(1, round(n / (8 * k * k))))
    rng = np.random.default_rng(seed)
    a.set_atomic_numbers(rng.choice([1, 6, 7, 8], size=len(a)))
    a.rattle(0.05, seed=seed)
    a.info["charge"] = 1
    a.info["spin"] = 2
    return a


def med(f, n=reps, warm=3):
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return st.median(ts) * 1e3


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


for dev, prec in (("cpu", "fp64"), ("cpu", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")):
    if only and only not in f"{dev}/{prec}":
        continue
    for n in ([n_cpu] if dev == "cpu" else [64, n_cuda]):
        model = turbomace.load(path, device=dev, precision=prec)
        at = structure(n)
        g = build_graph([at], model.r_max, model.species_of)[0]
        g.version = turbomace.next_graph_version()
        feats = {"total_charge": np.array([1.0]), "total_spin": np.array([2.0])}
        N = len(at)
        t_feat = med(lambda: (model._set_features(g.system, 1, feats), sync(dev)))
        t_graph = med(lambda: (model.compute_graph(g, True, True, features=feats), sync(dev)))
        line = f"{variant} {dev}/{prec} N={N} E={len(g.sender)}: set_features {t_feat:.3f} ms, compute_graph {t_graph:.3f} ms"
        if dev == "cuda":
            T = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device="cuda").contiguous()  # noqa: E731
            pos, sp, sy = T(g.positions, torch.float64), T(g.species, torch.int32), T(g.system, torch.int32)
            snd, rcv, sh = T(g.sender, torch.int32), T(g.receiver, torch.int32), T(g.shifts, torch.float64)
            ft = {k: torch.as_tensor(v) for k, v in feats.items()}
            t_feat_t = med(lambda: (model._set_features(sy, 1, ft), sync(dev)))
            t_torch = med(lambda: (model.compute_torch(pos, sp, sy, snd, rcv, sh, 1, g.version, True, True, ft),
                                   sync(dev)))
            line += f", set_features(torch) {t_feat_t:.3f} ms, compute_torch {t_torch:.3f} ms"
        from turbomace.ase import TurboMACECalculator
        calc = TurboMACECalculator(model)
        at.calc = calc
        rng = np.random.default_rng(1)

        def step():
            at.positions += 1e-4 * rng.standard_normal((N, 3))
            at.get_forces(); at.get_stress()
        t_ase = med(step)
        line += f", ASE step {t_ase:.3f} ms"
        print(line, flush=True)

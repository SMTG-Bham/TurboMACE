"""Common harness of the comprehensive benchmark set (archive/reports/benchmark-plan.md).

One fresh subprocess per (package, case); every record is one JSON line in
``bench/baselines/plan-2026-11/<row>-<package>.jsonl``.

Driver:   python -m bench.plan.common run --row P1 --pkgs tm,mt --sizes 2,3,4 --prec fp32 ...   (see ``--help``)
Worker:   python -m bench.plan.common worker '<case json>'      (called by the driver inside the package's env)

Packages (key -> environment script in ``scripts/cluster/envs/``):
  tm       TurboMACE CUDA; scope ``graph`` (engine on a prepared graph, compute_torch) or ``e2e`` (TurboMACE.compute)
  mt       mace-torch (e3nn); scope ``graph`` (model forward on a prebuilt batch) or ``ase`` (MACECalculator)
  mt-cueq  mace-torch + cuEquivariance (enable_cueq); same scopes as mt
  sx-cap, sx-thr  Symmetrix-XL 0.1.1, execution_profile capacity / speed; scope ``ase`` only (no graph entry point)
  mt-cueq13, mt-oeq  mace-torch 0.3.17 + cuEquivariance 0.13 / OpenEquivariance 0.8 (pip torch, env ``cueq13``)
  ts-mt-cueq13  torch-sim 0.6.2 driving that mace-torch model converted to cuEquivariance (env ``cueq13``; #123)
  sx012-cap, sx012-thr  Symmetrix-XL 0.1.2 (env ``sx012``), as sx-cap / sx-thr
  sx020-cap, sx020-thr  Symmetrix-XL 0.2.0 PyPI wheels, CUDA sm80 backend (env ``sx020``; #369), as sx-cap / sx-thr;
           ``variant`` ``{"sx_json": "<name>"}`` picks ``cache/sxjson020/<name>.json`` (default: the model key)
  ref     mace-torch fp64 reference (not timed): writes the fidelity reference arrays

Output: ``bench/baselines/plan-2026-11`` of the TurboMACE-data-store clone (``TM_DATA_STORE``, default ``../TurboMACE-data-store``) unless ``TM_BENCH_OUT`` names another directory (the competitor matrix
uses ``bench/baselines/compete-2026-11``); ``TM_BENCH_DEVICE`` labels the device (default ``A100-80``).
Every record also has ``setup_s`` (building the calculator/model) and ``first_call_s`` (the first evaluation,
including JIT compilation and table builds).

Fidelity: before timing, energy, forces and stress of the SAME structure are compared with the mace-torch fp64
reference (cached in ``bench/plan/cache``). Gate (``fidelity.ok``): energy/atom <= 1e-3 eV (fp32) / 1e-6 (fp64),
max force <= 5e-3 (fp32) / 1e-6 (fp64) eV/A, max stress <= 5e-4 (fp32) / 1e-6 eV/A^3; ``ok`` is None when
no reference exists (system larger than FID_MAX_ATOMS or batched cases).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # worktree root
# results go to a TurboMACE-data-store clone beside the checkout (TM_DATA_STORE names another one)
DATA_STORE = Path(os.environ.get("TM_DATA_STORE") or ROOT.parent / "TurboMACE-data-store")
OUT_DIR = Path(os.environ.get("TM_BENCH_OUT") or DATA_STORE / "bench" / "baselines" / "plan-2026-11")
DEVICE = os.environ.get("TM_BENCH_DEVICE", "A100-80")
ENVS = ROOT / "scripts" / "cluster" / "envs"
CACHE = HERE / "cache"
TM = Path("/rds/projects/s/scanlodo-sse-workflows/TurboMACE")  # the cluster project root (scripts/cluster/envs/_caches.sh: TM_PROJECT)
FID_MAX_ATOMS = 3000
TOL = {"fp32": (1e-3, 5e-3, 5e-4), "fp64": (1e-6, 1e-6, 1e-6)}

MODELS = {
    "omat0": dict(mt=TM / "models/mace-omat-0-medium.model", tm=TM / "omat.tmace", sx=TM / "sxl/omat.json",
                  elements=(38, 22, 8)),
    "mpa0": dict(mt=TM / "models/mace-mpa-0-medium.model", tm=TM / "models/mpa0.tmace", sx=CACHE / "sxjson/mpa0.json",
                 elements=(38, 22, 8)),
    "mp0b3": dict(mt=Path("/rds/projects/s/scanlodo-sse-workflows/Li-S-N/mace/foundation_models/mace-mp-0b3-medium.model"),
                  tm="program", sx=CACHE / "sxjson/mp0b3.json", elements=(38, 22, 8)),
    "off23s": dict(mt=TM / "models/MACE-OFF23_small.model", tm=TM / "models/off_small.tmace", sx=CACHE / "sxjson/off23s.json", elements=(1, 6, 8)),
    "off23m": dict(mt=TM / "models/MACE-OFF23_medium.model", tm=TM / "models/off_medium.tmace", sx=CACHE / "sxjson/off23m.json", elements=(1, 6, 8)),
    # MACE-MP-0a small (the 2023-12-10 "small" checkpoint of mace-foundations); exported to a program at load time
    "mp0a-s": dict(mt=TM / "models/2023-12-10-mace-128-L0_energy_epoch-249.model", tm="program",
                   sx=CACHE / "sxjson/mp0a-s.json", elements=(29,)),
}
ENV = {"tm": "tm", "mt": "tm", "ref": "tm", "mt-cueq": "cueq", "sx-cap": "sx", "sx-thr": "sx",
       "ase-tm": "tm", "ase-mt": "tm", "ts-tm": "tm", "ts-mt": "tm",
       "mt-cueq13": "cueq13", "mt-oeq": "cueq13", "ts-mt-cueq13": "cueq13", "sx012-cap": "sx012", "sx012-thr": "sx012",
       "sx020-cap": "sx020", "sx020-thr": "sx020",
       "tm-tiled": "tm"}  # package -> scripts/cluster/envs/<env>.sh, for every plan driver (common, drv, kernels, capacity)
SX_PACKAGES = ("sx-cap", "sx-thr", "sx012-cap", "sx012-thr", "sx020-cap", "sx020-thr")
MT_PACKAGES = ("mt", "mt-cueq", "mt-cueq13", "mt-oeq")
KEYS = ("row", "package", "model", "device", "precision", "structure", "spec", "atoms", "batch", "outputs", "scope",
        "threads", "variant")


def affinity_cpus() -> int:
    """CPUs this process may run on: the affinity mask on Linux; os.cpu_count() where there is none (macOS)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class Unsupported(Exception):
    pass


def add_capacity_workload(parser):
    """Select jittered calls or a continuous velocity-Verlet trajectory."""
    def positive_count(value):
        n = int(value)
        if n < 1:
            raise argparse.ArgumentTypeError("must be a positive integer")
        return n

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calls", type=positive_count, default=3, help="number of jittered E/F/S evaluations (default 3)")
    mode.add_argument("--md-steps", type=positive_count, help="consecutive NVE steps after the initial E/F/S call")


def is_oom(msg):
    """The plan drivers' allocation-failure rule (drv, kernels): an exception message or a worker's stderr."""
    m = msg.lower()
    return ("out of memory" in m or "outofmemory" in m or "cudamalloc" in m or "bad_alloc" in m
            or "failed to allocate" in m or "oom" in m.split())


def resolve(name):
    """Model record. ``syn:<variant>[:<channels>]``: random-weight mace-torch model from
    tests/support/model_cases.VARIANTS, cached as a pickled fp64 model (written in the tm env, read everywhere); tm
    loads its exported program."""
    if name in MODELS:
        return MODELS[name]
    if not name.startswith("syn:"):
        raise ValueError(name)
    parts = name.split(":")
    variant, ch = parts[1], int(parts[2]) if len(parts) > 2 else None
    path = CACHE / f"syn-{variant}-{ch or 'def'}.model"
    if not path.exists():
        import torch
        from support.model_cases import VARIANTS  # the test package's variant table (tests/ on PYTHONPATH)
        from turbomace._testing import make_model
        kw = dict(VARIANTS[variant])
        if ch:
            kw["hidden"] = f"{ch}x0e+{ch}x1o"
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(make_model(**kw), path)
    return dict(mt=path, tm="program", sx=None, elements=(1, 6, 8))


# ------------------------------------------------------------------ structures
def make_structure(kind: str, spec, seed: int = 1, rattle: float = 0.02):
    """Deterministic test structure. ``srtio3``: cubic perovskite supercell, ``spec`` = repeats (n or (a,b,c))."""
    import numpy as np
    from ase.spacegroup import crystal

    if kind == "srtio3":
        at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                     spacegroup=221, cellpar=[3.905] * 3 + [90] * 3)
        rep = (spec,) * 3 if isinstance(spec, int) else tuple(spec)
        at = at.repeat(rep)
        at.rattle(rattle, seed=seed)
        return at
    if kind == "water":
        from ase.build import molecule
        n = int(spec)
        w = molecule("H2O")
        rng = np.random.default_rng(seed)
        rep = max(1, round(n ** (1 / 3)))
        from ase import Atoms
        out = Atoms(cell=[3.1 * rep] * 3, pbc=True)
        for i in range(rep):
            for j in range(rep):
                for k in range(rep):
                    m = w.copy()
                    m.rotate(rng.uniform(0, 360), rng.normal(size=3))
                    m.translate([3.1 * i + 1.5, 3.1 * j + 1.5, 3.1 * k + 1.5])
                    out += m
        out.rattle(0.02, seed=seed)
        return out
    if kind == "cho":  # rattled diamond cell with random H/C/O, 8 n^3 atoms
        import numpy as np
        from ase.build import bulk
        at = bulk("C", "diamond", a=5.43, cubic=True).repeat((int(spec),) * 3)
        at.rattle(0.05, seed=seed)
        at.set_atomic_numbers(np.random.default_rng(seed).choice([1, 6, 8], size=len(at)))
        return at
    if kind == "cupoly":
        return cu_polycrystal(int(spec), seed=seed, rattle=rattle)
    raise ValueError(kind)


def cu_polycrystal(n: int, seed: int = 1, rattle: float = 0.02, a0: float = 3.615, dmin: float = 2.0):
    """Periodic Voronoi polycrystal of fcc Cu in a cubic box of edge ``n * a0`` (about 4 n^3 atoms), #495.

    Our own test structure (no competitor defines one): ``max(4, min(64, 4 n^3 // 10000))`` grains, about 10,000
    atoms each, seeded uniformly at random with random orientations. Each grain keeps its lattice sites whose nearest
    seed (periodic) is its own; of two atoms closer than ``dmin`` across a boundary, the later one is dropped."""
    import numpy as np
    from ase import Atoms
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    L = n * a0
    grains = max(4, min(64, 4 * n**3 // 10000))
    seeds = rng.uniform(0, L, size=(grains, 3))
    rots = Rotation.random(grains, random_state=seed).as_matrix()
    tree = cKDTree(seeds, boxsize=L)
    # radius of each Voronoi cell, from a coarse sample grid (plus a lattice-cell margin)
    g = (np.arange(48) + 0.5) * (L / 48)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    d, owner = tree.query(grid)
    radius = np.array([d[owner == i].max() if np.any(owner == i) else L / 2 for i in range(grains)]) + 2 * a0
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a0
    pos = []
    for i in range(grains):
        k = int(np.ceil(radius[i] / a0)) + 1
        r = np.arange(-k, k + 1) * a0
        cells = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 1, 3)
        p = (cells + basis).reshape(-1, 3)
        p = p[np.linalg.norm(p, axis=1) <= radius[i]] @ rots[i].T + seeds[i]
        p %= L
        p[p >= L] = 0.0  # float rounding of the modulo; cKDTree's periodic box needs [0, L)
        p = p[tree.query(p)[1] == i]
        pos.append(p)
    pos = np.concatenate(pos)
    drop = np.zeros(len(pos), bool)
    for a, b in sorted(cKDTree(pos, boxsize=L).query_pairs(dmin)):
        if not drop[a] and not drop[b]:
            drop[b] = True
    at = Atoms(numbers=np.full(int((~drop).sum()), 29), positions=pos[~drop], cell=[L] * 3, pbc=True)
    at.rattle(rattle, seed=seed)
    return at


def structure_batch(case):
    return [make_structure(case["structure"], case["spec"], seed=1 + i) for i in range(case.get("batch", 1))]


# ------------------------------------------------------------------ provenance
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def provenance(pkg):
    import torch
    import importlib.metadata as md

    p = {"git_rev": sh(f"git -C {ROOT} rev-parse --short HEAD"), "node": socket.gethostname(),
         "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "affinity_cpus": affinity_cpus(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
         "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if torch.cuda.is_available():
        p["gpu"] = torch.cuda.get_device_name(0)
        p["driver"] = sh("nvidia-smi --query-gpu=driver_version,clocks.sm,clocks.mem --format=csv,noheader | head -1")
    if os.environ.get("SYMMETRIX_BACKEND"):
        p["symmetrix_backend"] = os.environ["SYMMETRIX_BACKEND"]
    for name in ("mace-torch", "symmetrix-xl", "symmetrix-xl-cuda12-sm80", "cuequivariance", "cuequivariance-torch", "openequivariance", "e3nn"):
        try:
            p[name] = md.version(name)
        except Exception:
            pass
    if pkg == "tm":
        try:
            import turbomace
            p["turbomace_file"] = str(turbomace.__file__)
        except Exception:
            pass
    return p


def gpu_mem_mb():
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


# ------------------------------------------------------------------ timing helpers
def n_samples(t):
    return int(min(50, max(15, 8.0 / max(t, 1e-6))))


def cuda_event_samples(fn, n):
    """Time exactly n enqueued calls; warm-up and sample selection belong to the caller."""
    import torch

    out = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return out


def time_cuda(fn):
    """fn() enqueues the call. CUDA-event timed (ms per call), warm-up first, >= 15 samples."""
    import torch

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    n = n_samples(time.perf_counter() - t0)
    return cuda_event_samples(fn, n)


def time_wall(fn):
    """Synchronous call (host results), perf_counter. ms."""
    import torch

    for _ in range(3):
        fn()
    t0 = time.perf_counter()
    fn()
    n = n_samples(time.perf_counter() - t0)
    out = []
    for _ in range(n):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def metric(ms, atoms, batch):
    med = statistics.median(ms)
    return {"atom_steps_per_s": atoms * batch / (med * 1e-3), "ms_per_call": med, "ms_min": min(ms), "ms_max": max(ms)}


# ------------------------------------------------------------------ adapters: build a "runner" per package
# A runner returns (call, kind, result_fn): call() performs one evaluation; result_fn() -> (E, F(N,3), S(3,3)|None) numpy.
def outputs_flags(case):
    o = case["outputs"]
    return "f" in o, "s" in o


def stress_voigt_to_3x3(v):
    import numpy as np
    v = np.asarray(v)
    if v.shape == (3, 3):
        return v
    return np.array([[v[0], v[5], v[4]], [v[5], v[1], v[3]], [v[4], v[3], v[2]]])


def load_tm(case, m=None):
    """TurboMACE CUDA model for the case; ``variant`` may set ``spline_tol``, ``radial`` and ``tile``
    (``"off"``: untiled, an int: that many rows per tile, default: the engine's automatic choice)."""
    import torch
    import turbomace

    m = m or resolve(case["model"])
    if m["tm"] is None:
        raise Unsupported("no .tmace file for this model")
    v = case.get("variant") or {}
    if v.get("graph") is not None:
        os.environ["TM_GRAPH"] = str(int(v["graph"]))
    kw = {}
    if v.get("spline_tol") is not None:
        kw["spline_tol"] = v["spline_tol"]
    if v.get("radial"):
        kw["radial"] = v["radial"]
    if m["tm"] == "program":
        from turbomace.export.mace_export import export_model
        src = export_model(torch.load(str(m["mt"]), map_location="cpu", weights_only=False))
    else:
        src = str(m["tm"])
    tm = turbomace.load(src, device=os.environ.get("G1_DEV", "cuda"), precision=case["precision"], **kw)
    t = v.get("tile")
    if t == "off":
        tm.engine.auto_tile = False
        tm.engine.tile_rows = 0
    elif t:
        tm.engine.auto_tile = True
        tm.engine.tile_rows = int(t)
    return tm


def build_tm(case):
    import numpy as np
    import torch
    import turbomace

    m = resolve(case["model"])
    if m["tm"] is None:
        raise Unsupported("no .tmace file for this model")
    tm = load_tm(case, m)
    ats = structure_batch(case)
    want_f, want_s = outputs_flags(case)
    if case["scope"] == "e2e":
        def call():
            return tm.compute(ats if len(ats) > 1 else ats[0], forces=want_f, stress=want_s)

        def result():
            r = tm.compute(ats[0] if len(ats) == 1 else ats, forces=True, stress=True)
            return (float(np.atleast_1d(r["energy"])[0]), np.asarray(r["forces"])[:len(ats[0])],
                    np.asarray(r["stress"]).reshape(-1, 3, 3)[0])
        return call, "wall", result

    from turbomace._graph_version import next_graph_version
    from turbomace.neighbors import batched_neighbor_list

    dev = torch.device("cuda")
    S = len(ats)
    counts = np.array([len(a) for a in ats])
    f64 = dict(dtype=torch.float64, device=dev)
    pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), **f64).contiguous()
    cell = torch.as_tensor(np.stack([a.cell.array for a in ats]), **f64)
    pbc = torch.as_tensor(np.stack([a.pbc for a in ats]), dtype=torch.bool, device=dev)
    system = torch.repeat_interleave(torch.arange(S, device=dev), torch.as_tensor(counts, device=dev))
    snd, rcv, esys, sh_ = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, S, compact=True)
    species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in ats])), device=dev)
    sys32 = system.to(torch.int32)
    version = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, sh_, S, version)
    del snd, rcv, sh_, esys
    cellc = cell.contiguous()

    def run(f, s):
        return tm.compute_torch(pos, species, sys32, None, None, None, S, version, forces=f, virial=s, cells=cellc)

    def call():
        run(want_f, want_s)

    def result():
        r = run(True, True)
        vol = abs(float(np.linalg.det(ats[0].cell.array)))
        e = float(r["energy"].cpu().numpy().reshape(-1)[0])
        return (e, r["forces"].cpu().numpy()[:len(ats[0])], r["dE_dstrain"].cpu().numpy().reshape(-1, 3, 3)[0] / vol)
    return call, "cuda", result


def _mace_calc(case, cueq, oeq=False):
    import torch
    from mace.calculators import MACECalculator

    m = resolve(case["model"])
    dt = "float32" if case["precision"] == "fp32" else "float64"
    if (case.get("variant") or {}).get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    kw = dict(enable_oeq=True) if oeq else {}
    return MACECalculator(model_paths=str(m["mt"]), device="cuda", default_dtype=dt, enable_cueq=cueq, **kw)


def ase_runner(at, calc, want_f, want_s):
    """Reset on every measured call; always collect E/F/S for fidelity separately."""
    import numpy as np

    at.calc = calc

    def call():
        calc.reset()
        at.get_potential_energy()
        if want_f:
            at.get_forces()
        if want_s:
            at.get_stress()

    def result():
        calc.reset()
        return float(at.get_potential_energy()), np.array(at.get_forces()), stress_voigt_to_3x3(at.get_stress())
    return call, "wall", result


def build_mt(case, cueq=False, force_dtype=None, oeq=False):
    import numpy as np
    import torch
    from mace import data as mace_data
    from mace.tools import torch_geometric, torch_tools

    if force_dtype:
        case = {**case, "precision": force_dtype}
    calc = _mace_calc(case, cueq, oeq)
    ats = structure_batch(case)
    want_f, want_s = outputs_flags(case)
    if case["scope"] == "ase":
        return ase_runner(ats[0], calc, want_f, want_s)

    keyspec = mace_data.KeySpecification(info_keys=calc.info_keys, arrays_keys=dict(calc.arrays_keys))
    graphs = []
    with torch_tools.default_dtype(calc.default_dtype):
        for a in ats:
            cfg = mace_data.config_from_atoms(a, key_specification=keyspec, head_name=calc.head)
            graphs.append(mace_data.AtomicData.from_config(cfg, z_table=calc.z_table, cutoff=calc.r_max,
                                                           heads=calc.available_heads))
    batch = torch_geometric.Batch.from_data_list(graphs).to("cuda")
    model = calc.models[0]
    n0 = len(ats[0])

    def run(f, s):
        return model(batch.to_dict(), compute_force=f, compute_stress=s, training=False)

    def call():
        run(want_f, want_s)

    def result():
        r = run(True, True)
        return (float(r["energy"][0]), r["forces"][:n0].detach().cpu().numpy().astype(float),
                r["stress"][0].detach().cpu().numpy().astype(float))
    return call, "cuda", result


def build_sx(case, profile):
    import numpy as np

    m = resolve(case["model"])
    # each Symmetrix release extracts its own JSON (sxjson012/<model>.json for 0.1.2, made by bench/plan/sx_extract.sh, archived in TurboMACE-data-store under archive/bench-retired-2026-11/)
    v = case.get("variant") or {}
    if case["package"].startswith("sx020"):
        sx = CACHE / "sxjson020" / f"{v.get('sx_json') or case['model']}.json"
    else:
        sx = CACHE / "sxjson012" / f"{case['model']}.json" if case["package"].startswith("sx012") else m["sx"]
    if sx is None or not Path(sx).exists():
        raise Unsupported(f"Symmetrix JSON not available for this model ({sx})")
    from symmetrix import Symmetrix

    kw = v.get("sx_kw") or {}
    dtype = "float32" if case["precision"] == "fp32" else "float64"
    if case["package"].startswith("sx020"):
        # 0.2.0 rejects use_kokkos (retired); literal "direct" keeps the requested profile (its aliases switch to speed)
        calc = Symmetrix(str(sx), dtype=dtype, streamed_edges="direct", execution_profile=profile, **kw)
    else:
        calc = Symmetrix(str(sx), dtype=dtype, use_kokkos=True, execution_profile=profile, **kw)
    ats = structure_batch(case)
    want_f, want_s = outputs_flags(case)
    if case["scope"] != "ase":
        raise Unsupported("Symmetrix-XL has no graph-only entry point: scope ase only")
    if len(ats) > 1:
        # serial evaluation of the batch members
        for a in ats:
            a.calc = calc
    base = [a.positions.copy() for a in ats]
    rng = np.random.default_rng(0)
    # a new configuration every call without timing the random draw (#108: about 40 ns per atom, which the
    # TurboMACE runners do not pay): one displacement per member, drawn here, its sign flipped each call
    noise = [1e-3 * rng.normal(size=b.shape) for b in base]
    sign = [1.0]

    def once(a, b, d):
        a.positions = b + sign[0] * d
        a.get_potential_energy()
        if want_f:
            a.get_forces()
        if want_s:
            a.get_stress()

    def call():
        sign[0] = -sign[0]
        for a, b, d in zip(ats, base, noise):
            a.calc = calc
            once(a, b, d)

    def result():
        a = ats[0]
        a.calc = calc
        a.positions = base[0]
        calc.reset() if hasattr(calc, "reset") else None
        return float(a.get_potential_energy()), np.array(a.get_forces()), stress_voigt_to_3x3(a.get_stress())
    return call, "wall", result


def build_ase_tm(case):
    """TurboMACECalculator through ASE (scope ase): energy, forces, stress of an unchanged Atoms, calculator reset
    every call (as the mace-torch ASE path), so the cost includes the calculator layer, the neighbour list
    and the host transfer of the results."""
    from turbomace.ase import TurboMACECalculator

    calc = TurboMACECalculator(load_tm(case))
    return ase_runner(structure_batch(case)[0], calc, *outputs_flags(case))


def _ts_runner(case, model, dtype):
    """torch-sim ``ModelInterface`` forward on a SimState of the batch; positions are replaced by one of 8
    jittered copies (1e-3 A, inside any Verlet skin) each call, so a model that reuses its neighbour list
    does so as it would in dynamics."""
    import numpy as np
    import torch
    import torch_sim as ts

    ats = structure_batch(case)
    state = ts.initialize_state(ats, device=torch.device("cuda"), dtype=dtype)
    base = state.positions.clone()
    g = torch.Generator(device="cuda").manual_seed(0)
    ring = [base + 1e-3 * torch.randn(base.shape, generator=g, device="cuda", dtype=base.dtype) for _ in range(8)]
    k = [0]
    n0 = len(ats[0])

    def call():
        state.positions = ring[k[0] % 8]
        k[0] += 1
        model(state)

    def result():
        state.positions = base
        r = model(state)
        s = r["stress"].detach().cpu().double().numpy().reshape(-1, 3, 3)[0] if "stress" in r else None
        return (float(r["energy"].detach().cpu().double().numpy().reshape(-1)[0]),
                r["forces"].detach().cpu().double().numpy()[:n0], s)
    return call, "cuda", result


def build_ts_tm(case):
    import torch
    from turbomace.torchsim import TorchSimModel

    want_f, want_s = outputs_flags(case)
    model = TorchSimModel(load_tm(case), compute_forces=want_f, compute_stress=want_s)
    call, kind, result = _ts_runner(case, model, torch.float64)
    return call, kind, result


def build_ts_mt(case):
    import torch
    from torch_sim.models.mace import MaceModel

    m = resolve(case["model"])
    want_f, want_s = outputs_flags(case)
    f32 = case["precision"] == "fp32"
    dt = torch.float32 if f32 else torch.float64
    model = MaceModel(model=str(m["mt"]), device=torch.device("cuda"), dtype=dt, compute_forces=want_f,
                      compute_stress=want_s)
    return _ts_runner(case, model, dt)


def build(case):
    pkg = case["package"]
    if pkg == "tm":
        return build_tm(case)
    if pkg == "mt":
        return build_mt(case)
    if pkg == "ase-tm":
        return build_ase_tm(case)
    if pkg == "ts-tm":
        return build_ts_tm(case)
    if pkg == "ts-mt":
        return build_ts_mt(case)
    if pkg in ("mt-cueq", "mt-cueq13"):
        return build_mt(case, cueq=True)
    if pkg == "mt-oeq":
        return build_mt(case, oeq=True)
    if pkg == "ref":
        return build_mt({**case, "scope": "graph", "precision": "fp64", "batch": 1}, force_dtype="fp64")
    if pkg in SX_PACKAGES:
        return build_sx(case, "capacity" if pkg.endswith("-cap") else "speed")
    raise ValueError(pkg)


def ref_path(case):
    return CACHE / f"ref-{case['model']}-{case['structure']}-{'x'.join(map(str, [case['spec']] if isinstance(case['spec'], int) else case['spec']))}.npz"


def fidelity(case, result):
    import numpy as np

    p = ref_path(case)
    if case.get("batch", 1) != 1 or not p.exists():
        return {"E": None, "F": None, "S": None, "ok": None}
    z = np.load(p)
    e, f, s = result()
    n = len(f)
    fe = abs(e - float(z["E"])) / n
    ff = float(np.max(np.abs(f - z["F"])))
    fs = float(np.max(np.abs(s - z["S"])))
    te, tf, ts = TOL[case["precision"]]
    return {"E": fe, "F": ff, "S": fs, "ok": bool(fe <= te and ff <= tf and fs <= ts)}


def worker(case):
    import numpy as np
    import torch

    rec = {k: case[k] for k in KEYS if k in case}
    rec.update(status="ok", reason="", metric=None, samples=0, fidelity=None)
    print("affinity cpus:", affinity_cpus(), flush=True)
    try:
        resolve(case["model"])
        t0 = time.perf_counter()
        call, kind, result = build(case)
        rec["setup_s"] = time.perf_counter() - t0
        if case["package"] != "ref":
            t0 = time.perf_counter()
            call()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rec["first_call_s"] = time.perf_counter() - t0
        if case["package"] == "ref":
            e, f, s = result()
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(ref_path(case), E=e, F=f, S=s)
            rec["reason"] = "reference written"
        else:
            rec["fidelity"] = fidelity(case, result)
            ms = (time_cuda if kind == "cuda" else time_wall)(call)
            rec["metric"] = metric(ms, case["atoms"], case.get("batch", 1))
            rec["metric"]["peak_mem_mb"] = gpu_mem_mb()
            rec["samples"] = len(ms)
    except Unsupported as ex:
        rec.update(status="unsupported", reason=str(ex))
    except Exception as ex:  # noqa
        msg = f"{type(ex).__name__}: {ex}"
        oom = "out of memory" in msg.lower() or "outofmemory" in msg.lower() or "cudamalloc" in msg.lower() \
            or "bad_alloc" in msg.lower()
        rec.update(status="oom" if oom else "failed", reason=msg[:500])
    rec["provenance"] = provenance(case["package"])
    print("RESULT " + json.dumps(rec), flush=True)


# ------------------------------------------------------------------ driver
def run_worker_process(command, timeout, env=None):
    """Capture one worker process group, killing and draining the whole group on timeout."""
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, env=env)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    return proc.returncode, out, err


def run_case(case, timeout=900):
    """Run one case in a fresh subprocess; returns the record (never raises)."""
    pkg = case["package"]
    cmd = ["bash", str(ENVS / f"{ENV[pkg]}.sh"), "python", "-m", case.get("module", "bench.plan.common"), "worker",
           json.dumps(case)]
    base = {k: case[k] for k in KEYS if k in case}
    t0 = time.time()
    try:
        returncode, out, err = run_worker_process(cmd, timeout)
    except subprocess.TimeoutExpired:
        return {**base, "status": "failed", "reason": f"timeout after {timeout}s", "metric": None, "samples": 0,
                "fidelity": None, "provenance": {"node": socket.gethostname()}}
    for line in reversed(out.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    tail = " | ".join((err or "").strip().splitlines()[-3:])
    oom = "out of memory" in (err or "").lower() or "bad_alloc" in (err or "").lower()
    return {**base, "status": "oom" if oom else "failed",
            "reason": f"worker exit {returncode} after {time.time()-t0:.0f}s: {tail[:400]}", "metric": None,
            "samples": 0, "fidelity": None, "provenance": {"node": socket.gethostname()}}


def append(rec):
    if not os.environ.get("TM_BENCH_OUT") and not DATA_STORE.is_dir():
        raise SystemExit(f"no TurboMACE-data-store clone at {DATA_STORE}: clone it there, or set TM_DATA_STORE "
                         "(or TM_BENCH_OUT) to say where results go")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f = OUT_DIR / f"{rec['row']}-{rec['package']}.jsonl"
    with open(f, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def atoms_of(structure, spec):
    return len(make_structure(structure, spec))


def parse_spec(s):
    return int(s) if s.isdigit() else tuple(int(x) for x in s.split("x"))


def driver(a):
    pkgs = a.pkgs.split(",")
    precs = a.prec.split(",")
    specs = [parse_spec(s) for s in a.sizes.split(",")]
    outs = a.outputs.split(",")
    batches = [int(b) for b in a.batches.split(",")]
    for spec in specs:
        n = atoms_of(a.structure, spec)
        for prec in precs:
            for out in outs:
                for batch in batches:
                    for pkg in pkgs:
                        if pkg.startswith("sx") and prec == "fp64" and a.skip_sx_fp64:
                            continue
                        scope = a.scope if not pkg.startswith("sx") else "ase"
                        if pkg in a.skip_after_fail:  # package already failed/oom at a smaller size
                            continue
                        case = dict(row=a.row, package=pkg, model=a.model, device=DEVICE, precision=prec,
                                    structure=a.structure, spec=spec, atoms=n, batch=batch, outputs=out,
                                    scope=scope, threads=None)
                        if (pkg == "tm" or pkg in MT_PACKAGES) and scope == "ase":
                            case["scope"] = "ase" if pkg != "tm" else "e2e"
                        if pkg == "ase-tm":
                            case["scope"] = "ase"
                        if pkg.startswith("ts-"):
                            case["scope"] = "torchsim"
                        if a.variant:
                            case["variant"] = json.loads(a.variant)
                        if prec == "fp32" or True:
                            if n <= FID_MAX_ATOMS and batch == 1 and not ref_path(case).exists():
                                r = run_case({**case, "package": "ref", "precision": "fp64", "scope": "graph"}, 900)
                                print("ref", n, r["status"], r["reason"][:100], flush=True)
                        rec = run_case(case, a.timeout)
                        m = rec.get("metric") or {}
                        print(f"{a.row} {pkg:8s} {prec} n={n:<7d} b={batch:<3d} {out:3s} {rec['status']:11s} "
                              f"{m.get('atom_steps_per_s', 0):12.4g} at-st/s {m.get('ms_per_call', 0):9.2f} ms "
                              f"fid={rec.get('fidelity')} {rec['reason'][:120]}", flush=True)
                        append(rec)
                        if rec["status"] in ("oom", "failed") and a.stop_on_fail:
                            a.skip_after_fail.add(pkg)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("case")
    r = sub.add_parser("run")
    r.add_argument("--row", required=True)
    r.add_argument("--pkgs", default="tm,mt")
    r.add_argument("--model", default="omat0")
    r.add_argument("--structure", default="srtio3")
    r.add_argument("--sizes", default="2,3,4", help="supercell repeats n (n^3 cells x 5 atoms) or AxBxC, comma separated")
    r.add_argument("--prec", default="fp32")
    r.add_argument("--outputs", default="efs")
    r.add_argument("--batches", default="1")
    r.add_argument("--scope", default="graph", help="graph or e2e/ase (sx is always ase)")
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--variant", default=None, help="JSON dict: spline_tol, radial, tile, tf32 (recorded in the record)")
    r.add_argument("--stop-on-fail", action="store_true", help="skip larger sizes of a package after oom/failed")
    r.add_argument("--skip-sx-fp64", action="store_true")
    a = ap.parse_args()
    if a.cmd == "worker":
        worker(json.loads(a.case))
    else:
        a.skip_after_fail = set()
        driver(a)


if __name__ == "__main__":
    main()

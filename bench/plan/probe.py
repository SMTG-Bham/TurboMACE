"""One capacity probe in its own process: build a SrTiO3 or water system of about N atoms, evaluate energy +
forces + stress ``--calls`` times (positions jittered between calls, so a package that keeps state across calls
is held to it), print one ``PROBE_JSON {...}`` line. Run by ``bench.plan.capacity`` inside the package's
environment script (``scripts/cluster/envs/``).

    python -m bench.plan.probe --package tm --precision fp32 --atoms 100000 --calls 3

Packages: tm (untiled), tm-tiled (automatic tiling), mt, mt-cueq, mt-cueq13, mt-oeq, sx-cap/sx-thr (Symmetrix-XL
0.1.1), sx012-cap/sx012-thr (0.1.2; ``--sx-kw '{"allow_fixed_workspace": true}'`` for its tiled capacity mode).
Restored from archive/bench-plan-2026-11/probe.py for the competitor matrix (compete-2026-11).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np

from bench.plan.common import TM, add_capacity_workload, affinity_cpus
from bench.suite import _peak_rss_bytes, perovskite as _perovskite

ROOT = str(TM)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MODELS = {
    "omat0": dict(mace=f"{ROOT}/models/mace-omat-0-medium.model", tmace=f"{ROOT}/omat.tmace",
                  sx=f"{ROOT}/sxl/omat.json"),
    "mpa0": dict(mace=f"{ROOT}/models/mace-mpa-0-medium.model", tmace=f"{ROOT}/models/mpa0.tmace",
                 sx=f"{CACHE}/sxjson/mpa0.json"),
    "off23m": dict(mace=f"{ROOT}/models/MACE-OFF23_medium.model", tmace=f"{ROOT}/models/off_medium.tmace",
                   sx=f"{ROOT}/sxl/off23m.json"),
}


def perovskite(n_atoms: int, seed: int = 0, rattle: float = 0.02):
    """Rattled SrTiO3 supercell of 5*nx*ny*nz >= n_atoms atoms, as cubic as possible."""
    cells = max(1, -(-n_atoms // 5))
    nx = max(1, int(round(cells ** (1 / 3))))
    ny = nx
    nz = max(1, -(-cells // (nx * ny)))
    return _perovskite((nx, ny, nz), seed=seed, rattle=rattle)


def water(n_atoms: int, seed: int = 0):
    """Rattled water box (3 atoms per molecule on a cubic lattice, 1 g/cc)."""
    from ase import Atoms
    mol = n_atoms // 3
    k = int(np.ceil(mol ** (1 / 3)))
    L = (18.015 / 6.022e23 * 1e24) ** (1 / 3)  # A per molecule
    base = np.array([[0, 0, 0], [0.9572, 0, 0], [-0.24, 0.927, 0]])
    pos, nums = [], []
    for i in range(mol):
        ix, iy, iz = i % k, (i // k) % k, i // (k * k)
        pos += list(base + np.array([ix, iy, iz]) * L)
        nums += [8, 1, 1]
    at = Atoms(nums, positions=pos, cell=np.eye(3) * (k * L), pbc=True)
    at.rattle(0.05, seed=seed)
    return at


class DeviceWatch:
    """Peak device memory in use (whole device, incl. cudaMalloc outside torch) above the start baseline."""

    def __init__(self):
        import torch
        self.torch = torch
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        self.base = self.used()
        self.peak = self.base
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def used(self):
        free, tot = self.torch.cuda.mem_get_info()
        return tot - free

    def run(self):
        while not self.stop:
            try:
                self.peak = max(self.peak, self.used())
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.02)

    def finish(self):
        self.stop = True
        self.peak = max(self.peak, self.used())
        return (self.peak - self.base) / 2**20


class DriverWatch(DeviceWatch):
    """Same as DeviceWatch without torch (CUDA driver API on the primary context), for the Symmetrix process."""

    def __init__(self):
        import ctypes
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.ct = ctypes
        self.lib.cuInit(0)
        dev = ctypes.c_int()
        self.lib.cuDeviceGet(ctypes.byref(dev), 0)
        self.ctx = ctypes.c_void_p()
        self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev)
        self.lib.cuCtxSetCurrent(self.ctx)
        self.base = self.used()
        self.peak = self.base
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def used(self):
        free, tot = self.ct.c_size_t(), self.ct.c_size_t()
        self.lib.cuCtxSetCurrent(self.ctx)
        self.lib.cuMemGetInfo_v2(self.ct.byref(free), self.ct.byref(tot))
        return tot.value - free.value


def make_calc(a):
    m = MODELS[a.model]
    f32 = a.precision == "fp32"
    if a.package in ("tm", "tm-tiled"):
        import turbomace
        tm = turbomace.load(m["tmace"], device="cuda", precision=a.precision, spline_tol=a.spline_tol)
        if a.package == "tm":
            tm.engine.auto_tile = False
            tm.engine.tile_rows = 0
        return tm, "e2e"
    if a.package in ("mt", "mt-cueq", "mt-cueq13", "mt-oeq"):
        from mace.calculators import MACECalculator
        kw = dict(enable_cueq=True) if a.package in ("mt-cueq", "mt-cueq13") else {}
        if a.package == "mt-oeq":
            kw = dict(enable_oeq=True)
        return MACECalculator(model_paths=m["mace"], device="cuda",
                              default_dtype="float32" if f32 else "float64", **kw), "ase"
    if a.package in ("sx-cap", "sx-thr", "sx012-cap", "sx012-thr"):
        from symmetrix import Symmetrix
        kw = json.loads(a.sx_kw) if a.sx_kw else {}
        sx = f"{CACHE}/sxjson012/{a.model}.json" if a.package.startswith("sx012") else m["sx"]
        c = Symmetrix(sx, dtype="float32" if f32 else "float64", use_kokkos=True, streamed_edges="direct",
                      execution_profile="capacity" if a.package.endswith("-cap") else "speed", **kw)
        return c, "ase"
    raise SystemExit(f"unknown package {a.package}")


def _stress_shape(at, package):
    if package.startswith("tm"):
        return (3, 3)
    if at.pbc.all() and not os.environ.get("PROBE_NOSTRESS"):
        return (6,)  # ASE get_stress() returns Voigt components
    return None


def evaluate(calc, at, package):
    if package.startswith("tm"):
        return calc.compute(at, forces=True, stress=True, max_atoms=len(at))
    at.calc = calc
    return dict(energy=at.get_potential_energy(), forces=at.get_forces(),
                stress=at.get_stress() if _stress_shape(at, package) is not None else None)


def _validate_result(result, n_atoms, stress_shape, call):
    shapes = {"energy": (), "forces": (n_atoms, 3)}
    if stress_shape is not None:
        shapes["stress"] = stress_shape
    for name, shape in shapes.items():
        if result.get(name) is None:
            raise ValueError(f"missing {name} at call {call}")
        values = np.asarray(result[name])
        if values.shape != shape:
            raise ValueError(f"{name} shape {values.shape} at call {call}, expected {shape}")
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite real numbers at call {call}")


def run_md(at, steps, sample, out):
    """Advance the unconstrained benchmark cell with one new E/F/S evaluation per NVE step."""
    from ase import units

    out.update(md_steps=steps, md_steps_completed=0, failed_step=0,
               timestep_fs=0.5, initial_temperature_K=300., velocity_seed=0)
    # Flush progress separately so the parent can report the interrupted step after a crash or kill.
    print("MD_PROGRESS -1", flush=True)
    masses = at.get_masses()[:, None]
    dt = out["timestep_fs"] * units.fs
    rng = np.random.default_rng(out["velocity_seed"])
    at.set_momenta(rng.standard_normal(at.positions.shape) * np.sqrt(masses * units.kB * out["initial_temperature_K"]))
    p = at.arrays["momenta"]
    forces = sample()["forces"]
    print("MD_PROGRESS 0", flush=True)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        out["failed_step"] = step
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            p += (0.5 * dt) * forces
            at.positions += dt * p / masses
        forces = sample()["forces"]
        with np.errstate(over="raise", invalid="raise"):
            p += (0.5 * dt) * forces
        out["md_steps_completed"] = step
        print(f"MD_PROGRESS {step}", flush=True)
    out["md_wall_s"] = time.perf_counter() - start
    out["failed_step"] = None


def versions():
    import importlib.metadata as md
    v = {}
    for k in ("torch", "mace-torch", "cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu12",
              "openequivariance", "symmetrix-xl", "symmetrix", "e3nn", "ase", "turbomace"):
        try:
            v[k] = md.version(k)
        except Exception:  # noqa: BLE001
            pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--model", default="omat0")
    ap.add_argument("--structure", default="srtio3")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--atoms", type=int, required=True)
    add_capacity_workload(ap)
    ap.add_argument("--spline-tol", type=float, default=1e-7)
    ap.add_argument("--sx-kw", default="", help="JSON of extra Symmetrix() keyword arguments")
    ap.add_argument("--dump", default="", help="save E/F/S of the first call to this npz (fidelity)")
    a = ap.parse_args()
    out = dict(package=a.package, atoms_requested=a.atoms, precision=a.precision, model=a.model,
               affinity_cores=affinity_cpus(), versions=versions())
    t_start = time.perf_counter()
    try:
        notorch = a.package.startswith('sx')  # symmetrix runs without torch in the process (own CUDA/Kokkos context)
        if not notorch:
            import torch
        watch = DeviceWatch() if not notorch else DriverWatch()
        at = perovskite(a.atoms, rattle=float(os.environ.get("PROBE_RATTLE", 0.02))) if a.structure == "srtio3" else water(a.atoms)
        out["atoms"] = len(at)
        stress_shape = _stress_shape(at, a.package)
        out["outputs"] = "efs" if stress_shape is not None else "ef"
        if a.md_steps and stress_shape is None:
            raise ValueError("the MD capacity probe requires energy, forces and stress")
        t0 = time.perf_counter()
        calc, scope = make_calc(a)
        out["scope"], out["load_s"] = scope, time.perf_counter() - t0
        times = out["call_s"] = []

        def sample():
            i = len(times)
            t0 = time.perf_counter()
            r = evaluate(calc, at, a.package)
            if not notorch:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            _validate_result(r, len(at), stress_shape, i + 1)
            times.append(elapsed)
            if i == 0 and a.dump:
                np.savez(a.dump, E=r["energy"], F=r["forces"], S=r["stress"])
            if i == 0:
                out["first_call_s"] = times[0]
                if a.package.startswith("tm"):
                    try:
                        out["memory_report"] = {k: int(v) for k, v in dict(calc.engine.memory_report()).items()
                                                if isinstance(v, (int, float))}
                    except Exception as e:  # noqa: BLE001
                        out["memory_report_error"] = repr(e)
            return r

        if a.md_steps is not None:
            run_md(at, a.md_steps, sample, out)
        else:
            rng = np.random.default_rng(0)
            for i in range(a.calls):
                if i:
                    at.positions += 0.002 * rng.normal(size=at.positions.shape)
                sample()
        if a.package.startswith("sx"):
            try:
                out["sx_plan"] = str(getattr(calc, "execution_plan", ""))[:1500]
                out["sx_jit"] = [str(getattr(calc, k, None)) for k in ("jit_status", "jit_reason")]
            except Exception:  # noqa: BLE001
                pass
        if watch:
            out["peak_mem_mb"] = watch.finish()
            out["bytes_per_atom"] = out["peak_mem_mb"] * 2**20 / len(at)
        out["status"] = "ok"
    except BaseException as e:  # noqa: BLE001
        msg = repr(e)
        # cudaMalloc can surface earlier kernel failures, and Kokkos names the memory space in
        # other diagnostics. Only an explicit allocation failure counts as a capacity limit.
        low = msg.lower()
        oom = isinstance(e, MemoryError) or any(k in low for k in (
            "out of memory", "outofmemory", "cuda_error_out_of_memory", "cudaerrormemoryallocation",
            "bad_alloc", "failed to allocate"))
        out["status"] = "oom" if oom else "failed"
        out["reason"] = msg[:400] + (" ... " + msg[-350:] if len(msg) > 750 else msg[400:])
    out["wall_s"] = time.perf_counter() - t_start
    out["host_rss_gb"] = _peak_rss_bytes() / 2**30
    print("PROBE_JSON " + json.dumps(out), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()

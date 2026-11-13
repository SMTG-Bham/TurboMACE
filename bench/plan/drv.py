"""Driver-level benchmark rows of the plan: D1 (MD throughput), D2 (MD cost breakdown), D3 (relaxation),
D4 (batching policy) and U2 (dispersion). Same record schema, fresh process per case, as ``bench.plan.common``.

    python -m bench.plan.drv worker '<case json>'     (inside the package's env; ``bench.plan.common.run_case`` calls it)
    python -m bench.plan.drv check                    (re-evaluate cached relaxed structures with tm fp64)

Packages: ``tm`` (turbomace.md / turbomace.relax), ``ts-tm`` (torch-sim driving TorchSimModel), ``ts-mt`` (torch-sim driving
MaceModel, mace-torch; ``ts-mt-cueq13`` with the model converted to cuEquivariance), ``ase-tm`` and ``ase-mt`` (ASE dynamics / optimisers on TurboMACECalculator / MACECalculator).

Timing of MD: one run of 2 warm-up + 16 chunks of K steps; the wall time of every chunk is taken between host
timestamps at the chunk ends (a synchronised log step of ``turbomace.md``, a trajectory-reporter property call of
torch-sim, an attached observer of ASE); the median chunk gives atom-steps/s. Relaxations are timed end to end (wall).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

from bench.plan.common import (CACHE, KEYS, Unsupported, cuda_event_samples, fidelity, gpu_mem_mb, load_tm, make_structure, metric, provenance,
                               ref_path, resolve, stress_voigt_to_3x3)

DEV = os.environ.get("G1_DEV", "cuda")
T_KELVIN = 300.0
RELAX_CACHE = CACHE / "relax"


# ------------------------------------------------------------------ helpers
class GpuUtil:
    """Mean GPU utilisation (nvidia-smi, 0.5 s samples) of the physical GPU in CUDA_VISIBLE_DEVICES."""

    def __init__(self):
        self.idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        self.v = []
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "-i", self.idx, "--query-gpu=utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                self.v.append(float(out.strip()))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join(timeout=3)

    @property
    def mean(self):
        return float(np.mean(self.v)) if self.v else None


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_peak_mb():
    import torch
    if not torch.cuda.is_available():
        return None
    return gpu_mem_mb()


def is_oom(msg):
    m = msg.lower()
    return "out of memory" in m or "outofmemory" in m or "cudamalloc" in m or "bad_alloc" in m or "failed to allocate" in m


# ------------------------------------------------------------------ MD
CHUNKS, WARM = 16, 2


def md_chunk(n_atoms):
    return 20 if n_atoms <= 2000 else 10 if n_atoms <= 20000 else 4


def md_params(case):
    v = case["variant"]
    return dict(ens=v["ensemble"], dt=float(v.get("dt", 2.0)), K=int(v.get("chunk", md_chunk(case["atoms"]))),
                friction=0.01, tau=100.0, tau_p=1000.0, compressibility=0.01)


def md_start(case):
    at = make_structure("srtio3", case["spec"], seed=1)
    return at


def deltas(stamps, K):
    """Seconds per chunk of K steps from timestamps taken at chunk ends (the first WARM chunks dropped)."""
    d = [b - a for a, b in zip(stamps[:-1], stamps[1:])]
    d = d[WARM:] if len(d) > WARM else d
    med = statistics.median(d)
    return [x for x in d if x > 0.3 * med]  # drop duplicate stamps (a log call at step 0 or at the final step)


def md_metric(case, p, chunk_s, extra=None):
    ms = [1e3 * c / p["K"] for c in chunk_s]  # ms per MD step
    m = metric(ms, case["atoms"], 1)
    m.update(steps_per_s=1e3 / m["ms_per_call"], ns_per_day=1e3 / m["ms_per_call"] * p["dt"] * 1e-6 * 86400,
             dt_fs=p["dt"], chunk_steps=p["K"], peak_mem_mb=gpu_peak_mb())
    if extra:
        m.update(extra)
    return m


def tm_ensemble(p):
    """The turbomace.md ensemble object of a plan label (nve, nvt_langevin, nvt_bussi, npt_langevin, npt_bussi)."""
    from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin

    label = p["ens"]
    if label == "nve":
        return NVE()
    thermostat = Langevin(friction=p["friction"]) if label.endswith("langevin") else Bussi(tau=p["tau"])
    if label.startswith("nvt"):
        return NVT(thermostat)
    return NPT(thermostat, CRescale(pressure=0.0, compressibility=p["compressibility"], tau=p["tau_p"]))


def md_tm(case, p):
    import torch
    from turbomace.md import MD

    tm = load_tm(case)
    at = md_start(case)
    ens = tm_ensemble(p)
    if case["atoms"] <= 3000:
        from turbomace.ase import TurboMACECalculator
        calc = TurboMACECalculator(tm)
        b = at.copy()
        b.calc = calc

        def result():
            return float(b.get_potential_energy()), np.array(b.get_forces()), stress_voigt_to_3x3(b.get_stress())
        case["_fid"] = fidelity(case, result)
    MD(tm, ensemble=ens, timestep=p["dt"]).run([at], temperature=T_KELVIN, steps=3)  # warm-up: tables, graph, kernels
    sync()
    stamps = []

    def cb(frame):
        sync()
        stamps.append(time.perf_counter())
    steps = p["K"] * (CHUNKS + WARM)
    t0 = time.perf_counter()
    stamps.append(t0)
    res, st = MD(tm, ensemble=ens, timestep=p["dt"], log_interval=p["K"]).run([at], temperature=T_KELVIN, steps=steps, callback=cb, return_stats=True)
    sync()
    if res[0].failed:
        raise RuntimeError("md failed (non-finite or out of memory)")
    cs = deltas(stamps, p["K"])
    extra = dict(rebuild_fraction=st.rebuilds / max(st.steps, 1), rebuilds=st.rebuilds, syncs_per_step=st.host_syncs / max(st.steps, 1),
                 batches=st.batches, wall_s=time.perf_counter() - t0)
    return md_metric(case, p, cs, extra), tm


def ts_model(case, want_stress):
    import torch
    if case["package"] == "ts-tm":
        from turbomace.torchsim import TorchSimModel  # here: the cueq13 env (ts-mt-cueq13) has no turbomace
        return TorchSimModel(load_tm(case), compute_stress=want_stress), torch.float64
    from torch_sim.models.mace import MaceModel
    m = resolve(case["model"])
    dt = torch.float32 if case["precision"] == "fp32" else torch.float64
    model = str(m["mt"])
    if case["package"] == "ts-mt-cueq13":  # #123: the module mace-torch's calculator converts to cuEquivariance
        from bench.plan.common import _mace_calc
        model = _mace_calc(case, cueq=True).models[0]
    return MaceModel(model=model, device=torch.device(DEV), dtype=dt, compute_forces=True,
                     compute_stress=want_stress), dt


TS_INT = {"nve": "nve", "nvt_langevin": "nvt_langevin", "nvt_bussi": "nvt_vrescale", "npt_bussi": "npt_crescale_isotropic",
          "npt_langevin": "npt_langevin_isotropic"}


def md_ts(case, p):
    import torch
    import torch_sim as ts
    from torch_sim.trajectory import TrajectoryReporter

    ens = p["ens"]
    npt = ens.startswith("npt")
    model, dt = ts_model(case, npt)
    at = md_start(case)
    state = ts.initialize_state([at], device=torch.device(DEV), dtype=dt)
    if case["atoms"] <= 3000:
        full, _ = ts_model(case, True)

        def result():
            r = full(state)
            return (float(r["energy"].detach().cpu().double().reshape(-1)[0]), r["forces"].detach().cpu().double().numpy(),
                    r["stress"].detach().cpu().double().numpy().reshape(3, 3))
        case["_fid"] = fidelity(case, result)
        del full
    kw = {}
    if ens == "nvt_langevin":
        kw["gamma"] = p["friction"] * 1e3
    elif ens == "nvt_bussi":
        kw["tau"] = p["tau"] * 1e-3
    elif ens == "npt_bussi":
        kw.update(external_pressure=0.0, tau=p["tau"] * 1e-3)
        # barostat time constant and compressibility go through init_kwargs
    elif ens == "npt_langevin":
        kw["external_pressure"] = 0.0
    init_kw = {}
    # npt_bussi: torch-sim's default barostat time constant and compressibility (passing mine as physical units blew the cell up)
    integ = getattr(ts.Integrator, TS_INT[ens])
    # warm-up: 3 steps (compilation, caches)
    ts.integrate(state, model, integrator=integ, n_steps=3, temperature=T_KELVIN, timestep=p["dt"] * 1e-3,
                 init_kwargs=init_kw or None, **kw)
    sync()
    stamps = [time.perf_counter()]

    def stamp(s):
        sync()
        stamps.append(time.perf_counter())
        return torch.zeros(1)
    import tempfile
    tdir = tempfile.mkdtemp()
    rep = TrajectoryReporter(os.path.join(tdir, "t.h5"), state_frequency=10**9, prop_calculators={p["K"]: {"t": stamp}})
    steps = p["K"] * (CHUNKS + WARM)
    t0 = time.perf_counter()
    fin = ts.integrate(state, model, integrator=integ, n_steps=steps, temperature=T_KELVIN, timestep=p["dt"] * 1e-3,
                       trajectory_reporter=rep, init_kwargs=init_kw or None, **kw)
    sync()
    cs = deltas(stamps, p["K"])
    if len(stamps) < WARM + 3:
        raise RuntimeError(f"reporter produced {len(stamps)} timestamps")
    return md_metric(case, p, cs, dict(wall_s=time.perf_counter() - t0)), (model, fin)


def md_ase(case, p):
    from ase import units
    from ase.md.bussi import Bussi
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet

    if case["package"] == "ase-tm":
        from turbomace.ase import TurboMACECalculator
        calc = TurboMACECalculator(load_tm(case))
    else:
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=str(resolve(case["model"])["mt"]), device=DEV,
                              default_dtype="float32" if case["precision"] == "fp32" else "float64")
    at = md_start(case)
    at.calc = calc
    if case["atoms"] <= 3000:
        def result():
            calc.reset()
            return float(at.get_potential_energy()), np.array(at.get_forces()), stress_voigt_to_3x3(at.get_stress())
        case["_fid"] = fidelity(case, result)
    rng = np.random.default_rng(0)
    MaxwellBoltzmannDistribution(at, temperature_K=T_KELVIN, rng=rng)
    Stationary(at, preserve_temperature=False)
    ens, dt = p["ens"], p["dt"] * units.fs
    if ens == "nve":
        dyn = VelocityVerlet(at, timestep=dt)
    elif ens == "nvt_langevin":
        dyn = Langevin(at, timestep=dt, temperature_K=T_KELVIN, friction=p["friction"] / units.fs, rng=rng)
    elif ens == "nvt_bussi":
        dyn = Bussi(at, timestep=dt, temperature_K=T_KELVIN, taut=p["tau"] * units.fs, rng=rng)
    elif ens == "npt_bussi":  # nearest ASE integrator: Berendsen thermostat and barostat (no C-rescale in ASE)
        dyn = NPTBerendsen(at, timestep=dt, temperature_K=T_KELVIN, taut=p["tau"] * units.fs, pressure_au=0.0,
                           taup=p["tau_p"] * units.fs, compressibility_au=p["compressibility"] / units.GPa)
    else:
        raise Unsupported(f"ASE has no {ens} integrator")
    dyn.run(2)  # warm-up
    stamps = []
    dyn.attach(lambda: (sync(), stamps.append(time.perf_counter())), interval=p["K"])
    t0 = time.perf_counter()
    stamps.append(t0)
    dyn.run(p["K"] * (CHUNKS + WARM))
    cs = deltas(stamps[:1] + stamps[2:], p["K"]) if len(stamps) > 2 else deltas(stamps, p["K"])
    return md_metric(case, p, cs, dict(wall_s=time.perf_counter() - t0)), None


def md_case(case):
    p = md_params(case)
    pkg = case["package"]
    if pkg == "tm":
        m, aux = md_tm(case, p)
    elif pkg.startswith("ts-"):
        m, aux = md_ts(case, p)
    else:
        m, aux = md_ase(case, p)
    if case["row"] == "D2":
        m["breakdown"] = md_breakdown(case, p, m, aux)
    return m


# ------------------------------------------------------------------ D2 breakdown
def cuda_ms(fn, n=15):
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return statistics.median(cuda_event_samples(fn, n))


def md_breakdown(case, p, m, aux):
    """ms per MD step by component. Components are timed on the system in separate calls (CUDA events, median of 15)
    and the integrator/other part is the remainder of the measured step."""
    import torch
    total = m["ms_per_call"]
    if case["package"] == "tm":
        from turbomace._graph_version import next_graph_version
        from turbomace.neighbors import batched_neighbor_list
        tm = aux
        at = md_start(case)
        dev = torch.device("cuda")
        f64 = dict(dtype=torch.float64, device=dev)
        pos = torch.as_tensor(at.positions, **f64).contiguous()
        cell = torch.as_tensor(np.stack([at.cell.array]), **f64)
        pbc = torch.as_tensor(np.stack([at.pbc]), dtype=torch.bool, device=dev)
        system = torch.zeros(len(at), dtype=torch.long, device=dev)
        rc = tm.r_max + 0.5
        cell_t = cell.contiguous()
        species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
        sys32 = system.to(torch.int32)

        def build():
            snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, rc, system, 1, compact=True)
            ver = next_graph_version()
            tm.prepare_graph(species, sys32, snd, rcv, sh, 1, ver)
            return ver
        t_nl = cuda_ms(build, 15)
        ver = build()
        virial = p["ens"].startswith("npt")
        t_model = cuda_ms(lambda: tm.compute_torch(pos, species, sys32, None, None, None, 1, ver, forces=True,
                                                   virial=virial, cells=cell_t), 15)
        nl = t_nl * m["rebuild_fraction"]
        return dict(model_ms=t_model, neighbour_ms=nl, nl_build_ms=t_nl, integrator_other_ms=max(total - t_model - nl, 0.0),
                    total_ms=total, syncs_per_step=m["syncs_per_step"], rebuild_fraction=m["rebuild_fraction"])
    if case["package"].startswith("ts-"):
        model, fin = aux
        t_fwd = cuda_ms(lambda: model(fin), 15)
        nlfn = getattr(model, "nl_fn", None) or getattr(model, "neighbor_list_fn", None)
        npt = p["ens"].startswith("npt")
        cut = float(getattr(model, "r_max", None) or model.model.r_max) + (getattr(model, "skin", 0.0) or 0.0)
        system_idx = fin.system_idx
        t_nl = cuda_ms(lambda: nlfn(fin.positions, fin.row_vector_cell, fin.pbc, torch.tensor(cut, device=fin.positions.device,
                                                                                               dtype=fin.positions.dtype), system_idx), 15)
        if case["package"] == "ts-tm":  # cached list: rebuilt only after skin exhaustion; rate not observable from outside
            return dict(model_forward_ms=t_fwd, nl_build_ms=t_nl, integrator_other_ms=max(total - t_fwd, 0.0), total_ms=total,
                        note="forward includes the cached-list skin test; rebuild rate not observable through torch-sim")
        return dict(model_ms=max(t_fwd - t_nl, 0.0), neighbour_ms=t_nl, model_forward_ms=t_fwd,
                    integrator_other_ms=max(total - t_fwd, 0.0), total_ms=total)
    return dict(total_ms=total, note="ASE: no component split")


# ------------------------------------------------------------------ relaxation sets
POOL_CAT = ["Li", "Mg", "Sr", "Ti", "Zn"]
POOL_AN = ["O", "F", "Cl"]
METALS = [("Li", "bcc", 3.45, None), ("Mg", "hcp", 3.21, 5.21), ("Ti", "hcp", 2.95, 4.68), ("Zn", "hcp", 2.66, 4.95),
          ("Sr", "fcc", 6.08, None)]


def relax_set(count, max_atoms=40, seed=0):
    """Matbench-Discovery-like unrelaxed starts, generated offline: 1-3 element prototypes (rocksalt, CsCl, zincblende,
    fluorite, perovskite, elemental metals) of 2-``max_atoms`` atoms with a random lattice scale (+-6%), a symmetric cell
    strain (sigma 3%) and Gaussian displacements (sigma 0.1 A). The first k structures of a larger set are the smaller set."""
    from ase.build import bulk
    from ase.data import covalent_radii, atomic_numbers
    from ase.spacegroup import crystal

    rng = np.random.default_rng(seed)
    reps_all = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2), (3, 1, 1), (3, 2, 1), (3, 3, 1), (3, 2, 2), (3, 3, 2), (3, 3, 3), (4, 2, 2)]
    out = []
    while len(out) < count:
        kind = rng.choice(["rocksalt", "cscl", "zincblende", "fluorite", "perovskite", "metal", "metal2"])
        cat, an = str(rng.choice(POOL_CAT)), str(rng.choice(POOL_AN))
        d = 1.1 * (covalent_radii[atomic_numbers[cat]] + covalent_radii[atomic_numbers[an]])
        if kind == "rocksalt":
            at = bulk(cat + an, "rocksalt", a=2 * d, cubic=bool(rng.integers(2)))
        elif kind == "cscl":
            at = bulk(cat + an, "cesiumchloride", a=2 * d / 3 ** .5)
        elif kind == "zincblende":
            at = bulk(cat + an, "zincblende", a=4 * d / 3 ** .5, cubic=bool(rng.integers(2)))
        elif kind == "fluorite":
            at = bulk(cat + an + "2", "fluorite", a=4 * d / 3 ** .5, cubic=bool(rng.integers(2)))
        elif kind == "perovskite":
            b = str(rng.choice([e for e in POOL_CAT if e != cat]))
            db = 1.1 * (covalent_radii[atomic_numbers[b]] + covalent_radii[atomic_numbers[an]])
            at = crystal([cat, b, an, an, an], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                         spacegroup=221, cellpar=[2 * db] * 3 + [90] * 3)
        else:
            el, cs, a, c = METALS[rng.integers(len(METALS))]
            at = bulk(el, cs, a=a, c=c)
        fit = [r for r in reps_all if len(at) * np.prod(r) <= max_atoms]
        if not fit:
            continue
        at = at.repeat(fit[rng.integers(len(fit))])
        eps = rng.normal(scale=0.03, size=(3, 3))
        strain = np.eye(3) + (eps + eps.T) / 2 + np.eye(3) * rng.uniform(-0.06, 0.06)
        at.set_cell(at.cell @ strain, scale_atoms=True)
        at.rattle(0.1, seed=int(rng.integers(1 << 30)))
        out.append(at)
    return out


def checker_energy(atoms_list, cell, fmax):
    pass  # see check()


def tag_of(case):
    v = case["variant"]
    return f"{case['row']}_{case['package']}_{v['optimizer']}_{'cell' if v['cell'] else 'fix'}_f{v['fmax']}_n{v['n']}_{v.get('policy', 'default')}"


# ------------------------------------------------------------------ D3 / D4: relaxation
STEPS = 500
TS_OPT = {"lbfgs": "lbfgs", "fire": "fire", "bfgs": "bfgs"}
ASE_OPT = {"lbfgs": "LBFGS", "fire": "FIRE", "fire2": "FIRE2", "bfgs": "BFGS"}


def count_forward(model):
    """Wrap a torch-sim model's forward: count calls and atoms evaluated."""
    cnt = {"calls": 0, "atoms": 0}
    orig = model.forward

    def fwd(state, *a, **k):
        cnt["calls"] += 1
        cnt["atoms"] += int(state.positions.shape[0])
        return orig(state, *a, **k)
    model.forward = fwd
    return cnt


def relax_tm(case, structs, v):
    from turbomace.relax import ExpCell, NoCell, Relaxation
    from turbomace.relax.optimizers import make_optimizer
    tm = load_tm(case)
    pol = v.get("policy", "default")
    kw = dict(optimizer=make_optimizer(v["optimizer"]), fmax=v["fmax"], steps=STEPS,
              cell=ExpCell() if v["cell"] else NoCell())
    if pol == "serial":
        kw["batching"] = "serial"
    elif pol in ("eager", "auto"):
        kw["refill"] = pol
    elif pol.startswith("refill"):
        kw["refill"] = float(pol[6:])
    Relaxation._run_with_options(structs, tm, **{**kw, "steps": 1})  # warm-up: tables of every element, kernels
    sync()

    def run():
        if pol.startswith("static"):  # fixed batches run to completion, no refill between them
            size = int(pol[6:])
            res, evals, stat = [], 0, None
            for i in range(0, len(structs), size):
                r, st = Relaxation._run_with_options(structs[i:i + size], tm, return_stats=True, **kw)
                res += r
            r_all = res
        else:
            r_all, st = Relaxation._run_with_options(structs, tm, return_stats=True, **kw)
        sync()
        return r_all
    return tm, run


def eval_tm(res):
    n = np.array([len(r.atoms) for r in res])
    st = np.array([r.steps for r in res])
    return dict(atom_evals=int(np.sum(n * (st + 1))), steps_median=float(np.median(st)), steps_p95=float(np.percentile(st, 95)),
                converged_tool=int(sum(r.converged for r in res)), failed=int(sum(r.failed for r in res)))


def relax_ts(case, structs, v):
    import torch
    import torch_sim as ts
    pkg = case["package"]
    if v["optimizer"] not in TS_OPT:
        raise Unsupported(f"torch-sim 0.6.2 has no {v['optimizer']} optimiser (lbfgs, bfgs, fire, gradient_descent)")
    model, dt = ts_model(case, v["cell"])
    cnt = count_forward(model)
    opt = getattr(ts.Optimizer, TS_OPT[v["optimizer"]])
    init = {"cell_filter": ts.CellFilter.frechet} if v["cell"] else {}
    conv = ts.generate_force_convergence_fn(v["fmax"], include_cell_forces=v["cell"])
    pol = v.get("policy", "default")

    def optimise(batch, auto, steps=STEPS):
        return ts.optimize(batch, model, optimizer=opt, max_steps=steps, init_kwargs=init, convergence_fn=conv,
                           autobatcher=auto)

    optimise(structs[:min(len(structs), 8)], False, 1)  # warm-up
    batcher = None
    t0 = time.perf_counter()
    if pol not in ("serial",) and not pol.startswith("static"):
        # torch-sim sizes its batches by probing the model with growing states (minutes at 35 GB); the probe is done once
        # per (package, precision) and its result and duration cached, so later cases reuse the same batch size
        cache = CACHE / f"ts_scaler_{pkg}_{case['precision']}.json"
        if cache.exists():
            c = json.loads(cache.read_text())
            batcher = ts.InFlightAutoBatcher(model, memory_scales_with=model._memory_scales_with, max_memory_scaler=c["scaler"])
            cnt["setup_s"] = c["seconds"]
            cnt["scaler"] = c["scaler"]
        else:
            batcher = ts.InFlightAutoBatcher(model, memory_scales_with=model._memory_scales_with)
            optimise(structs, batcher, 1)
            cnt["setup_s"] = time.perf_counter() - t0
            cnt["scaler"] = float(batcher.max_memory_scaler)
            CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"scaler": cnt["scaler"], "seconds": cnt["setup_s"]}))
    else:
        cnt["setup_s"] = 0.0
    sync()

    def run():
        cnt["calls"] = cnt["atoms"] = 0
        if pol == "serial":
            outs = [optimise([a], False) for a in structs]
            atoms = [x for o in outs for x in o.to_atoms()]
        elif pol.startswith("static"):
            size = int(pol[6:])
            atoms = []
            for i in range(0, len(structs), size):
                atoms += optimise(structs[i:i + size], False).to_atoms()
        else:
            atoms = optimise(structs, batcher).to_atoms()
        sync()
        return atoms
    return cnt, run


def relax_ase(case, structs, v):
    import ase.optimize as ao
    from ase.filters import FrechetCellFilter
    if v["optimizer"] == "fire2":
        from ase.optimize.fire2 import FIRE2
        Opt = FIRE2
    else:
        Opt = getattr(ao, ASE_OPT[v["optimizer"]])
    if case["package"] == "ase-tm":
        from turbomace.ase import TurboMACECalculator
        calc = TurboMACECalculator(load_tm(case))
    else:
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=str(resolve(case["model"])["mt"]), device=DEV,
                              default_dtype="float32" if case["precision"] == "fp32" else "float64")
    st = {"evals": 0, "conv": 0}

    def run():
        out = []
        st.update(evals=0, conv=0)
        for a in structs:
            b = a.copy()
            b.calc = calc
            tgt = FrechetCellFilter(b) if v["cell"] else b
            opt = Opt(tgt, logfile=None)
            ok = opt.run(fmax=v["fmax"], steps=STEPS)
            st["evals"] += (opt.nsteps + 1) * len(b)
            st["conv"] += int(bool(ok))
            out.append(b)
        sync()
        return out
    b = structs[0].copy()
    b.calc = calc
    b.get_forces()  # warm-up
    return st, run


def relax_case(case):
    from ase.io import write
    v = case["variant"]
    structs = relax_set(v["n"], v.get("max_atoms", 40), v.get("seed", 0))
    natoms = sum(len(a) for a in structs)
    pkg = case["package"]
    if pkg == "tm":
        aux, run = relax_tm(case, structs, v)
    elif pkg.startswith("ts-"):
        aux, run = relax_ts(case, structs, v)
    else:
        aux, run = relax_ase(case, structs, v)
    reps = int(v.get("repeats", 1))
    walls, util = [], None
    final = None
    for i in range(reps):
        with GpuUtil() as g:
            t0 = time.perf_counter()
            final = run()
            walls.append(time.perf_counter() - t0)
        util = g.mean
    m = {"wall_s": statistics.median(walls), "wall_min_s": min(walls), "wall_max_s": max(walls), "repeats": reps,
         "structures": len(structs), "atoms_total": natoms, "structures_per_s": len(structs) / statistics.median(walls),
         "gpu_util_pct": util, "peak_mem_mb": gpu_peak_mb()}
    if pkg == "tm":
        ev = eval_tm(final)
        atoms = [r.atoms if not r.failed else None for r in final]
        m.update(ev)
    elif pkg.startswith("ts-"):
        ev = dict(atom_evals=aux["atoms"], model_calls=aux["calls"], autobatcher_setup_s=aux["setup_s"], autobatcher_scaler=aux.get("scaler"))
        atoms = final
        m.update(ev)
    else:
        ev = dict(atom_evals=aux["evals"], converged_tool=aux["conv"])
        atoms = final
        m.update(ev)
    m["atom_steps_per_s"] = m["atom_evals"] / m["wall_s"]
    m["ms_per_call"] = 1e3 * m["wall_s"] / max(len(structs), 1)  # per structure
    m["evals_per_structure"] = m["atom_evals"] / natoms
    RELAX_CACHE.mkdir(parents=True, exist_ok=True)
    write(RELAX_CACHE / f"{tag_of(case)}.xyz", [(a if a is not None else structs[i]).copy() for i, a in enumerate(atoms)])
    m["tag"] = tag_of(case)
    return m


def check_all():
    """Re-evaluate every cached relaxed set with tm fp64 on the GPU: independent convergence (largest force, and for
    cell relaxations largest stress*volume/atom, below fmax) and energy per atom against the tm result of the same
    optimiser/cell/size. Appends rows to bench/baselines/plan-2026-11/<row>-check.jsonl."""
    import glob
    import re
    import torch
    import turbomace
    from ase.io import read
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model
    from bench.plan.common import OUT_DIR

    m = resolve("omat0")
    tm = turbomace.load(str(m["tm"]), device=DEV, precision="fp64")
    calc = TurboMACECalculator(tm)
    data = {}
    for f in sorted(glob.glob(str(RELAX_CACHE / "*.xyz"))):
        tag = os.path.basename(f)[:-4]
        mm = re.match(r"(D\d)_(.+?)_(lbfgs|fire2|fire|bfgs)_(cell|fix)_f([\d.]+)_n(\d+)_(.+)", tag)
        if not mm:
            continue
        row, pkg, opt, cell, fmax, n, pol = mm.groups()
        fmax = float(fmax)
        cache_json = RELAX_CACHE / f"{tag}.chk.json"
        if cache_json.exists():
            data[tag] = json.loads(cache_json.read_text())
            continue
        atoms = read(f, ":")
        e, ok = [], []
        for a in atoms:
            a.calc = calc
            f_ = float(np.linalg.norm(a.get_forces(), axis=1).max())
            s_ = float(np.abs(a.get_stress()).max() * a.get_volume() / len(a)) if cell == "cell" else 0.0
            e.append(a.get_potential_energy() / len(a))
            ok.append(bool(f_ < fmax and s_ < fmax))
        data[tag] = dict(row=row, package=pkg, optimizer=opt, cell=cell, fmax=fmax, n=int(n), policy=pol, E=e, ok=ok)
        cache_json.write_text(json.dumps(data[tag]))
        print("checked", tag, sum(ok), "/", len(ok), flush=True)
    for tag, d in data.items():
        ref_tag = f"{d['row']}_tm_{d['optimizer']}_{d['cell']}_f{d['fmax']}_n{d['n']}_default"
        if ref_tag not in data:
            ref_tag = next((t for t, x in data.items() if x["package"] == "tm" and x["optimizer"] == d["optimizer"] and x["cell"] == d["cell"]
                            and x["fmax"] == d["fmax"] and x["n"] == d["n"] and x["row"] == d["row"]), None)
        rec = dict(row=d["row"], package=d["package"], optimizer=d["optimizer"], cell=d["cell"], fmax=d["fmax"], n=d["n"],
                   policy=d["policy"], converged_pct_independent=100.0 * float(np.mean(d["ok"])),
                   E_mean_per_atom=float(np.mean(d["E"])), ref_tag=ref_tag)
        if ref_tag and ref_tag != tag:
            de = np.abs(np.array(d["E"]) - np.array(data[ref_tag]["E"]))
            rec.update(dE_mean=float(de.mean()), dE_max=float(de.max()), n_other_minimum=int((de > 1e-3).sum()))
        p = OUT_DIR / f"{d['row']}-check.jsonl"
        with open(p, "a") as fh:
            fh.write(json.dumps({**rec, "tag": tag}) + "\n")


# ------------------------------------------------------------------ U2 dispersion
def disp_case(case):
    import torch
    import turbomace
    from turbomace import Dispersion

    v = case["variant"]
    m = resolve(case["model"])
    kw = {}
    d = v.get("dispersion")
    if d:
        c = {"model": d["model"], "method": d.get("method", "pbe"), "atm": d.get("atm")}
        if d.get("cutoff"):
            c["cutoff"] = d["cutoff"]
        kw["dispersion"] = Dispersion(**c)
    src = str(m["tm"])
    tm = turbomace.load(src, device=DEV, precision=case["precision"], **kw)
    ats = [make_structure("srtio3", case["spec"], seed=1)]
    at = ats[0]
    if case["scope"] == "ase":
        from turbomace.ase import TurboMACECalculator
        calc = TurboMACECalculator(tm)
        at.calc = calc

        def call():
            calc.reset()
            at.get_potential_energy(); at.get_forces(); at.get_stress()

        def result():
            calc.reset()
            return float(at.get_potential_energy()), np.array(at.get_forces()), stress_voigt_to_3x3(at.get_stress())
        kind = "wall"
    else:
        def call():
            return tm.compute(at, forces=True, stress=True)

        def result():
            r = tm.compute(at, forces=True, stress=True)
            return float(np.atleast_1d(r["energy"])[0]), np.asarray(r["forces"]), np.asarray(r["stress"]).reshape(3, 3)
        kind = "wall"
    from bench.plan.common import time_wall
    # dispersion-only difference against the same model without dispersion (energy per atom, max force, max stress)
    r = result()
    if d:
        base = turbomace.load(src, device=DEV, precision=case["precision"])
        rb = base.compute(at, forces=True, stress=True)
        case["_disp"] = dict(E_per_atom=(r[0] - float(np.atleast_1d(rb["energy"])[0])) / len(at),
                             F_max=float(np.abs(r[1] - np.asarray(rb["forces"])).max()))
    ms = time_wall(call)
    mm = metric(ms, case["atoms"], 1)
    mm["peak_mem_mb"] = gpu_peak_mb()
    if "_disp" in case:
        mm["dispersion_term"] = case["_disp"]
    return mm, len(ms)


# ------------------------------------------------------------------ worker
def worker(case):
    rec = {k: case[k] for k in KEYS if k in case}
    rec.update(status="ok", reason="", metric=None, samples=0, fidelity=None)
    print("affinity cpus:", len(os.sched_getaffinity(0)), flush=True)
    try:
        row = case["row"]
        if row in ("D1", "D2"):
            rec["metric"] = md_case(case)
            rec["samples"] = CHUNKS
            rec["fidelity"] = case.get("_fid") or {"E": None, "F": None, "S": None, "ok": None}
        elif row in ("D3", "D4"):
            rec["metric"] = relax_case(case)
            rec["samples"] = rec["metric"]["repeats"]
        elif row == "U2":
            rec["metric"], rec["samples"] = disp_case(case)
        else:
            raise ValueError(row)
    except Unsupported as ex:
        rec.update(status="unsupported", reason=str(ex))
    except Exception as ex:  # noqa
        import traceback
        msg = f"{type(ex).__name__}: {ex}"
        traceback.print_exc()
        rec.update(status="oom" if is_oom(msg) else "failed", reason=msg[:500])
    rec["provenance"] = provenance(case["package"])
    print("RESULT " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(json.loads(sys.argv[2]))
    elif sys.argv[1] == "check":
        check_all()

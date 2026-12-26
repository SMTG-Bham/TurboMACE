"""Measure one complete simulation policy per process with final-frame validation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np

from bench import suite
from bench.cuda_simulation import initial
from bench.cuda_workloads import Case, CELLS

DYNAMICS = ("nve", "nvt", "nvt_langevin", "npt")
POLICIES = (*DYNAMICS, "fire", "cell_fire", "lbfgs", "cell_lbfgs")


def workflow(model, args):
    from turbomace.md import MD, Bussi, CRescale, Langevin, NPT, NVE, NVT
    from turbomace.relax import ExpCell, FIRE, LBFGS, NoCell, Relaxation

    md = args.policy in DYNAMICS
    case = Case(args.system, args.atoms, "simulation", "nve" if md else "fire", batch=args.batch)
    atoms, digest, temp, dt = initial(case)
    skin = getattr(args, "skin", None)
    if md:
        ensemble = {"nve": NVE(), "nvt": NVT(Bussi()), "nvt_langevin": NVT(Langevin()),
                    "npt": NPT(Langevin(), CRescale())}
        driver = MD(model, ensemble=ensemble[args.policy], timestep=dt, fix_com=args.fix_com, seed=53,
                    log_interval=1, noise=args.noise, max_atoms=args.max_atoms,
                    skin="auto" if skin is None else skin)
        options = {"temperature": temp}
    else:
        opt = LBFGS() if args.policy.endswith("lbfgs") else FIRE()
        driver = Relaxation(model, optimizer=opt, batching="batched", max_atoms=args.max_atoms,
                            cell=ExpCell() if args.policy.startswith("cell_") else NoCell(),
                            skin="auto" if skin is None else skin)
        options = {"fmax": 1e-12}

    def run():
        return driver.run(atoms, steps=args.steps, return_stats=True, **options)

    return run, dict(policy=args.policy, system=args.system, atoms_per_system=args.atoms,
                     systems=args.batch, steps=args.steps, max_atoms=args.max_atoms, fixture_sha256=digest,
                     temperature_K=temp if md else None, timestep_fs=dt if md else None,
                     fix_com=args.fix_com if md else None, noise=args.noise if md else None)


def validate(model, results, args):
    from turbomace import load

    frames = [r.atoms for r in results]
    stress = args.policy in DYNAMICS or args.policy.startswith("cell_")
    actual = dict(energy=np.array([a.get_potential_energy() for a in frames]),
                  forces=np.concatenate([a.get_forces() for a in frames]))
    if stress:
        actual["stress"] = np.array([a.get_stress(voigt=False) for a in frames])
    expected = load(model.program, device="cpu", precision="fp64", radial="exact").compute(frames, stress=stress)
    case = dict(precision=args.precision, radial=args.radial, outputs="efs" if stress else "ef")
    return suite._accuracy(actual, expected, frames, case, "final frames, TurboMACE CPU fp64 exact radial")


def graph_usage(counters):
    """Distinguish deliberate eager controls, replay and capture fallback."""
    replay = all(c["graph_captures"] and c["graph_steps"] and not c["graph_fallbacks"] for c in counters)
    fused = replay and all(c["fused_pre_steps"] == c["graph_steps"]
                           and c["fused_post_steps"] == c["graph_post_steps"] > 0 for c in counters)
    return dict(replayed_every_run=replay, fused_every_replay=fused,
                chunks_every_run=all(c["graph_chunks"] > 0 for c in counters),
                discarded_steps=sum(c["graph_undone_steps"] for c in counters))


def measure(args):
    if getattr(args, "rebuild_mode", None):
        from bench import hip_rebuild

        with hip_rebuild.eager():
            return _measure(args, hip_rebuild)
    return _measure(args, None)


def _measure(args, experiment):
    import torch
    from turbomace import _core, _hip_backend, load

    backend = None
    device = "cpu"
    sync = lambda: None
    if args.device != "cpu":
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            raise RuntimeError("requires ROCm PyTorch and an AMD GPU")
        index = int(args.device)
        device = f"hip:{index}"
        torch.cuda.set_device(index)
        torch.cuda.init()
        sync = torch.cuda.synchronize
        backend = _hip_backend.load_backend()
        _hip_backend.check_tensor_runtime(backend, torch, index)
        os.environ["TM_HIP_SIMULATION"] = "1"
    model = load(args.model, device=device, precision=args.precision, radial=args.radial)
    run, case = workflow(model, args)
    case.update(model_sha256=suite._file_hash(args.model), precision=args.precision, radial=args.radial)
    if backend:
        torch.cuda.reset_peak_memory_stats()
    durations, counters, energy = [], [], []
    rebuilds, hashes = [], []
    for sample in range(1 + args.samples):
        trial = experiment.RebuildTrial(model, args.rebuild_mode, args.prefetch_after) if experiment else None
        with trial.installed() if trial else nullcontext():
            sync()
            start = time.perf_counter()
            results, stats = run()
            sync()
            durations.append(time.perf_counter() - start)
        if trial:
            rebuilds.append(trial.report())
            hashes.append(experiment.state_hash(results))
        if (len(results) != args.batch or any(r.failed or r.steps != args.steps for r in results)
                or any(not np.isfinite(r.atoms.positions).all() or not np.isfinite(r.energy) for r in results)):
            raise RuntimeError("all systems must complete every step with finite energies and positions")
        counters.append(asdict(stats))
        energy.append([r.energy / len(r.atoms) for r in results])
        if sample < args.samples:
            del results
    memory = dict(process_peak_rss_bytes=suite._peak_rss_bytes())
    if backend:
        free, total = torch.cuda.mem_get_info()
        memory.update(hip_owned_device=backend.memory_stats(index), engine=model.engine.memory_report(),
                      torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      device_used_after_bytes=total - free)
    timing = suite.timing_stats(durations[1:], args.atoms * args.batch, args.batch)
    timing.update(cold_seconds=durations[0], atom_steps_per_second=timing["atoms_per_second"] * args.steps)
    accuracy = validate(model, results, args)
    source = suite._source_metadata()
    source["simulation_runner_sha256"] = suite._file_hash(Path(__file__))
    source["simulation_switches"] = {key: value for key, value in os.environ.items()
                                     if key.startswith(("TM_MD_", "TM_RELAX_"))}
    out = dict(case=case, source=source,
               runtime=suite._runtime_metadata(torch, _core, device, backend),
               timing=timing, memory=memory, counters_including_cold=counters, final_eV_per_atom=energy,
               accuracy=accuracy, repeat_final_energy_equal=all(row == energy[0] for row in energy[1:]))
    if getattr(args, "skin", None) is not None:
        case["requested_skin"] = args.skin
    if experiment:
        source["rebuild_runner_sha256"] = suite._file_hash(Path(experiment.__file__))
        source["rebuild_switches"] = {k: os.environ[k] for k in experiment.EAGER}
        out["rebuilds_including_cold"] = rebuilds
        out["final_state_sha256"] = hashes
        out["repeat_final_state_equal"] = len(set(hashes)) == 1
        out["prefetch_every_run"] = all(experiment.used(row) for row in rebuilds)
    if args.policy in DYNAMICS:
        out["step_graph"] = graph_usage(counters)
        out["mean_temperature_K"] = [float(np.mean(r.log["temperature"][1:])) for r in results]
    if args.policy == "nve":
        out["max_energy_excursion_eV_per_atom"] = [
            float(np.max(np.abs(r.log["conserved"] - r.log["conserved"][0]))) / len(r.atoms) for r in results]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0", help="AMD device index or cpu for a harness smoke test")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--system", choices=("Si", "MgO", "LiH", "sheared"), default="Si")
    parser.add_argument("--atoms", type=int, choices=sorted(CELLS), default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--max-atoms", type=int)
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--radial", choices=("spline", "exact"), default="spline")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--fix-com", action="store_true", help="remove centre-of-mass motion in MD")
    parser.add_argument("--noise", choices=("hash", "torch"), default="hash")
    parser.add_argument("--skin", type=float, help="explicit Verlet skin in Angstrom")
    parser.add_argument("--rebuild-mode", choices=("sync", "serial", "overlap"),
                        help="time ordinary rebuilds or prefetch a spare list during a warm force call")
    parser.add_argument("--prefetch-after", type=int, default=1, help="warm evaluations before preparing a spare")
    parser.add_argument("--require-prefetch", action="store_true",
                        help="require adoption of a prefetched graph on every run without an allocation failure")
    parser.add_argument("--require-fused", action="store_true",
                        help="require both native halves on every replay, including the cold run")
    parser.add_argument("--require-graph", action="store_true",
                        help="fail unless every run used captured integrator graphs without fallback")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.skin is not None and (not np.isfinite(args.skin) or args.skin < 0):
        parser.error("--skin must be finite and nonnegative")
    if args.prefetch_after < 1 or (args.prefetch_after != 1 and args.rebuild_mode not in ("serial", "overlap")):
        parser.error("--prefetch-after needs a positive count and a prefetch mode")
    if args.rebuild_mode and (args.require_graph or args.require_fused or args.skin == 0):
        parser.error("rebuild trials need eager execution and a positive skin")
    if args.rebuild_mode == "overlap" and args.device == "cpu":
        parser.error("overlap needs a HIP device")
    if args.require_prefetch and args.rebuild_mode not in ("serial", "overlap"):
        parser.error("--require-prefetch needs serial or overlap mode")
    if args.require_fused and (args.device == "cpu" or not (
            args.policy == "nve" or (args.policy == "nvt_langevin" and args.noise == "torch"))):
        parser.error("--require-fused needs AMD and nve or nvt_langevin with --noise torch")
    if args.require_graph and (args.policy not in DYNAMICS or args.device == "cpu"):
        parser.error("--require-graph needs a dynamics policy and an AMD device")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device requires a nonnegative card index or cpu")
    if min(args.steps, args.samples, args.batch) < 1 or (args.max_atoms is not None and args.max_atoms < 1):
        parser.error("steps, samples, batch and max-atoms must be positive")
    if args.system in ("Si", "LiH") and args.atoms > 8 * np.prod(CELLS[args.atoms]):
        parser.error("oxygen interstitial fixtures require MgO or sheared")
    if args.output.resolve() == args.model.resolve():
        parser.error("choose an output distinct from the input program")
    report = measure(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["accuracy"]["passed"]:
        raise SystemExit("final-frame accuracy check failed")
    if args.require_prefetch and not report["prefetch_every_run"]:
        raise SystemExit("a spare list was unused or an allocation failed during a run")
    if args.require_fused and not report["step_graph"]["fused_every_replay"]:
        raise SystemExit("both fused integrator halves were required on every replay")
    if args.require_graph and not report["step_graph"]["replayed_every_run"]:
        raise SystemExit("requested step replay was absent or fell back to eager execution")


if __name__ == "__main__":
    main()

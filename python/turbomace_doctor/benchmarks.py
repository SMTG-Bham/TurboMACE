"""``turbomace bench <name>``: one command for the benchmarks of a TurboMACE source checkout.

The registry below is static data: listing it imports neither ``turbomace`` nor the ``bench`` package. ``engine`` is
built in (it works from a wheel); every other name runs a module of the checkout's ``bench/`` package in this
process, as ``python -m <module>`` would, with the arguments after the name (``turbomace bench md --help`` shows the
driver's own options). Some names fold several drivers together: a selector flag (``--sweep``, ``--host``, ...) picks
the driver and is not passed on.
"""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

SPEED, STUDY, TOOL = "speed", "study", "tool"


class Benchmark(NamedTuple):
    module: str                                  # bench module run as __main__ ("" for the built-in engine)
    kind: str                                    # SPEED, STUDY or TOOL
    help: str
    variants: Tuple[Tuple[str, str, str], ...] = ()  # (selector flag, module, what it selects)
    needs: str = ""                              # devices or packages beyond TurboMACE


BENCHMARKS: Dict[str, Benchmark] = {
    # ---- speed
    "engine": Benchmark("", SPEED, "engine time per call on a SrTiO3 supercell, with an optional parity check against mace-torch (works from a wheel)"),
    "suite": Benchmark("bench.suite", SPEED, "the reproducible case matrix: 'suite run --config cpu|cuda|metal|smoke|...', 'suite compare BASE CAND' (3% gate), 'suite hip ...' (HIP host-array matrix)"),
    "smoke": Benchmark("bench.suite", SPEED, "five quick cases: is the benchmark pipeline working (suite run --config smoke)"),
    "cpu-gate": Benchmark("bench.cpu_gate", SPEED, "controlled CPU gate: a base build against a candidate build, interleaved", needs="two builds (scripts/cluster/cpu_gate.slurm)"),
    "serial": Benchmark("bench.compare_serial", SPEED, "speed-up over serial mace-torch: mace-torch, symmetrix-xl and TurboMACE on the same weights", needs="mace-torch; symmetrix optional"),
    "native": Benchmark("bench.compare_native", SPEED, "warm single-call timings on matched TurboMACE and Symmetrix exports", needs="CUDA and Symmetrix"),
    "cuda-workloads": Benchmark("bench.cuda_workloads", SPEED, "single-GPU inference by system size, motion, model and interface", needs="CUDA"),
    "cuda-simulation": Benchmark("bench.cuda_simulation", SPEED, "complete NVE and FIRE runs on the CUDA workload matrix", needs="CUDA"),
    "cuda-history": Benchmark("bench.cuda_history", SPEED, "repeat MgO inference after changing the set of elements", needs="CUDA"),
    "moving-graph": Benchmark("bench.moving_graph_777", SPEED, "moving host coordinates and fixed-cell NVE with neighbour-list reuse", needs="CUDA"),
    "resident-graph": Benchmark("bench.resident_graph_777", SPEED, "fixed-cell GPU neighbour-list pruning with moving host coordinates", needs="CUDA"),
    "crystal-auto": Benchmark("bench.crystal_auto", SPEED, "automatic cell recognition and equivalent-site motion", needs="CUDA"),
    "crystal-locality": Benchmark("bench.crystal_locality", SPEED, "radial and environment ordering on moving graphs", needs="CUDA"),
    "crystal-strain": Benchmark("bench.crystal_strain", SPEED, "prepared strain scans and full-graph evaluation", needs="CUDA and Symmetrix"),
    "crystal-taylor": Benchmark("bench.crystal_taylor", SPEED, "experimental Taylor approximation accuracy", needs="CUDA"),
    "crystal-updates": Benchmark("bench.crystal_updates", SPEED, "fixed-background local updates", needs="CUDA"),
    "repeated": Benchmark("bench.repeated_788", SPEED, "full and repeated crystal graphs including preparation and force reconstruction", needs="CUDA"),
    "batched": Benchmark("bench.compare_batched", SPEED, "batching: mace-torch through torch-sim against TurboMACE over cell and batch sizes", needs="mace-torch, torch-sim"),
    "md": Benchmark("bench.compare_md", SPEED, "MD: turbomace.md against torch-sim and ASE",
                    (("--sweep", "bench.sweep_md", "speed against structure size"),), needs="torch-sim, mace-torch for its rows"),
    "relax": Benchmark("bench.compare_relax", SPEED, "relaxation: turbomace.relax against torch-sim's optimize",
                       (("--sweep", "bench.sweep_relax", "speed against structure size"),), needs="torch-sim, mace-torch for its rows"),
    "neighbors": Benchmark("bench.bench_neighbors", SPEED, "neighbour lists: TurboMACE's CUDA list against torch-sim's alchemiops cell list; --device cpu: the native list against ASE, vesin and matscipy", needs="CUDA and torch-sim (not for --device cpu)"),
    "cold-start": Benchmark("bench.cold_start", SPEED, "fresh-process cost before the first result: import, model load, first and second call"),
    "ase": Benchmark("bench.ase_overhead", SPEED, "per-call overhead on small cells: ASE calculator against compute() against the bare engine"),
    "export": Benchmark("bench.export_time", SPEED, "turbomace-export time and output size for mace-torch checkpoints, and loading the result", needs="mace-torch (the export extra)"),
    "lammps": Benchmark("bench.lammps_md", SPEED, "LAMMPS pair_style turbomace NVE throughput in atom-steps/s (plain, staged, KOKKOS, cpu, metal variants)", needs="LAMMPS with the plugin (TM_LAMMPS_PLUGIN/TM_LAMMPS_RUN, as the LAMMPS tests)"),
    "dispersion": Benchmark("bench.bench_dispersion", SPEED, "MACE + D3/D4: host against resident composition",
                            (("--host", "bench.dispersion_cpu", "host D3/D4 timings beside the MACE CPU step"),)),
    "cg-reuse": Benchmark("bench.cg_reuse", SPEED, "matched CUDA convolution timings on diamond cells, with rotation, reflection and derivative checks (#773)",
                          (("--sass", "bench.cg_reuse_sass", "compare the conv JIT kernels of two TM_KERNEL_CACHE directories with cuobjdump"),),
                          needs="CUDA (cuobjdump for --sass)"),
    "memory": Benchmark("bench.memory_breakdown", SPEED, "CUDA engine memory by buffer, per atom and per edge", needs="CUDA"),
    "multi-gpu": Benchmark("bench.multi_gpu", SPEED, "turbomace.MultiGPU against one GPU on mixed-size cells", needs="2+ CUDA GPUs"),
    "capacity": Benchmark("bench.plan.capacity", SPEED, "the largest system a package completes on one device (bisection over fresh processes)", needs="the cluster environments of scripts/cluster/envs"),
    "polar": Benchmark("bench.polar", SPEED, "MACE-POLAR: TurboMACE against mace-torch on NaCl cells and water clusters",
                       (("--outputs", "bench.polar_outputs", "cost of the charge/dipole/spin outputs and per-op times (CUDA)"),
                        ("--cpu", "bench.polar_cpu", "one fresh-process MACE-POLAR-1-S CPU full call")), needs="mace-torch with polar support"),
    "phonons": Benchmark("bench.phonon_frontends", SPEED, "finite-displacement phonons: native batches against serial ASE",
                         (("--sweep", "bench.phonon_sweep", "fp32 error against an fp64 exact-radial reference over supercells"),)),
    "pimd": Benchmark("bench.pimd", SPEED, "path-integral MD: step time, its stages, throughput and memory",
                      (("--multi-gpu", "bench.pimd_multi_gpu", "walkers on one GPU against a MultiGPU pool"),
                       ("--dispersion", "bench.pimd_dispersion", "share of a PIMD step spent in D3/D4"))),
    "pimd-ipi": Benchmark("bench.pimd_ipi", SPEED, "i-PI served by turbomace-ipi clients against turbomace.pimd", needs="i-PI"),
    "qtb": Benchmark("bench.qtb_water", SPEED, "classical MD, QTB and adaptive QTB on liquid water, optionally against PIMD"),
    "domain": Benchmark("bench.domain.dd", SPEED, "MD over domains (NCCL, one rank per GPU); launch every rank with srun or torchrun",
                        (("--capacity", "bench.domain.cap_dd", "largest system per memory mode"),
                         ("--check", "bench.domain.check_energies", "energies of one structure agree on every GPU count")),
                        needs="several CUDA GPUs, NCCL"),
    "gaudi": Benchmark("bench.gaudi.ef_steps", SPEED, "Gaudi2: GaudiModel step times and accuracy against the CPU references on the G0 fixtures",
                       (("--ab", "bench.gaudi.ab", "in-process interleaved A/B of two GaudiModel configurations (3% gate)"),
                        ("--kernels", "bench.gaudi.kernel_times", "per-kernel device times of one step"),
                        ("--timeline", "bench.gaudi.host_timeline", "when each host phase of one step starts and returns"),
                        ("--bundles", "bench.gaudi.bundles", "static schedule statistics of the generated TPC kernels (compile only)")),
                       needs="a Gaudi2 card and the Gaudi runtime; fixtures from gaudi-fixtures"),
    "gaudi-kernels": Benchmark("bench.gaudi.e3_conv", SPEED, "Gaudi2 plan experiments: the model-specialised conv forward kernel against a float64 numpy reference (E3)",
                               (("--conv-bwd", "bench.gaudi.e3_conv_bwd", "the conv backward kernels (E3)"),
                                ("--radial", "bench.gaudi.e4_radial", "radial path R0 against R1 (E4)"),
                                ("--r1-radial", "bench.gaudi.e4_r1_radial", "the R1 path's own kernels (E4)"),
                                ("--python", "bench.gaudi.e1_python", "a Synapse graph with a custom TPC kernel in a Python process (E1)")),
                               needs="a Gaudi2 card and the Gaudi runtime"),
    "domain-cpu": Benchmark("bench.domain.cpu_sockets", SPEED,
                            "one CPU process per socket (gloo) against one over the node; launch every rank with srun"),
    "collective-variables": Benchmark("bench.collective_variables", SPEED, "coordination sums and RMSD alongside resident forces and virials"),
    "committee-force-variance": Benchmark("bench.committee_force_variance", SPEED, "variance-only contraction against materialising member forces"),
    "committee-mean-folding": Benchmark("bench.committee_mean_folding", SPEED, "compiled OMAT committee mean with and without CPU linear folding"),
    "committee-trained-mean": Benchmark("bench.committee_trained_mean", SPEED, "trained committee means and fitted readout inference"),
    "domain-staggered": Benchmark("bench.domain_staggered", SPEED, "shared against staggered domain load balancing", needs="4 CUDA ranks"),
    "md-schedule": Benchmark("bench.md_schedule", STUDY, "SM100 fixed-cell NVT and NVE scheduling forced for other thermostats and timesteps, against tuning off (#1025)", needs="CUDA"),
    "md-skin-pilot": Benchmark("bench.md_skin_pilot", SPEED, "MD skin selection including discarded pilot runs", needs="CUDA"),
    "pimd-compact": Benchmark("bench.pimd_compact", SPEED, "compact against independent and replicated bead neighbour lists", needs="CUDA and Triton"),
    "relax-subspace": Benchmark("bench.relax_subspace", SPEED, "batched RFO and trust-region step time and optimiser state"),
    "relax-subspace-convergence": Benchmark("bench.relax_subspace_convergence", SPEED, "relaxation time, memory and evaluations to convergence"),
    "skin-ase-timing": Benchmark("bench.skin_ase_timing", SPEED, "ASE time and fresh-list parity on rotated NPT frames"),
    "skin-crossover": Benchmark("bench.skin_crossover", SPEED, "host neighbour reuse under translation and rotation"),
    "skin-stretch": Benchmark("bench.skin_stretch", SPEED, "translation and minimum-stretch skin bounds", needs="CUDA and nvcc"),
    "auto-list-displacement": Benchmark("bench.auto_list_displacement", STUDY, "the automatic compute(atoms) neighbour list against skin=0 under larger random-walk and jitter displacements (#1025)", needs="CUDA, MPA-0 or MP-0 medium"),
    "first-md": Benchmark("bench.first_md", STUDY, "first native NVE trajectory in fresh processes: per-process and per-instance costs, cold compilation and kernel-cache filesystem (#1025)", needs="CUDA"),
    "local-update-breakeven": Benchmark("bench.local_update_breakeven", STUDY, "preparation break-even of CUDA local updates against a resident full graph for different mobile-site distributions (#1025)", needs="CUDA, MPA-0 or MP-0 medium"),
    "crystal-admission": Benchmark("bench.crystal_admission", STUDY, "which decimal-lattice crystals, file round trips and workflow frames the exact CUDA crystal path accepts, and the cost of a rejection (#1024)", needs="CUDA (SM100), MPA-0 or MP-0 medium"),
    "grid-hint-store": Benchmark("bench.grid_hint_store", STUDY, "cost of storing six-pair CUDA spline grid hints in a kernel cache directory against the search a hit saves (#1024)", needs="CUDA (SM100), MPA-0 medium"),
    "skin-stretch-driver": Benchmark("bench.skin_stretch_driver", SPEED, "CUDA MD with and without automatic stretch checks", needs="CUDA"),
    "skin-trajectories": Benchmark("bench.skin_trajectories", SPEED, "host neighbour reuse on NPT and cell-relaxation frames"),
    "umbrella-md": Benchmark("bench.umbrella_md", SPEED, "independent against batched umbrella windows"),
    # ---- physics studies (accuracy, not speed)
    "metal-splines": Benchmark("bench.metal_splines", STUDY, "Metal spline growth, peak memory and MD against the 512 MiB policy", needs="Apple GPU and MACE-MPA-0 medium .tmace"),
    "committee-trained-readouts": Benchmark("bench.committee_trained_readouts", STUDY, "fit and validate bootstrap OMAT readouts on DFT phonon forces", needs="PyYAML"),
    "quartic-validation": Benchmark("bench.quartic_validation", STUDY,
                                    "validate opt-in quartic NVE on diamond Si or Ge", needs="CUDA and fp64 MPA-0"),
    "quartic-mts": Benchmark("bench.quartic_mts", STUDY,
                             "experimental multiple time stepping on diamond Si, Ge or C", needs="CUDA and fp64"),
    "tune-cache": Benchmark("bench.tune_cache", STUDY, "CUDA calibration cache hits in fresh processes by cache directory: extension digest, model fingerprint and lookup (#1023)", needs="CUDA"),
    "training-compact": Benchmark("bench.training_compact", STUDY, "force-training memory and step time with only the data's element rows trainable (elements=) against the dense module"),
    "readout-sweeps": Benchmark("bench.readout_sweeps", STUDY, "readout force features by weight sweeps against coordinate sweeps seeded across a batch (#804)"),
    "readout-ridge": Benchmark("bench.readout_ridge", STUDY, "ridge fits of the final readouts (turbomace.readout_fit) against Adam on the same weights, rMD17 molecules"),
    "readout-stream": Benchmark("bench.readout_stream", STUDY, "readout ridge fits streamed block by block (RidgeAccumulator) against ridge_path in memory: learning curve, time to a validation target, bytes kept (#804)"),
    "readout-stability": Benchmark("bench.readout_stability", STUDY, "readout ridge fits away from their data: penalty sweep, correction on stretched frames, NVT bond stability and NVE drift (#803)"),
    "training-capacity": Benchmark("bench.training_capacity", STUDY, "largest SrTiO3 force-training step that fits on the GPU, reference against projected contraction (#798, #799)"),
    "training-changing": Benchmark("bench.training_changing", STUDY, "optimiser-inclusive force-training step on a new SrTiO3 structure every step, reference against projected contraction, 40-8,640 atoms (#798)"),
    "training-symcon": Benchmark("bench.training_symcon", STUDY, "force-training step time and peak memory with the projected symmetric contraction against the reference one (#799)"),
    "training-symcon-orders": Benchmark("bench.training_symcon_orders", STUDY, "projected symmetric contraction at correlation orders 1-4 and hidden irreps up to 2e: plan storage, per-atom intermediates, step time and peak memory (#799)"),
    "training-symcon-factor": Benchmark("bench.training_symcon_factor", STUDY, "the symmetric contraction's fixed map: ranks, and training steps with it dense, factorised exactly and as sparse couplings, with forward, backward and optimiser times (#799)"),
    "centred-energy": Benchmark("bench.centred_energy", STUDY, "force fine-tuning objectives on rMD17: total, centred, per-atom energy and forces only (#805)"),
    "training-graph": Benchmark("bench.training_graph", STUDY, "force-training step replayed as a CUDA graph against the eager step (#802)"),
    "training-graph-buckets": Benchmark("bench.training_graph_buckets", STUDY, "replayed training steps over batches of changing atom and edge counts (GraphedSteps' bounded cache) against eager steps: hit rate, recordings, pools, pass time (#802)"),
    "training-graph-curve": Benchmark("bench.training_graph_curve", STUDY, "2,000-update fine-tuning curves, replayed CUDA-graph steps against eager steps (#802)"),
    "phonon-bloch": Benchmark("bench.phonon_bloch", STUDY, "exact force constants at any wave vector from the primitive cell (turbomace.bloch) against supercell phonons: time, memory, band error"),
    "hybrid-muon": Benchmark("bench.hybrid_muon", STUDY, "force fine-tuning on rMD17 with Adam everywhere against Muon on the channel matrices plus Adam (turbomace.optim)"),
    "qtb-anharmonic": Benchmark("bench.qtb_anharmonic", STUDY, "QTB leakage in a resonant anharmonic two-atom trap"),
    "qt-gle-water": Benchmark("bench.qt_gle_water", STUDY, "single-bead GLE quantum thermostat against path-integral water"),
    "gle-harmonic": Benchmark("bench.pimd_gle_harmonic", STUDY, "exact finite-timestep harmonic check of a GLE4MD/i-PI thermostat XML"),
    "pimd-adiabatic": Benchmark("bench.pimd_adiabatic_anharmonic", STUDY, "two-bead anharmonic centroid spectra against the adiabatic limit",
                                (("--cost", "bench.pimd_adiabatic_cost", "harmonic timestep and force-count study for Te-PIGS"),)),
    "mean-force-variance": Benchmark("bench.mean_force_variance", STUDY, "noise of single-replica mean-force labels against centroid_forces in a quartic trap (#534)"),
    "pimd-exchange": Benchmark("bench.pimd_exchange", STUDY, "MBAR barrier precision at matched force cost"),
    "suzuki-chin": Benchmark("bench.pimd_sc_displacement", STUDY, "Suzuki-Chin odd-bead force error against displacement"),
    "md-thermostat": Benchmark("bench.diagnose_md_thermostat", STUDY, "where a mean temperature away from the target comes from"),
    "gaudi-r16": Benchmark("bench.gaudi.r16_accuracy", STUDY, "Gaudi2: accuracy of 16-bit storage of the conv radial weights, emulated on the CPU (#177)"),
    "plumed-metad-grid": Benchmark("bench.plumed_metad_grid", STUDY, "direct against gridded 1D PLUMED METAD: deposition, restart and evaluation cost and accuracy at fixed histories", needs="PLUMED (PLUMED_KERNEL and the plumed binding)"),
    "surrogate-swap": Benchmark("bench.surrogate_swap", STUDY, "blocks of cheap surrogate swaps with one corrected model energy (#794): effective samples per second against serial, prefetched and local swap MC"),
    "swap-local": Benchmark("bench.swap_local", STUDY, "swap Monte Carlo with local site-energy changes (local=True) against full evaluations, by cell size"),
    "swap-prefetch": Benchmark("bench.swap_prefetch", STUDY, "swap Monte Carlo with prefetched rejection paths (prefetch=k and auto) against one proposal per call and against packing walkers"),
    "training-trace": Benchmark("bench.training_backward_trace", STUDY, "autograd nodes, gradients and step time of loss.backward() against backward(inputs=trainable) in force training, per PyTorch version"),
    "phonon-commensurate": Benchmark("bench.phonon_commensurate", STUDY, "phonons at selected q-points in the smallest supercells against one diagonal supercell, for q sets, a band path and a mesh"),
    "plumed-walkers": Benchmark("bench.plumed_walkers", STUDY, "PLUMED's per-step cost across walkers and beads against the device restraint, on CPU and CUDA", needs="PLUMED (PLUMED_KERNEL and the plumed binding)"),
    "expanded-water": Benchmark("bench.expanded_equilibrium", STUDY, "expanded-ensemble (thermal, multibaric OPES) MACE water averages against separate fixed-state runs (#733)",
                                (("--long", "bench.expanded_long", "independent 50 ps trajectories"),
                                 ("--long-analysis", "bench.expanded_long_analysis", "compare the --long runs' expanded and direct averages"),
                                 ("--paired", "bench.expanded_paired", "the matched-start 300 K control"),
                                 ("--diagnose", "bench.expanded_diagnose", "300 K diagnostics of the 50 ps and matched-start runs")),
                                needs="CUDA (not for --long-analysis or --diagnose)"),
    "native-sampling": Benchmark("bench.native_sampling", STUDY, "native OPES and metadynamics on MACE water: CUDA step-graph invariance and timings (#731)",
                                 (("--deposition", "bench.sampling_deposition", "CUDA event timings of one fp64 walker's update, model and CV excluded"),),
                                 needs="CUDA"),
    "sampling-statistics": Benchmark("bench.sampling_statistics", STUDY, "seeded local Metropolis tests of native sampling updates on finite CV grids (#731)"),
    "shared-walkers": Benchmark("bench.shared_walkers", STUDY, "shared OPES walker histories: time to a water hydrogen-exchange symmetry error (#732)", needs="CUDA"),
    "cuda-spline-tables": Benchmark("bench.cuda_spline_tables", STUDY, "CUDA spline tables: automatic against forced cubic, quintic and exact (select), incremental growth (grow), host builds (host) and fixed single-pair grids (grid), one process per case (#970-#972, #1024)", needs="CUDA, nvidia-smi"),
    "plumed-md": Benchmark("bench.plumed_md", STUDY, "what a PLUMED bias costs classical MD end to end, against unbiased, one-sync and device-restraint runs", needs="PLUMED (PLUMED_KERNEL and the plumed binding)"),
    # ---- tools
    "omitted-pairs": Benchmark("bench.omitted_pairs.replay", STUDY, "replay fixed-cell trajectories with sparse pair checks",
                               (("--validate", "bench.omitted_pairs.validate", "compare against complete image tuples"),
                                ("--liquids", "bench.omitted_pairs.liquids", "write fixed-cell liquid trajectories to replay (#1019)")),
                               needs="standalone _omitted extension on PYTHONPATH"),
    "spline-shells": Benchmark("bench.spline_shells", TOOL, "count Si spline rows by neighbour shell for MP-0 and MPA-0"),
    "approximate-angular": Benchmark("bench.approximate_angular_projection", TOOL,
                                     "write a separate approximate fp64 angular projection model for research"),
    "split-radial": Benchmark("bench.split_radial", TOOL, "write an experimental MPA-0 model with a separate final radial grid"),
    "report": Benchmark("bench.report", TOOL, "regenerate the benchmark tables and plots of the docs from archived result sets"),
    "stats": Benchmark("bench.repeat_stats", TOOL, "median and spread of independent repeats of one comparison"),
    "piglet-xml": Benchmark("bench.piglet_xml", TOOL, "write a PIGLET or quantum-thermostat i-PI section from the GLE4MD library"),
    "gaudi-fixtures": Benchmark("bench.gaudi_fixtures", TOOL, "write the Gaudi2 G0 fixtures: programs, graphs, CPU references and per-op values"),
    "op-inventory": Benchmark("bench.op_inventory", TOOL, "the ops of an exported program with their shapes and Gaudi2 backend eligibility"),
}

# bench modules that are shared code, not commands (the registry test classifies every bench/**/*.py)
LIBRARIES = frozenset({"bench", "bench.compare_common", "bench.md_common", "bench.structures", "bench.plan",
                       "bench.plan.common", "bench.plan.records", "bench.plan.probe", "bench.plan.compete_report",
                       "bench._pimd_compact", "bench.pimd_exchange_gate", "bench.domain.collect"})
SUITE_HIP = "bench.hip"


def modules() -> List[str]:
    """Every bench module the registry runs."""
    out = [b.module for b in BENCHMARKS.values() if b.module] + [SUITE_HIP]
    return sorted({*out, *(m for b in BENCHMARKS.values() for _, m, _ in b.variants)})


def listing() -> str:
    lines = ["usage: turbomace bench <name> [options]   (turbomace bench <name> --help: that benchmark's options)", ""]
    titles = {SPEED: "Speed benchmarks", STUDY: "Physics studies (accuracy, not speed)", TOOL: "Tools"}
    for kind in (SPEED, STUDY, TOOL):
        lines.append(titles[kind] + ":")
        for name, b in BENCHMARKS.items():
            if b.kind != kind:
                continue
            lines.append(f"  {name:15s} {b.help}")
            for flag, _, what in b.variants:
                lines.append(f"  {'':15s}   {flag}: {what}")
            if b.needs:
                lines.append(f"  {'':15s}   needs: {b.needs}")
        lines.append("")
    lines.append("Every name except engine runs from a TurboMACE source checkout (its bench/ package); the checkout is the one\n"
                 "the installed turbomace comes from, or TURBOMACE_BENCH_ROOT. Results go where each benchmark's --output says.")
    return "\n".join(lines)


def find_checkout() -> Optional[Path]:
    """The source checkout whose ``bench/`` to run: TURBOMACE_BENCH_ROOT, else the one the installed turbomace comes
    from (an editable install), else the current directory. Found without importing turbomace."""
    candidates = []
    if os.environ.get("TURBOMACE_BENCH_ROOT"):
        candidates.append(Path(os.environ["TURBOMACE_BENCH_ROOT"]))
    try:
        spec = find_spec("turbomace")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        candidates.append(Path(spec.origin).resolve().parents[2])  # <root>/python/turbomace/__init__.py
    candidates.append(Path.cwd())
    for root in candidates:
        if (root / "bench" / "suite.py").is_file() and (root / "python" / "turbomace").is_dir():
            return root.resolve()
    return None


def resolve(name: str, args: List[str], root: Path) -> Tuple[str, List[str]]:
    """The module to run and its arguments, after the selector flags and name-specific shortcuts."""
    b = BENCHMARKS[name]
    module, rest = b.module, list(args)
    for flag, target, _ in b.variants:
        if flag in rest:
            rest.remove(flag)
            module = target
            break
    if name == "smoke":
        rest = ["run", "--config", str(root / "bench" / "configs" / "smoke.json"), *rest]
        if "--output" not in rest:
            rest += ["--output", str(root / "bench" / "results" / "smoke.json")]
    elif name == "suite":
        if rest[:1] == ["hip"]:
            return SUITE_HIP, rest[1:]
        if "--config" in rest:  # a config name (cpu, cuda, ...) stands for bench/configs/<name>.json
            i = rest.index("--config") + 1
            if i < len(rest) and not os.path.exists(rest[i]):
                named = root / "bench" / "configs" / f"{rest[i]}.json"
                if named.is_file():
                    rest[i] = str(named)
    return module, rest


def run(name: str, args: List[str]) -> int:
    import runpy

    root = find_checkout()
    if root is None:
        sys.stderr.write(f"turbomace bench {name}: needs a TurboMACE source checkout (its bench/ package); this "
                         "turbomace is not an editable install of one. Run it inside a checkout, or set "
                         "TURBOMACE_BENCH_ROOT to one. 'turbomace bench engine MODEL.tmace' works without.\n")
        return 2
    module, rest = resolve(name, args, root)
    if name == "smoke":
        os.makedirs(root / "bench" / "results", exist_ok=True)
    sys.stderr.write(f"turbomace bench {name}: {module} from {root}\n")
    sys.path.insert(0, str(root))
    spec = find_spec(module)
    sys.argv = [spec.origin if spec is not None and spec.origin else module, *rest]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        sys.stderr.write(f"{code}\n")
        return 1
    return 0

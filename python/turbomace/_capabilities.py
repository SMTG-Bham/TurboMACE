"""The capability matrix: which feature works on which backend.

This module is the machine-readable source of ``docs/reference/capabilities.md``. ``python -m turbomace._capabilities``
prints the Markdown tables that the page embeds; ``tests/interfaces/test_capabilities.py`` keeps the page, this table
and the guards in the code in agreement.

Every cell is ``{"status": ..., "note": ..., "guard": ...}``.

``status``
    ``"yes"`` (supported), ``"partial"`` (supported with the limit in the note), ``"no"`` (rejected: the request
    raises, or no such option exists), ``"gap"`` (not supported and nothing rejects it: a defect or an unverified
    path, tracked in the issue named in the note), ``"n/a"`` (the question does not arise on that backend).
``guard``
    Required for every ``"no"`` and ``"gap"`` cell, the evidence:

    ``("probe", name)``
        a function of the test file that calls the API on a tiny model and checks that it raises (or that the
        attribute is missing). It runs on the backends of the machine (CPU always, Metal on a Mac).
    ``("source", path, text)``
        the guard's message or marker must still appear in the file (CUDA and HIP cells, and anything that cannot
        run in a test); ``path`` is relative to the repository root.

    For a ``"gap"`` cell the probe or source text shows that the hole is still there, so the test fails when the
    hole is closed and the cell has to be updated.
"""

from __future__ import annotations

BACKENDS = ("cpu", "cuda", "hip", "metal", "gaudi")
BACKEND_TITLES = {"cpu": "CPU", "cuda": "CUDA", "hip": "HIP (experimental)", "metal": "Metal",
                  "gaudi": "Gaudi2 (in development)"}
STATUSES = ("yes", "partial", "no", "gap", "n/a")

_M = "python/turbomace/model.py"


def _c(status, note="", guard=None):
    return {"status": status, "note": note, "guard": guard}


def _src(path, text):
    return ("source", path, text)


_SIM = "python/turbomace/_simulation.py"
_HIP_SIM = _src(_SIM, "TM_HIP_SIMULATION")

GROUPS = (
    ("model", "Model options"),
    ("engine", "Engine features"),
    ("frontends", "Frontends and workflows"),
    ("scale", "Several devices"),
)

FEATURES = (
    # ---- model options
    dict(id="precision_fp64", group="model", label="fp64 network values", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes"),
        metal=_c("no", "Apple GPUs have no fp64; `load` raises `ValueError`", ("probe", "fp64_rejected")))),
    dict(id="precision_fp32", group="model", label="fp32 network values", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "optional TF32"), hip=_c("yes"), metal=_c("yes", "the only precision"))),
    dict(id="precision_mixed", group="model", label="Mixed precision (`precision=\"mixed\"`)", cells=dict(
        cpu=_c("no", "`ValueError`", _src(_M, "runs on CUDA only")),
        cuda=_c("yes", "fp32 values, split-fp16 tensor-core linears, fp64 energy sum"),
        hip=_c("no", "`ValueError`", _src(_M, "runs on CUDA only")),
        metal=_c("no", "`ValueError`", _src(_M, "runs on CUDA only")))),
    dict(id="radial_spline", group="model", label="Splined radial functions", cells=dict(
        cpu=_c("yes", "`bspline` by default, also `cubic` and `xtable` for eligible distance transforms"),
        cuda=_c("yes", "`cubic` by default, then `bspline` and `quintic` if over budget"),
        hip=_c("yes", "host-built `cubic` tables only"),
        metal=_c("yes", "`cubic` or `quintic`"))),
    dict(id="radial_exact", group="model", label="Exact radial MLP", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes"),
        metal=_c("yes", "also the fallback, with a warning, when the spline tables exceed `spline_mem_budget`"))),
    dict(id="polar", group="model", label="Polar models (long-range electrostatics)", cells=dict(
        cpu=_c("yes", "also mace-torch's box around an open structure (`mixed_periodic`, `molecule_in_box`, "
                      "and `pbc`, `slab` by default)"),
        cuda=_c("yes", "tiled up to the long-range stage; also mace-torch's box around an open structure (as on the CPU): "
                       "its k-vectors follow the positions, so such a call reads the positions back, rebuilds "
                       "them and runs no CUDA graph; refused under a domain decomposition"),
        hip=_c("partial", "experimental MACE-POLAR with `TM_HIP_POLAR=1`, eager execution and fp64 electrostatics. "
                          "Hardware qualification pending (#555)",
               _src("build_tools/hip_transpile.py", "TM_HIP_POLAR")),
        metal=_c("yes", "the six polar ops run on the host in fp64, synchronising the GPU before each"))),
    dict(id="macefield", group="model", label="MACEField models (uniform electric field: polarisation, Born charges, susceptibility)",
         cells=dict(
        cpu=_c("yes", "the field blocks between the interaction layers on any hidden irreps (0e and 1o: the tutorial "
                      "checkpoints and MACEField-MH-1; l >= 2 through the `field_tp` op); `compute(response=True)`, "
                      "the ASE properties, `FieldContributionCalculator`"),
        cuda=_c("yes", "as on the CPU; also `domains=` (the field from `atoms.info`; energy, forces and stress, no "
                        "dipole or response) and `pair_style turbomace` with `efield` on any number of ranks "
                        "(not `turbomace/kk`)"),
        hip=_c("no", "`NotImplementedError` at load: the field blocks have no kernels on this backend yet",
               _src(_M, "MACEField models run on the CPU, CUDA and Metal engines so far")),
        metal=_c("yes", "fp32, 0e and 1o hidden features (l >= 2, the `field_tp` op, is refused at load): the field "
                        "blocks' `dot_uvu` / `scale_uvu` on the host in fp64, as the polar ops; "
                        "`compute(response=True)`, the ASE properties, MD and relaxation; per-atom virials; LAMMPS "
                        "on any number of ranks"))),
    dict(id="maceles", group="model", label="MACELES models (latent Ewald long-range energy, monopole charges)", cells=dict(
        cpu=_c("yes", "native `lr_les` op (direct k-sum, erf pair sum for open structures): `compute`, the ASE calculator "
                      "(`charges`), MD, relaxation, torch-sim, path-integral MD, committees and LAMMPS (CUDA, the CPU "
                      "and Metal on any number of ranks in a periodic box; open boxes on one rank; not "
                      "`turbomace/kk`); slabs raise"),
        cuda=_c("yes", "as on the CPU, and `domains=` (the structure factors all-reduced over the ranks)"),
        hip=_c("no", "`NotImplementedError` at load: the latent Ewald op has no HIP kernels yet",
               _src(_M, "Ewald op has no HIP kernels yet")),
        metal=_c("yes", "fp32: the `lr_les` op on the host in fp64, as the polar ops; run on an M1 Max: the pinned "
                        "kernel rows, a synthetic model and the trained MACELES-OFF small checkpoint against the "
                        "reference evaluation, the MD and relaxation drivers against the CPU engine, and LAMMPS "
                        "on 1, 2 and 4 ranks"))),
    dict(id="sum_model", group="model", label="Sum of independent potentials (compute, MD, relaxation)", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "single device"),
        hip=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")),
        metal=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")))),
    dict(id="fixed_charges", group="model", label="Fixed-charge Ewald, PME and DSF potentials (compute, MD, relaxation)", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "single device"),
        hip=_c("no", "CPU and CUDA only", _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")),
        metal=_c("no", "CPU and CUDA only", _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")))),
    dict(id="dispersion", group="model", label="D2, D3 and D4 dispersion", cells=dict(
        cpu=_c("yes", "host, fp64"), cuda=_c("yes", "on the GPU"),
        hip=_c("partial", "host fp64 by default. `TM_HIP_DISPERSION=1` opts into AMD kernels on host and resident calls",
               _src("python/turbomace/_hip_torch.py", "HIP resident dispersion needs")),
        metal=_c("yes", "host fp64 correction, also for `mps` tensors"))),
    dict(id="fourier_d3", group="model", label="FourierD3 (reciprocal-space D3(BJ), opt-in, fully periodic)", cells=dict(
        cpu=_c("yes", "native host fp64"), cuda=_c("yes", "native, cuFFT"),
        hip=_c("no", "CPU, CUDA and Metal (host) models",
               _src("python/turbomace/fourier_d3.py", "native FourierD3 runs on CPU, CUDA and Metal (host) models")),
        metal=_c("yes", "host fp64 correction"))),
    dict(id="export_limits", group="model",
         label="Models outside the exporter's set: harmonics above l = 6, classes other than MACE, ScaleShiftMACE, MACELES, "
               "PolarMACE and MACEField, polar multipoles above l = 1, splined GTO integrals", cells={
             b: _c("no", "the exporter raises", _src("python/turbomace/export/polar.py",
                                                    "splined GTO radial integrals are not supported"))
             for b in BACKENDS}),
    dict(id="embedding", group="model", label="Joint embeddings (charge, spin)", cells=dict(
        cpu=_c("yes", "per-atom features from `atoms.arrays`"),
        cuda=_c("yes", "per-atom features from `atoms.arrays`, not with `domains=`"),
        hip=_c("yes"), metal=_c("yes", "per-system rows gathered by the engine"))),
    dict(id="mixed_heads", group="model", label="Mixed heads in one batch (a head per structure)", cells=dict(
        cpu=_c("yes", "programs exported with `heads=`; the head from `atoms.info['head']`, torch-sim's `state.system_extras['head']` "
                      ""),
        **{b: _c("no", "a program with several heads runs its default head for every structure, with a warning; "
                      "`load(..., head=...)` chooses one",
                 _src(_M, "evaluates one head per structure on the CPU only"))
           for b in ("cuda", "hip", "metal")})),
    dict(id="blocks", group="model", label="NonLinear (fused `nl_gate`) and attention blocks, ZBL", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes"), metal=_c("yes"))),
    dict(id="num_threads", group="model", label="`num_threads` (OpenMP threads per model)", cells=dict(
        cpu=_c("yes"),
        cuda=_c("no", "`ValueError`", _src(_M, "num_threads applies to CPU models only")),
        hip=_c("no", "`ValueError`", _src(_M, "num_threads applies to CPU models only")),
        metal=_c("no", "`ValueError`", ("probe", "num_threads_rejected")))),
    # ---- engine features
    dict(id="resident", group="engine", label="Device-resident tensors in `compute_torch`", cells=dict(
        cpu=_c("n/a", "CPU tensors"),
        cuda=_c("yes"),
        hip=_c("partial", "ROCm PyTorch and a rebuilt extension. Dispersion needs `TM_HIP_DISPERSION=1`"),
        metal=_c("yes", "`mps` tensors in fp32"))),
    dict(id="prepare_graph", group="engine", label="`prepare_graph` (engine-owned graph)", cells=dict(
        cpu=_c("yes", "host"), cuda=_c("yes"), hip=_c("partial", "resident tensors, rebuilt extension"),
        metal=_c("yes", "host sort; the GPU search builds it without edge arrays"))),
    dict(id="counts_only", group="engine", label="Counts-only graphs (`prepare_graph_counts`, `set_cell_list`)", cells=dict(
        cpu=_c("no", "`ValueError`", ("probe", "counts_only_rejected")),
        cuda=_c("yes", "the default from 131,072 atoms"),
        hip=_c("partial", "experimental `engine.regen_edges = 1` with compact ROCm searches below INT32_MAX",
               _src("python/turbomace/_hip_counts.py", "has_experimental_regen")),
        metal=_c("no", "`NotImplementedError`: the engine is not tiled", ("probe", "counts_only_rejected")))),
    dict(id="device_neighbors", group="engine", label="Neighbour list and graph built on the device", cells=dict(
        cpu=_c("n/a", "host lists"),
        cuda=_c("yes", "`batched_neighbor_list`"),
        hip=_c("partial", "experimental ROCm `hip_neighbor_list` and hipCUB graph construction with `TM_HIP_DEVICE_GRAPH_EDGES=1`",
               _src("python/turbomace/neighbors.py", "def hip_neighbor_list(")),
        metal=_c("partial", "GPU cell-list search (`prepare_graph_search`) for the drivers; `compute(atoms)` "
                            "builds on the host"))),
    dict(id="tiling", group="engine", label="Receiver tiling and tile budgets", cells=dict(
        cpu=_c("no", "no such engine option", ("probe", "no_tiling_option")),
        cuda=_c("yes", "automatic"),
        hip=_c("partial", "explicit `tile_rows` or experimental `auto_tile` with `reserve_external`",
               _src("cpp/src/hip/hip_host_engine.hpp", "automatic HIP tiling requires TM_PLAN enabled")),
        metal=_c("no", "no such engine option", ("probe", "no_tiling_option")))),
    dict(id="checkpointing", group="engine", label="Checkpointing (recompute layers in backward)", cells=dict(
        cpu=_c("no", "no such engine option", ("probe", "no_checkpointing_option")),
        cuda=_c("yes"), hip=_c("yes", "opt-in"),
        metal=_c("no", "no such engine option", ("probe", "no_checkpointing_option")))),
    dict(id="graph_replay", group="engine", label="GPU graph replay", cells=dict(
        cpu=_c("n/a", "a CUDA feature"),
        cuda=_c("yes", "small systems, `TM_GRAPH`"),
        hip=_c("partial", "eager by default. Experimental replay uses `TM_HIP_EXPERIMENTAL_GRAPH=1`. For direct resident buffers also set `engine.static_io=True`"),
        metal=_c("no", "not implemented", _src("cpp/src/cuda/cuda_engine.cu", "TM_GRAPH=1 forces it on")))),
    dict(id="streams", group="engine", label="Order against the caller's torch stream (`compute_torch`)", cells=dict(
        cpu=_c("n/a", "synchronous host calls"),
        cuda=_c("yes", "enqueues on the current torch stream, asynchronous by default on a cached graph; steps that "
                       "synchronise include a graph rebuild (new version), `check_geometry=True`, the polar box around "
                       "an open structure and lazy tile lists (a host sync per tile and pass); a graph capture runs on "
                       "an engine-owned stream joined to the caller's by events, and a replay launches on the caller's "
                       "stream"),
        hip=_c("partial", "enqueues on the current PyTorch stream (`wait_stream`, `record_stream`); warm untiled calls "
                          "with cached topology and `check_geometry=False` can return before the work is done, and graph "
                          "preparation and the feature and geometry checks synchronise; serialise calls that share a "
                          "model; from the source, not timed on AMD hardware"),
        metal=_c("yes", "synchronous: `torch.mps.synchronize()` before the call, which waits for its own command "
                        "buffers"))),
    dict(id="memory", group="engine",
         label="Memory controls: `memory_report()`, `release_workspace()`, `spline_mem_budget`, `max_atoms`",
         cells=dict(
             cpu=_c("yes", "spline tables up to 4 GiB by default, then the exact radial MLP with a warning; `max_atoms` "
                           "per MD or relaxation batch"),
             cuda=_c("yes", "spline tables up to 1/16 of the GPU's memory (512 MiB to 4 GiB) by default; `max_atoms` "
                            "from the free memory by default, halved on out-of-memory; also `host_offload` (tiled "
                            "layers' inputs in pinned host memory) and `TM_CUDA_ALLOCATOR=torch`"),
             hip=_c("partial", "the four controls, with CUDA's spline default; `max_atoms` bounds batches of "
                               "independent structures and shrinks after a typed allocation failure. Experimental "
                               "`host_offload` and `tile_host_keep` use pinned host memory, off by default. "
                               "The torch allocator is unavailable. AMD measurements are pending"),
             metal=_c("yes", "cubic up to 512 MiB, then quintic up to 1/16 of unified memory (512 MiB to 4 GiB) "
                             "by default. `max_atoms` per MD or relaxation batch. No host offload"))),
    # ---- frontends and workflows
    dict(id="ase", group="frontends", label="ASE calculator, `compute(atoms)`", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "host neighbour lists"), metal=_c("yes"))),
    dict(id="atom_virial", group="frontends",
         label="Per-atom virials: `compute(atom_virial=True)`, ASE `stresses`, torch-sim `per_atom_stresses`",
         cells=dict(
             cpu=_c("partial", "polar models, MACELES and dispersion corrections raise `ValueError`"),
             cuda=_c("partial", "as on the CPU"),
             hip=_c("no", "`NotImplementedError`; the ASE calculator does not list `stresses`",
                    _src(_M, "per-atom virials are not implemented on the HIP backend")),
             metal=_c("partial", "as on the CPU: float64 from host arrays, float32 on resident `mps` tensors"))),
    dict(id="md_relax", group="frontends", label="Batched MD and relaxation", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "state on the GPU"),
        hip=_c("partial", "experimental single-device ROCm with `TM_HIP_SIMULATION=1`, single-head short-range "
               "models without dispersion", _HIP_SIM),
        metal=_c("yes", "float32 `mps` state from 1024 atoms per call (MD), 6144 (relaxation) and 192 (BFGS); float64 host state below that, for polar models and MACELES and for the components without an `mps` path (`TM_METAL_STATE`)"))),
    dict(id="pimd", group="frontends", label="Path-integral MD", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"),
        hip=_c("partial", "experimental `TM_HIP_PIMD=1` on one ROCm device with a single-head short-range "
               "model without dispersion", _src("python/turbomace/pimd/forces.py", "TM_HIP_PIMD")),
        metal=_c("yes", "state on the host"))),
    dict(id="vibrations", group="frontends", label="Vibrations and phonons", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "host-batched forces"), metal=_c("yes"))),
    dict(id="vibrations_constraints", group="frontends",
         label="Vibrations with constraints other than FixAtoms, FixCartesian, FixedPlane and FixedLine; constrained "
               "Phonons", cells={
             b: _c("no", "`ValueError`: a partial constraint keeps an atom's free directions, others have no "
                         "per-atom free directions; phonons are the periodic crystal's modes with every atom free",
                   _src("python/turbomace/_constrained_vibrations.py", "Vibrations supports"))
             for b in BACKENDS}),
    dict(id="torch_op", group="frontends", label="Autograd op `torch_op.energy` (first derivatives)", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "resident ROCm tensors"),
        metal=_c("yes", "`mps` tensors in fp32"))),
    dict(id="higher_order", group="frontends",
         label="Second derivatives through `torch_op.energy` (`create_graph=True`, Hessians)", cells=dict(
             cpu=_c("partial", "served by the training path (slow) for `radial=\"exact\"` fp64 models; `RuntimeError` "
                               "for the default spline radial", ("probe", "create_graph_rejected")),
             cuda=_c("partial", "served by the training path on the model's GPU for `radial=\"exact\"` fp64 models "
                                "; `RuntimeError` for the spline radial or fp32",
                     _src("python/turbomace/torch_op.py", "the training path runs on the CPU or on CUDA")),
             hip=_c("no", "`RuntimeError`", _src("python/turbomace/torch_op.py",
                                                 "supports only first-order derivatives")),
             metal=_c("no", "`RuntimeError`", ("probe", "create_graph_rejected")))),
    dict(id="training", group="frontends",
         label="Training path `training.TrainableProgram` (any-order derivatives, weight gradients)", cells=dict(
             cpu=_c("partial", "pure torch in float64 or float32 with the exact radial MLP, much slower than the engine; no "
                               "polar models or dispersion"),
             cuda=_c("partial", "the same pure-torch path on CUDA tensors (`.to(\"cuda\", dtype)`, fp64 or fp32)",
                     _src("python/turbomace/training.py", "the dtype of the weights")),
             **{b: _c("no", "not supported; `ValueError` unless the tensors are on the weights' device",
                      _src("python/turbomace/training.py", "the weights are on"))
                for b in ("hip", "metal")})),
    dict(id="other_gradients", group="frontends",
         label="`torch_op` gradients with respect to shifts, cells, total charges or external fields", cells={
             b: _c("no", "`ValueError`: positions only; model weights are not torch parameters",
                   _src("python/turbomace/torch_op.py", "TurboMACE energy does not provide gradients with respect to"))
             for b in BACKENDS}),
    dict(id="embedding_frontends", group="frontends",
         label="Charge and spin inputs through MD, relaxation, PIMD and `torch_op`", cells=dict(
             cpu=_c("yes", "read from `atoms.info` as `compute` reads them; `torch_op.energy` takes `features` or "
                           "`total_charges`/`total_spins`"),
             cuda=_c("yes", "also `domains=`, from the `ase.Atoms` input; a `DistributedAtoms` input has no `info` and "
                            "gets the defaults (charge 0, spin 1)"),
             hip=_c("yes", "`torch_op.energy` and the experimental short-range simulation drivers"),
             metal=_c("yes"))),
    dict(id="torchsim", group="frontends", label="torch-sim model", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"),
        hip=_c("partial", "experimental `TM_HIP_TORCHSIM=1` with ROCm PyTorch and a single short-range head",
               _src("python/turbomace/torchsim.py", 'require_opt_in("TM_HIP_TORCHSIM"')),
        metal=_c("yes", "`mps` tensors in fp32; the neighbour list is built on the host"))),
    dict(id="lammps", group="frontends", label="LAMMPS `pair_style turbomace`", cells=dict(
        cpu=_c("yes", "polar models with `charge`, `spin` and `efield` keywords and MACELES models: fully periodic "
                      "boxes on any number of ranks, open and slab boxes and a field on one rank"),
        cuda=_c("yes", "also KOKKOS; polar models with `pair_style turbomace` with `charge`, `spin` and `efield` "
                       "keywords: fully periodic boxes on any number of ranks, open and slab boxes on one "
                       "rank; MACELES models in periodic boxes on any number of ranks, open boxes on one "
                       "rank, not with KOKKOS; MACEField models with `efield` on any number of ranks, not with "
                       "KOKKOS"),
        hip=_c("partial", "experimental `device hip` with the separate HIP library. Short-range models, "
                          "host-staged MPI and KOKKOS HIP. AMD qualification pending",
               _src("lammps/pair_turbomace.cpp", "device hip needs libturbomace_lammps_hip")),
        metal=_c("partial", "fp32; any number of MPI ranks, the layer features exchanged through host memory; "
                         "polar and MACELES models as on the CPU (tested on an M1 Max on 1, 2 and 4 "
                         "ranks in a periodic box, polar models also in slab and open boxes, with and without a "
                         "field); "
                            "MACEField models on any number of ranks; `device auto` takes Metal on several ranks "
                            "too"))),
    dict(id="lammps_inputs", group="frontends",
         label="LAMMPS with per-atom virials, dispersion or per-atom input features", cells=dict(
             cpu=_c("partial", "per-atom virials (`compute stress/atom`) work; per-atom input features raise (fix a "
                               "charge and spin at export); `fourier_d3` for fully periodic cells; no D4, whose EEQ "
                               "charges are a global solve",
                    _src("lammps/pair_turbomace.cpp", "needs per-atom input features, which LAMMPS does not provide")),
             cuda=_c("partial", "as on the CPU; `pair_style turbomace/kk` rejects per-atom virials and FourierD3",
                     _src("lammps/pair_turbomace_kokkos.cpp", "does not compute per-atom virials")),
             hip=_c("no", "global virial and per-atom energies only. No dispersion or per-atom inputs",
                    _src("cpp/bindings/lammps_api.cpp", "HIP LAMMPS does not supply per-atom virials")),
             metal=_c("partial", "per-atom virials (`compute stress/atom`) work on one and several ranks; "
                                "per-atom input features raise (fix a charge and spin at export where applicable); `fourier_d3` for fully periodic cells; no D4",
                      _src("lammps/pair_turbomace.cpp", "needs per-atom input features, which LAMMPS does not provide")))),
    dict(id="lammps_timing", group="frontends", label="LAMMPS `compute turbomace/timing` (time per pair call by stage)",
         cells=dict(
             cpu=_c("yes", "graph, forward, backward and halo exchange; the slowest rank's breakdown and the imbalance "
                           ""),
             cuda=_c("yes", "also KOKKOS; adds the host-device copies; synchronises the GPU at each stage boundary "
                            "only while the compute is defined"),
             hip=_c("partial", "experimental graph, transfer, forward, backward and staged halo timings",
                    _src("cpp/bindings/lammps_hip.hpp", "tm_stage_hook(*engine.native, timing)")),
             metal=_c("partial", "the engine's whole pass is reported as forward (no forward/backward split); not "
                                 "tested on a Mac"))),
    # ---- several devices
    dict(id="domains", group="scale", label="Domain decomposition (`domains=`)", cells=dict(
        cpu=_c("yes", "one gloo process per domain, typically one per socket (`init_from_slurm('gloo', "
                      "device='cpu')`), the halo through shared memory on one node; fully periodic structures, "
                      "dispersion corrections on every rank; polar and MACELES models with their long-range sums "
                      "all-reduced over the ranks"),
        cuda=_c("yes", "fully periodic structures, dispersion corrections (the ranks share the pairs and the "
                       "three-body term, and each solves the charges of D4); polar and MACELES models with their long-range sums "
                       "all-reduced over the ranks; MACEField models at the structure's field"),
        hip=_c("partial", "experimental `DomainSystem` with `TM_HIP_DOMAINS=1`, one ROCm device per rank, "
               "host-staged Gloo and short-range models without dispersion. Add `TM_HIP_SIMULATION=1` for "
               "MD and relaxation",
               _src("python/turbomace/domain_decomposition/_hip.py", "TM_HIP_DOMAINS")),
        metal=_c("no", "`ValueError`", ("probe", "domains_reject_metal")))),
    dict(id="multigpu", group="scale", label="`MultiGPU` (batches over devices)", cells=dict(
        cpu=_c("no", "`MultiGPU` raises `ValueError` at construction",
               ("probe", "multigpu_rejects_model")),
        cuda=_c("yes"),
        hip=_c("partial", "inference only: its MD and relaxation raise",
               _src("python/turbomace/multi_gpu.py", "HIP MultiGPU MD is not implemented")),
        metal=_c("no", "`MultiGPU` raises `ValueError` at construction",
                 ("probe", "multigpu_rejects_model")))),
)


_G = "python/turbomace/gaudi/model.py"
# Gaudi2 (device="hpu", turbomace.gaudi.GaudiModel). Its "no" and "gap" cells use source-level guards: the card is
# not on the machines that run this test, so the static probes read the Gaudi source instead (test_capabilities.py)
_GAUDI = dict(
    precision_fp64=_c("no", "the card computes in float32; `load` raises `ValueError`",
                      _src(_M, "device='hpu' runs float32 on the Gaudi card")),
    precision_fp32=_c("yes", "the only precision"),
    precision_mixed=_c("no", "`ValueError`: the card runs float32", _src(_M, "device='hpu' runs float32 on the Gaudi card")),
    export_limits=_c("no", "the exporter raises", _src("python/turbomace/export/polar.py",
                                                       "splined GTO radial integrals are not supported")),
    radial_spline=_c("yes", "the default spline options"),
    radial_exact=_c("no", "`ValueError`", _src(_M, "device='hpu' supports radial='spline' with the default spline_tol only")),
    polar=_c("partial", "experimental `GaudiPolarModel` with a float64 PyTorch host readout. "
                        "Hardware qualification pending (#190)",
             _src("python/turbomace/gaudi/_polar.py", "class GaudiPolarModel:")),
    macefield=_c("no", "`NotImplementedError` at load: unsupported op kinds (#545)",
                 _src(_G, "the Gaudi backend cannot run this program yet")),
    maceles=_c("no", "`NotImplementedError` at load: unsupported op kinds (#544)",
               _src(_G, "the Gaudi backend cannot run this program yet")),
    sum_model=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")),
    fixed_charges=_c("no", "CPU and CUDA only",
                     _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")),
    dispersion=_c("yes", "D3(BJ) on the card; D4 and ATM on the host in fp64"),
    fourier_d3=_c("no", "`TypeError` at load: the card takes a `Dispersion` (D3(BJ), D4) only",
                  _src(_M, "dispersion must be a turbomace.Dispersion configuration or None")),
    embedding=_c("partial", "per-system features; a model with per-atom features raises `NotImplementedError` at "
                            "load (#431)", _src(_G, "per-atom embedding features (")),
    mixed_heads=_c("no", "`NotImplementedError` at load; `load(..., head=...)` chooses one (#549)",
                   _src(_G, "several heads in one program (a head per structure)")),
    blocks=_c("partial", "NonLinear (gate) blocks and ZBL; attention blocks raise `NotImplementedError` at load"),
    num_threads=_c("gap", "`load(device='hpu', num_threads=...)` ignores it; host threads follow `OMP_NUM_THREADS`",
                   _src(_M, 'return GaudiModel(prog, card=int(device.split(":")[1]) if ":" in device else None, '
                            'dispersion=dispersion)')),
    resident=_c("n/a", "no torch device for the card: `compute_torch` takes CPU tensors"),
    prepare_graph=_c("yes", "host"),
    counts_only=_c("no", "no such method", ("probe", "gaudi_no_counts_only")),
    device_neighbors=_c("partial", "host lists; skin lists below 2^17 edges form their edge geometry on the card"),
    tiling=_c("partial", "only the R1 radial buffers are tiled (`r1_budget`), R0 beyond it; no receiver tiling"),
    checkpointing=_c("no", "no such option", ("probe", "gaudi_no_checkpointing")),
    graph_replay=_c("n/a", "a CUDA feature; launch plans replay recorded steps below 2^17 edges"),
    streams=_c("n/a", "no torch device for the card; `compute_torch` takes and returns CPU tensors, so each call is "
                      "synchronous"),
    memory=_c("partial", "`memory_report()` (named device buffers, not recipe workspaces or kernel binaries) and "
                         "`release_workspace()` (also drops launch plans; a call that runs out of device memory "
                         "releases it and repeats once); no `spline_mem_budget` (`load` refuses it); `compute` ignores "
                         "`max_atoms`, and the MD and relaxation drivers batch up to 2^17 atoms by default and back off "
                         "on out-of-memory"),
    ase=_c("yes", "skin lists, device geometry below 2^17 edges"),
    atom_virial=_c("no", "`compute` has no `atom_virial`; the ASE calculator does not list `stresses`",
                   _src(_G, "def compute(self, atoms_list, forces: bool = True, stress: bool = True, node_energy: bool = False,")),
    md_relax=_c("yes", "state on the host; `GaudiModel.md_nve`, `md_nvt` and `relax_fire` keep it on the card at any "
                       "list size, and batches (#168)"),
    pimd=_c("yes", "state on the host (CPU tensors); checked against the CPU engine on H2O, 4 beads"),
    vibrations=_c("yes"),
    vibrations_constraints=_c("no", "`ValueError`, as on the other backends",
                              _src("python/turbomace/_constrained_vibrations.py", "Vibrations supports")),
    torch_op=_c("yes", "CPU tensors"),
    other_gradients=_c("no", "`ValueError`: positions only", _src("python/turbomace/torch_op.py",
                                                                   "TurboMACE energy does not provide gradients with respect to")),
    higher_order=_c("no", "`RuntimeError`", _src("python/turbomace/torch_op.py", "supports only first-order derivatives")),
    training=_c("no", "not supported; `ValueError` unless the tensors are on the weights' device",
                _src("python/turbomace/training.py", "the weights are on")),
    embedding_frontends=_c("partial", "`compute`, `compute_graph` and `compute_torch` take `features`; `md_nve` "
                                      "raises `ValueError`; not checked through MD, relaxation or PIMD"),
    torchsim=_c("yes", "state on `device='cpu'`"),
    lammps=_c("no", "`device` takes cuda, hip, metal, cpu or auto",
              _src("lammps/pair_turbomace.cpp", "device must be cuda, hip, metal, cpu or auto")),
    lammps_inputs=_c("n/a", "no Gaudi device in LAMMPS"),
    lammps_timing=_c("n/a", "no Gaudi device in LAMMPS"),
    domains=_c("partial", "host-staged halo exchange (gloo), `pin_rank` per rank; fully periodic, no dispersion"),
    multigpu=_c("yes", "through `turbomace.gaudi.MultiHPU`: one worker process per card"),
)
for _f in FEATURES:
    _f["cells"].setdefault("gaudi", _GAUDI.get(_f["id"]))


def feature(fid):
    """The row with id ``fid``."""
    for f in FEATURES:
        if f["id"] == fid:
            return f
    raise KeyError(fid)


def validate():
    """Structural checks of the table; returns the list of problems (empty when sound)."""
    problems = []
    ids = [f["id"] for f in FEATURES]
    if len(set(ids)) != len(ids):
        problems.append("duplicate feature ids")
    groups = {g for g, _ in GROUPS}
    for f in FEATURES:
        if f["group"] not in groups:
            problems.append(f"{f['id']}: unknown group {f['group']!r}")
        if set(f["cells"]) != set(BACKENDS):
            problems.append(f"{f['id']}: cells must cover exactly {BACKENDS}")
            continue
        for b, c in f["cells"].items():
            where = f"{f['id']}/{b}"
            if c["status"] not in STATUSES:
                problems.append(f"{where}: unknown status {c['status']!r}")
            g = c["guard"]
            if c["status"] in ("no", "gap") and g is None:
                problems.append(f"{where}: a '{c['status']}' cell needs a guard")
            if g is not None and g[0] not in ("probe", "source"):
                problems.append(f"{where}: unknown guard kind {g[0]!r}")
    return problems


def version_line() -> str:
    """The line naming the release the tables describe; the page then has to be regenerated at every version bump."""
    from . import __version__

    return f"These tables describe TurboMACE {__version__}, generated by `python -m turbomace._capabilities`."


def render_markdown(*, heading_level: int = 2) -> str:
    """The tables of ``docs/reference/capabilities.md``: the version line, then one table per group, one row per
    feature."""
    marks = "#" * heading_level
    head = "| Feature | " + " | ".join(BACKEND_TITLES[b] for b in BACKENDS) + " |"
    rule = "| --- |" + " --- |" * len(BACKENDS)
    out = [version_line(), ""]
    for gid, title in GROUPS:
        out += [f"{marks} {title}", "", head, rule]
        for f in FEATURES:
            if f["group"] != gid:
                continue
            cells = []
            for b in BACKENDS:
                c = f["cells"][b]
                cells.append(f"**{c['status']}**" + (f": {c['note']}" if c["note"] else ""))
            out.append(f"| {f['label']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    print(render_markdown(), end="")

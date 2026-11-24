"""The capability matrix: which feature works on which backend (#391, #205, #23).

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
_HIP_SIM = _src(_SIM, "HIP MD/relaxation drivers are not implemented")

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
    dict(id="radial_spline", group="model", label="Splined radial functions", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes"), metal=_c("yes"))),
    dict(id="radial_exact", group="model", label="Exact radial MLP", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes"),
        metal=_c("yes", "also the fallback, with a warning, when the spline tables exceed `spline_mem_budget`"))),
    dict(id="polar", group="model", label="Polar models (long-range electrostatics)", cells=dict(
        cpu=_c("yes", "also a molecule in a box (`mixed_periodic`, `molecule_in_box`, #511)"),
        cuda=_c("yes", "tiled up to the long-range stage; a molecule in a box raises `ValueError`"),
        hip=_c("no", "not in the HIP build; loading a polar model raises `ValueError` naming the first polar op (#355)",
               _src("build_tools/hip_transpile.py", "polar (long-range) models are not supported by the HIP backend")),
        metal=_c("yes", "the six polar ops run on the host in fp64, synchronising the GPU before each"))),
    dict(id="sum_model", group="model", label="Sum of independent potentials (compute, MD, relaxation)", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "single device"),
        hip=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")),
        metal=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")))),
    dict(id="fixed_charges", group="model", label="Fixed-charge Ewald, PME and DSF potentials", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "single device"),
        hip=_c("no", "CPU and CUDA only", _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")),
        metal=_c("no", "CPU and CUDA only", _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")))),
    dict(id="dispersion", group="model", label="D3(BJ) / D4 dispersion", cells=dict(
        cpu=_c("yes", "host, fp64"), cuda=_c("yes", "on the GPU"),
        hip=_c("partial", "host fp64 correction on host-array and CPU-tensor calls; resident tensors raise",
               _src("python/turbomace/_hip_torch.py", "HIP resident dispersion is not implemented")),
        metal=_c("yes", "host fp64 correction, also for `mps` tensors"))),
    dict(id="export_limits", group="model",
         label="Models outside the exporter's set: harmonics above l = 6, classes other than MACE, ScaleShiftMACE and "
               "PolarMACE, polar multipoles above l = 1, splined GTO integrals", cells={
             b: _c("no", "the exporter raises", _src("python/turbomace/export/polar.py",
                                                    "splined GTO radial integrals are not supported"))
             for b in BACKENDS}),
    dict(id="embedding", group="model", label="Joint embeddings (charge, spin)", cells=dict(
        cpu=_c("yes", "per-atom features from `atoms.arrays` (#431)"),
        cuda=_c("yes", "per-atom features from `atoms.arrays` (#431), not with `domains=`"),
        hip=_c("yes"), metal=_c("yes", "per-atom rows"))),
    dict(id="mixed_heads", group="model", label="Mixed heads in one batch (a head per structure)", cells=dict(
        cpu=_c("yes", "programs exported with `heads=`; the head from `atoms.info['head']`, torch-sim's `state.system_extras['head']` "
                      "(#516)"),
        **{b: _c("no", "`NotImplementedError` on loading a program with several heads; export one head per file",
                 _src(_M, "a program with several heads (a head per structure, #516) runs on the CPU only"))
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
        hip=_c("partial", "ROCm PyTorch and a rebuilt extension; no dispersion"),
        metal=_c("yes", "`mps` tensors in fp32"))),
    dict(id="prepare_graph", group="engine", label="`prepare_graph` (engine-owned graph)", cells=dict(
        cpu=_c("yes", "host"), cuda=_c("yes"), hip=_c("partial", "resident tensors, rebuilt extension"),
        metal=_c("yes", "host sort; the GPU search builds it without edge arrays"))),
    dict(id="counts_only", group="engine", label="Counts-only graphs (`prepare_graph_counts`, `set_cell_list`)", cells=dict(
        cpu=_c("no", "`ValueError`", ("probe", "counts_only_rejected")),
        cuda=_c("yes", "for fully tiled plans that regenerate edges"),
        hip=_c("no", "`NotImplementedError`", _src(_M, "HIP counts-only graphs are not implemented")),
        metal=_c("no", "`NotImplementedError`: the engine is not tiled", ("probe", "counts_only_rejected")))),
    dict(id="device_neighbors", group="engine", label="Neighbour list and graph built on the device", cells=dict(
        cpu=_c("n/a", "host lists"),
        cuda=_c("yes", "`batched_neighbor_list`"),
        hip=_c("no", "host lists; `neighbor_backend='cuda'` raises",
               _src("python/turbomace/ase.py", "HIP models use host neighbour lists")),
        metal=_c("partial", "GPU cell-list search (`prepare_graph_search`) for the drivers; `compute(atoms)` "
                            "builds on the host"))),
    dict(id="tiling", group="engine", label="Receiver tiling and tile budgets", cells=dict(
        cpu=_c("no", "no such engine option", ("probe", "no_tiling_option")),
        cuda=_c("yes", "automatic"),
        hip=_c("partial", "explicit `tile_rows`; `auto_tile` rejects true",
               _src("cpp/src/hip/hip_host_engine.hpp", "automatic HIP tiling is not qualified")),
        metal=_c("no", "no such engine option", ("probe", "no_tiling_option")))),
    dict(id="checkpointing", group="engine", label="Checkpointing (recompute layers in backward)", cells=dict(
        cpu=_c("no", "no such engine option", ("probe", "no_checkpointing_option")),
        cuda=_c("yes"), hip=_c("yes", "opt-in"),
        metal=_c("no", "no such engine option", ("probe", "no_checkpointing_option")))),
    dict(id="graph_replay", group="engine", label="CUDA-graph replay", cells=dict(
        cpu=_c("n/a", "a CUDA feature"),
        cuda=_c("yes", "small systems, `TM_GRAPH`"),
        hip=_c("no", "eager execution", _src("cpp/src/cuda/cuda_engine.cu", "TM_GRAPH=1 forces it on")),
        metal=_c("no", "not implemented", _src("cpp/src/cuda/cuda_engine.cu", "TM_GRAPH=1 forces it on")))),
    # ---- frontends and workflows
    dict(id="ase", group="frontends", label="ASE calculator, `compute(atoms)`", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "host neighbour lists"), metal=_c("yes"))),
    dict(id="md_relax", group="frontends", label="Batched MD and relaxation", cells=dict(
        cpu=_c("yes"), cuda=_c("yes", "state on the GPU"),
        hip=_c("no", "`NotImplementedError`; use the ASE calculator", _HIP_SIM),
        metal=_c("yes", "float32 `mps` state from 1024 atoms per call (MD), 6144 (relaxation) and 192 (BFGS); float64 host state below that, for polar models and for the components without an `mps` path (`TM_METAL_STATE`)"))),
    dict(id="pimd", group="frontends", label="Path-integral MD", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"),
        hip=_c("no", "`NotImplementedError`: not qualified on AMD (#269)",
               _src("python/turbomace/pimd/forces.py", "path-integral runs do not support HIP models yet")),
        metal=_c("yes", "state on the host; polar models rejected on every backend"))),
    dict(id="vibrations", group="frontends", label="Vibrations and phonons", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "host-batched forces"), metal=_c("yes"))),
    dict(id="vibrations_constraints", group="frontends",
         label="Vibrations with constraints other than FixAtoms, FixCartesian, FixedPlane and FixedLine; constrained "
               "Phonons", cells={
             b: _c("no", "`ValueError`: a partial constraint keeps an atom's free directions (#431), others have no "
                         "per-atom free directions; phonons are the periodic crystal's modes with every atom free",
                   _src("python/turbomace/_constrained_vibrations.py", "Vibrations supports"))
             for b in BACKENDS}),
    dict(id="torch_op", group="frontends", label="Autograd op `torch_op.energy` (first derivatives)", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"), hip=_c("yes", "resident ROCm tensors"),
        metal=_c("yes", "`mps` tensors in fp32"))),
    dict(id="higher_order", group="frontends", label="Second derivatives (`create_graph=True`, Hessians)", cells=dict(
        cpu=_c("no", "`RuntimeError`", ("probe", "create_graph_rejected")),
        cuda=_c("no", "`RuntimeError`", _src("python/turbomace/torch_op.py", "supports only first-order derivatives")),
        hip=_c("no", "`RuntimeError`", _src("python/turbomace/torch_op.py", "supports only first-order derivatives")),
        metal=_c("no", "`RuntimeError`", ("probe", "create_graph_rejected")))),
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
             hip=_c("yes", "`torch_op.energy`; HIP has no MD or relaxation drivers"),
             metal=_c("yes"))),
    dict(id="torchsim", group="frontends", label="torch-sim model", cells=dict(
        cpu=_c("yes"), cuda=_c("yes"),
        hip=_c("no", "`NotImplementedError`", _src("python/turbomace/torchsim.py",
                                                    "the HIP backend does not support TorchSimModel yet")),
        metal=_c("yes", "`mps` tensors in fp32; the neighbour list is built on the host"))),
    dict(id="lammps", group="frontends", label="LAMMPS `pair_style turbomace`", cells=dict(
        cpu=_c("yes", "polar models need CUDA"),
        cuda=_c("yes", "also KOKKOS; polar models with `pair_style turbomace` in a box periodic in all three "
                       "directions, with `charge` and `spin` keywords and no field (#429)"),
        hip=_c("no", "`device` takes cuda, metal, cpu or auto",
               _src("lammps/pair_turbomace.cpp", "device must be cuda, metal, cpu or auto")),
        metal=_c("partial", "one MPI rank, fp32; polar models need CUDA"))),
    dict(id="lammps_inputs", group="frontends",
         label="LAMMPS with per-atom virials, dispersion or per-atom input features", cells=dict(
             cpu=_c("partial", "per-atom virials (`compute stress/atom`) work; per-atom input features raise (fix a "
                               "charge and spin at export); D3 through LAMMPS's own pair style; no D4, whose EEQ "
                               "charges are a global solve (#429)",
                    _src("lammps/pair_turbomace.cpp", "needs per-atom input features, which LAMMPS does not provide")),
             cuda=_c("partial", "as on the CPU; `pair_style turbomace/kk` raises for per-atom virials",
                     _src("lammps/pair_turbomace_kokkos.cpp", "does not compute per-atom virials")),
             hip=_c("n/a", "no HIP device in LAMMPS"),
             metal=_c("no", "per-atom virials and per-atom features raise; no D4 (#429); fix a charge and spin at "
                            "export",
                      _src("cpp/bindings/lammps_api.cpp", "per-atom virials are not available on the Metal engine")))),
    # ---- several devices
    dict(id="domains", group="scale", label="Domain decomposition (`domains=`)", cells=dict(
        cpu=_c("no", "`ValueError`: needs CUDA", ("probe", "domains_need_cuda")),
        cuda=_c("yes", "fully periodic structures"),
        hip=_c("no", "`NotImplementedError`", _src("python/turbomace/domain_decomposition/driver.py",
                                                    "HIP domain decomposition and halo exchange are not implemented")),
        metal=_c("no", "`ValueError`: needs CUDA", ("probe", "domains_need_cuda")))),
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
    radial_spline=_c("yes", "the default spline options"),
    radial_exact=_c("no", "`ValueError`", _src(_M, "device='hpu' supports radial='spline' with the default spline_tol only")),
    polar=_c("no", "`NotImplementedError` at load: unsupported op kinds (#190)",
             _src(_G, "the Gaudi backend cannot run this program yet")),
    sum_model=_c("no", "CPU and CUDA only", _src("python/turbomace/composition.py", "SumModel supports CPU and CUDA")),
    fixed_charges=_c("no", "CPU and CUDA only",
                     _src("python/turbomace/electrostatics.py", "Electrostatics supports CPU and CUDA")),
    dispersion=_c("yes", "D3(BJ) on the card; D4 and ATM on the host in fp64"),
    embedding=_c("partial", "per-system features; a model with per-atom features raises `NotImplementedError` at "
                            "load (#431)", _src(_G, "per-atom embedding features (")),
    mixed_heads=_c("no", "`NotImplementedError` at load; export one head per file",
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
    ase=_c("yes", "skin lists, device geometry below 2^17 edges"),
    md_relax=_c("yes", "state on the host; `GaudiModel.md_nve` keeps NVE on the card"),
    pimd=_c("yes", "state on the host (CPU tensors); checked against the CPU engine on H2O, 4 beads"),
    vibrations=_c("yes"),
    torch_op=_c("yes", "CPU tensors"),
    higher_order=_c("no", "`RuntimeError`", _src("python/turbomace/torch_op.py", "supports only first-order derivatives")),
    embedding_frontends=_c("partial", "`compute`, `compute_graph` and `compute_torch` take `features`; `md_nve` "
                                      "raises `ValueError`; not checked through MD, relaxation or PIMD"),
    torchsim=_c("yes", "state on `device='cpu'`"),
    lammps=_c("no", "`device` takes cuda, metal, cpu or auto",
              _src("lammps/pair_turbomace.cpp", "device must be cuda, metal, cpu or auto")),
    lammps_inputs=_c("n/a", "no Gaudi device in LAMMPS"),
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


def render_markdown(*, heading_level: int = 2) -> str:
    """The tables of ``docs/reference/capabilities.md``: one per group, one row per feature."""
    marks = "#" * heading_level
    head = "| Feature | " + " | ".join(BACKEND_TITLES[b] for b in BACKENDS) + " |"
    rule = "| --- |" + " --- |" * len(BACKENDS)
    out = []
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

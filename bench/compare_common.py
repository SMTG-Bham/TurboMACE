"""Shared pieces of the comparison benchmarks (``compare_serial`` and ``compare_batched``).

These compare TurboMACE with other MACE implementations on the same weights and the same structures:
mace-torch (the reference), symmetrix-xl and mace-torch / TurboMACE through torch-sim. Unlike
``bench.suite`` they are not a regression gate: they time ASE calculators and torch-sim models the way
a user would call them, and report speedups over serial mace-torch.

Tool specifications are ``name[:device[:precision]]`` with ``device`` in ``cpu``/``gpu`` (``gpu`` is CUDA
if available, else the Apple GPU) and ``precision`` in ``fp64``/``fp32``. The Apple GPU only supports fp32.
"""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_VARIANTS = {"small": "residual", "medium": "wide", "large": "very_wide"}


# ------------------------------------------------------------------ models and structures
def load_mace_model(spec: str):
    """Return a float64 mace-torch model in eval mode.

    ``spec`` is the path of a pickled mace-torch model (trusted local file) or ``synthetic:<size>`` with
    size ``small`` (16 channels), ``medium`` (32) or ``large`` (128 channels, l_max 3): seeded random
    weights, no download needed.
    """
    import torch

    if spec.startswith("synthetic"):
        size = spec.split(":", 1)[1] if ":" in spec else "large"
        if size not in SYNTHETIC_VARIANTS:
            raise ValueError(f"synthetic size must be one of {sorted(SYNTHETIC_VARIANTS)}")
        from bench.suite import _model

        _, model, _ = _model({"model": {"kind": "synthetic", "variant": SYNTHETIC_VARIANTS[size], "seed": 0}})
        return model.double().eval()
    model = torch.load(spec, map_location="cpu", weights_only=False)
    return model.double().eval()


def model_elements(model):
    return [int(z) for z in model.atomic_numbers]


def make_structures(n_atoms: int, count: int, atomic_numbers, seed: int = 1, rattle: float = 0.05):
    """Rattled diamond cells shared with the regression suite."""
    from turbomace._testing import bulk_structures

    return bulk_structures(n_atoms, count, atomic_numbers, seed=seed, rattle=rattle)

def warmup_structures(structures):
    """Select small members of the measured set covering all its elements for engine preparation."""
    seen = set()
    selected = []
    for atoms in sorted(structures, key=len):
        elements = set(atoms.numbers)
        if elements - seen:
            selected.append(atoms)
            seen.update(elements)
    return selected


def warmup_torchsim(model, structures):
    """Build this adapter's spline tables and finish its first forward pass before starting the clock."""
    import torch
    from torch_sim.io import atoms_to_state

    model(atoms_to_state(warmup_structures(structures), device=model.device, dtype=model.dtype))
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


def warmup_ase(calculator, structures):
    """Prepare the measured calculator and clear cached properties before timing the first structure."""
    for atoms in warmup_structures(structures):
        calculator.get_forces(atoms)
    calculator.reset()


# ------------------------------------------------------------------ devices and tool specs
def gpu_kind():
    """'cuda', 'mps' or None."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return None


def parse_tool(token: str, default_device: str, default_precision):
    name, *rest = token.split(":")
    device = rest[0] if rest and rest[0] else default_device
    precision = rest[1] if len(rest) > 1 and rest[1] else default_precision
    if device not in ("cpu", "gpu"):
        raise ValueError(f"{token}: device must be cpu or gpu")
    kind = gpu_kind() if device == "gpu" else None
    if device == "gpu" and kind is None:
        raise RuntimeError(f"{token}: no GPU available")
    precision = precision or ("fp32" if kind == "mps" else "fp64")
    if precision not in ("fp64", "fp32"):
        raise ValueError(f"{token}: precision must be fp64 or fp32")
    if kind == "mps" and precision != "fp32":
        raise RuntimeError(f"{token}: the Apple GPU supports fp32 only")
    return {"name": name, "device": device, "kind": kind or "cpu", "precision": precision,
            "label": f"{name}:{device}:{precision}"}


def torch_device_name(spec):
    return {"cpu": "cpu", "cuda": "cuda", "mps": "mps"}[spec["kind"]]


def turbomace_device_name(spec):
    return {"cpu": "cpu", "cuda": "cuda", "mps": "metal"}[spec["kind"]]


# ------------------------------------------------------------------ calculators
def check_mace_device(spec):
    if spec["kind"] == "mps":
        raise RuntimeError("mace-torch cannot run on the Apple GPU (its model casts energies to float64): "
                           "use the cpu device for mace tools")


def mace_calculator(model, spec):
    from mace.calculators import MACECalculator

    check_mace_device(spec)

    m = copy.deepcopy(model)
    m = m.float() if spec["precision"] == "fp32" else m.double()
    return MACECalculator(models=m, device=torch_device_name(spec),
                          default_dtype="float32" if spec["precision"] == "fp32" else "float64")


def turbomace_model(model, spec, spline_tol: float = 1e-7):
    import turbomace
    from turbomace.export.mace_export import export_model

    return turbomace.load(export_model(model), device=turbomace_device_name(spec),
                          precision=spec["precision"], spline_tol=spline_tol)


def turbomace_calculator(model, spec):
    from turbomace.ase import TurboMACECalculator

    return TurboMACECalculator(turbomace_model(model, spec))


def symmetrix_json(model, atomic_numbers, cache_dir=None):
    """Extract (and cache) the symmetrix JSON model for the given elements."""
    import importlib.metadata as md
    import torch
    from bench.suite import _file_hash

    cache_dir = Path(cache_dir or tempfile.gettempdir()).resolve() / "turbomace-compare-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    exe = Path(sys.executable).parent / "symmetrix_extract_mace"
    exe = str(exe) if exe.exists() else shutil.which("symmetrix_extract_mace")
    if exe is None:
        raise RuntimeError("symmetrix_extract_mace not found: install symmetrix with its [mace] extra")
    elements = sorted(map(int, atomic_numbers))
    versions = {}
    for name in ("symmetrix-xl", "symmetrix", "mace-torch", "torch"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        path = Path(tmp) / "model.model"
        torch.save(model, path)
        # Key the exact extractor inputs, including buffers and non-tensor model settings.
        key = dict(checkpoint=_file_hash(path), atomic_numbers=elements,
                   extractor=_file_hash(exe), versions=versions)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        target = cache_dir / f"{digest}.json"
        if target.is_file():
            return target
        subprocess.run([exe, "--model", str(path), "--atomic-numbers", *map(str, elements)],
                       cwd=tmp, check=True, capture_output=True, text=True)
        produced = list(Path(tmp).glob("*.json"))
        if len(produced) != 1:
            raise RuntimeError(f"symmetrix_extract_mace produced {len(produced)} JSON files, expected one")
        produced[0].replace(target)
    return target


def prepare_symmetrix_env():
    """symmetrix compiles its fast kernels at run time with ``$CXX``; Apple clang cannot compile them, so
    use a Homebrew g++ when none is configured. Kokkos wants thread pinning."""
    if "CXX" not in os.environ:
        candidates = sorted(glob.glob("/opt/homebrew/bin/g++-*") + glob.glob("/usr/local/bin/g++-*"))
        if candidates:
            os.environ["CXX"] = candidates[-1]
    os.environ.setdefault("OMP_PROC_BIND", "spread")
    os.environ.setdefault("OMP_PLACES", "threads")


def symmetrix_calculator(model, spec, atomic_numbers):
    """symmetrix or Symmetrix-XL (both import as ``symmetrix``). ``TM_SYMMETRIX_KW`` (JSON) adds keyword arguments,
    e.g. ``{"execution_profile": "speed"}`` for Symmetrix-XL."""
    prepare_symmetrix_env()
    from symmetrix import Symmetrix

    path = str(symmetrix_json(model, atomic_numbers))
    dtype = "float32" if spec["precision"] == "fp32" else "float64"
    kw = json.loads(os.environ.get("TM_SYMMETRIX_KW") or "{}")
    if spec["kind"] == "mps":
        # Symmetrix-XL built from source on Apple silicon has an fp32 Metal backend; symmetrix has none
        try:
            return Symmetrix(path, dtype=dtype, metal=True, **kw)
        except TypeError as err:
            raise RuntimeError("this symmetrix has no Metal backend (Symmetrix-XL built on macOS has one)") from err
    try:
        return Symmetrix(path, dtype=dtype, use_kokkos=True, **kw)
    except RuntimeError as err:
        # symmetrix >= 0.3 sends foundation models (e.g. MACE-MP-0) to its experimental calculator
        if "symmetrix.experimental" not in str(err):
            raise
    from symmetrix.experimental import MACEFoundation

    return MACEFoundation(path, device="cuda" if spec["kind"] == "cuda" else "cpu", dtype=dtype)


# ------------------------------------------------------------------ timing
def evaluate(atoms, calc):
    """Energy, forces and stress of an unperturbed copy (stress zero for non-periodic cells)."""
    import numpy as np

    at = atoms.copy()
    at.calc = calc
    e = float(at.get_potential_energy())
    f = np.array(at.get_forces())
    s = np.array(at.get_stress()) if at.pbc.all() else np.zeros(6)
    return e, f, s


def time_calculator(atoms, calc, steps: int, warmup: int, jitter: float = 0.002, seed: int = 0):
    """Wall time of energy + forces + stress after small random displacements (so every step is a new
    configuration, as in molecular dynamics; the displacements are drawn before the clock starts). Returns per-step
    seconds."""
    import numpy as np

    at = atoms.copy()
    at.calc = calc
    rng = np.random.default_rng(seed)

    def perturb():
        at.positions += jitter * rng.normal(size=at.positions.shape)

    def step():
        at.get_potential_energy()
        at.get_forces()
        if at.pbc.all():
            at.get_stress()

    for _ in range(warmup):
        perturb()
        step()
    times = []
    for _ in range(steps):
        perturb()  # drawn outside the timed step (#108: 4 ms of the 210 ms call at 102k atoms)
        t0 = time.perf_counter()
        step()
        times.append(time.perf_counter() - t0)
    return times


def summarize(times):
    return {"median_s": statistics.median(times), "min_s": min(times), "samples": len(times),
            "p25_s": sorted(times)[len(times) // 4]}


def agreement(ref, other, n_atoms):
    import numpy as np

    return {"max_abs_energy_per_atom": abs(ref[0] - other[0]) / n_atoms,
            "max_abs_force": float(np.max(np.abs(ref[1] - other[1]))),
            "max_abs_stress": float(np.max(np.abs(ref[2] - other[2])))}


def environment():
    import torch

    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "cpu_count": os.cpu_count(),
            "gpu": gpu_kind(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    try:
        import turbomace
        import turbomace._core as core

        info["turbomace_threads"] = core.num_threads()
        info["turbomace_cuda"] = bool(core.has_cuda)
        info["turbomace_metal"] = bool(getattr(core, "has_metal", False))
        info["turbomace_version"] = getattr(turbomace, "__version__", None)
    except Exception:  # pragma: no cover - environment dependent
        pass
    for name in ("mace-torch", "symmetrix-xl", "symmetrix", "torch-sim-atomistic"):
        try:
            import importlib.metadata as md

            info[name] = md.version(name)
        except Exception:
            pass
    return info


def table(rows, columns):
    """Fixed-width text table from a list of dicts."""
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)),
             "  ".join("-" * w for w in widths)]
    for r in rows:
        lines.append("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(columns, widths)))
    return "\n".join(lines)


def pivot(rows, row_label, col_label, value, row_header="", empty="-"):
    """Text table with one row per ``row_label(r)``, one column per ``col_label(r)`` and ``value(r)`` cells."""
    row_order, col_order, cells = [], [], {}
    for r in rows:
        rl, cl = row_label(r), col_label(r)
        if rl not in row_order:
            row_order.append(rl)
        if cl not in col_order:
            col_order.append(cl)
        cells[(rl, cl)] = value(r)
    table_rows = [{row_header: rl, **{cl: cells.get((rl, cl), empty) for cl in col_order}} for rl in row_order]
    return table(table_rows, [row_header] + col_order)


def maybe_plot(path, rows, x, series, y, ylabel, title, logy=True):
    """Line plot of ``y(r)`` against ``x(r)`` per ``series(r)``; skipped when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = []
    for r in rows:
        if series(r) not in names:
            names.append(series(r))
    for name in names:
        pts = sorted((x(r), y(r)) for r in rows if series(r) == name and y(r) is not None)
        if pts:
            ax.plot([a for a, _ in pts], [b for _, b in pts], marker="o", label=name)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("atoms per cell" if "atoms" in title else "x")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("wrote", path)
    return path


def public_args(args):
    """The run arguments with absolute paths reduced to file names, so result files can be archived and
    published without the machine's directory layout."""
    import os

    return {k: os.path.basename(v) if isinstance(v, str) and os.path.isabs(v) else v for k, v in args.items()}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload.get("args"), dict):
        payload = {**payload, "args": public_args(payload["args"])}
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path

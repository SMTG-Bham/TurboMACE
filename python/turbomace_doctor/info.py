"""What can be learned about an installation without importing the ``turbomace`` extension modules.

Everything here uses the standard library only: it finds the installed package with ``importlib.util.find_spec``
(which does not import it), reads the build provenance that CMake compiled into each extension file as a marker
string, and asks the system tools (``git``, ``nvidia-smi``) for the rest. A stale or broken environment, where
``import turbomace`` fails, can therefore still be identified.
"""

from __future__ import annotations

import glob
import importlib.metadata
import importlib.util
import json
import mmap
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

BEGIN = b"TURBOMACE_BUILD_INFO_BEGIN"
END = b"TURBOMACE_BUILD_INFO_END"
_BLOB = re.compile(re.escape(BEGIN) + rb"(\{.*?\})" + re.escape(END), re.S)


def package_dirs() -> List[str]:
    """Every directory of the installed ``turbomace`` package, found without importing it (empty: not installed).

    A wheel install has one. An editable install has two: the source tree (``<root>/python/turbomace``) and the
    directory of the compiled files. scikit-build-core's editable finder keeps them in a set, so their order changes
    with ``PYTHONHASHSEED``; they are returned sorted."""
    try:
        spec = importlib.util.find_spec("turbomace")
    except (ImportError, ValueError):
        return []
    if spec is None or not spec.submodule_search_locations:
        return []
    return sorted(dict.fromkeys(str(d) for d in spec.submodule_search_locations))


def package_dir() -> Optional[str]:
    """The package directory that holds the compiled extension (``_core``), else the first of
    :func:`package_dirs` (None: not installed)."""
    dirs = package_dirs()
    for d in dirs:
        if any(glob.glob(os.path.join(d, pat)) for pat in ("_core*.so", "_core*.pyd", "_core*.dylib")):
            return d
    return dirs[0] if dirs else None


def read_build_info(path: str) -> Optional[Dict[str, Any]]:
    """The provenance compiled into an extension file (commit, dirty flag, build options), or None if the file has
    none (an older build) or cannot be read."""
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            hit = _BLOB.search(m)
            if not hit:
                return None
            return json.loads(hit.group(1).decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None


def extension_files(pkg: str) -> List[Dict[str, Any]]:
    """The compiled files of the package: the extension modules, the LAMMPS library (and its ISA variants) and
    the NVRTC helper, each with its size and provenance."""
    out = []
    patterns = ["_core*.so", "_core*.pyd", "_core*.dylib", "_hip*.so", "libturbomace_lammps.*",
                "libturbomace_lammps_v*.so", "libturbomace_lammps_hip.so", "turbomace-nvrtc-helper"]
    seen = set()
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(pkg, pat))):
            if p in seen:
                continue
            seen.add(p)
            entry: Dict[str, Any] = {"file": os.path.basename(p), "bytes": os.path.getsize(p)}
            if os.path.basename(p).startswith(("_core", "_hip", "libturbomace_lammps")):
                entry["build"] = read_build_info(p)
            out.append(entry)
    return out


def source_version(pkg: str) -> Optional[str]:
    """``__version__`` of the package's ``__init__.py``, read as text."""
    try:
        with open(os.path.join(pkg, "__init__.py"), encoding="utf-8") as f:
            hit = re.search(r'^__version__\s*=\s*"([^"]+)"', f.read(), re.M)
        return hit.group(1) if hit else None
    except OSError:
        return None


def _git(root: str, *args: str) -> Optional[str]:
    git = shutil.which("git")
    if not git:
        return None
    try:
        r = subprocess.run([git, "-c", "safe.directory=*", "-C", root, *args], capture_output=True, text=True,
                           timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def source_tree(pkg: str) -> Optional[Dict[str, Any]]:
    """The git state of the source tree an editable install runs from (``<root>/python/turbomace``), else None."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(pkg)))
    if os.path.basename(os.path.dirname(os.path.abspath(pkg))) != "python" or not os.path.exists(os.path.join(root, ".git")):
        return None
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        return {"root": root, "commit": None, "dirty": None}
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {"root": root, "commit": head, "dirty": None if status is None else bool(status)}


def distribution() -> Dict[str, Any]:
    """The pip distribution record of turbomace: version and whether it is an editable (development) install."""
    try:
        dist = importlib.metadata.distribution("turbomace")
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False}
    info: Dict[str, Any] = {"installed": True, "version": dist.version}
    try:
        text = dist.read_text("direct_url.json")
        if text:
            d = json.loads(text)
            info["editable"] = bool(d.get("dir_info", {}).get("editable"))
            info["origin"] = d.get("url")
    except (ValueError, OSError):
        pass
    return info


def python_packages(names=("numpy", "torch", "ase", "mace-torch", "safetensors", "vesin", "torch-sim-atomistic")) -> Dict[str, Optional[str]]:
    """Versions of the packages TurboMACE can use, from their metadata (nothing is imported)."""
    out: Dict[str, Optional[str]] = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def cpu() -> Dict[str, Any]:
    """The CPU model and the instruction-set levels it supports (x86-64 flags from /proc/cpuinfo)."""
    info: Dict[str, Any] = {"machine": platform.machine(), "cores": os.cpu_count()}
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            flags, model = set(), None
            for line in f:
                if line.startswith("model name") and model is None:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and not flags:
                    flags = set(line.split(":", 1)[1].split())
        if model:
            info["model"] = model
        if flags:
            v3 = {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}
            v4 = v3 | {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
            info["x86_64_v3"] = v3 <= flags
            info["x86_64_v4"] = v4 <= flags
    except OSError:
        if sys.platform == "darwin":
            info["model"] = platform.processor() or "Apple silicon"
    return info


def gpus() -> Dict[str, Any]:
    """The NVIDIA GPUs and the driver, from ``nvidia-smi`` (an empty list without it)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"nvidia_smi": None, "devices": []}
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as e:
        return {"nvidia_smi": exe, "devices": [], "error": str(e)}
    devices = []
    if r.returncode == 0:
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                devices.append({"name": parts[0], "driver": parts[1], "memory": parts[2],
                                "compute_capability": parts[3] if len(parts) > 3 else None})
    out: Dict[str, Any] = {"nvidia_smi": exe, "devices": devices}
    if r.returncode != 0:
        out["error"] = (r.stderr or r.stdout).strip()[:300]
    return out


def environment_variables() -> Dict[str, str]:
    """The variables that change how TurboMACE and its runtimes behave."""
    keep = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "XDG_CACHE_HOME",
            "LD_LIBRARY_PATH", "PYTHONPATH")
    return {k: v for k, v in os.environ.items() if k.startswith("TM_") or k in keep}


def provenance() -> Dict[str, Any]:
    """Version and provenance of the installation, without importing the extension (the content of
    ``turbomace version``)."""
    dirs = package_dirs()
    pkg = package_dir()
    out: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable,
                           "distribution": distribution(), "package_dir": pkg, "package_dirs": dirs}
    if pkg is None:
        out["installed"] = False
        return out
    out["installed"] = True
    # An editable install spreads the package over the source tree and a directory of compiled files, in either
    # order: read the version, the extensions and the git state from whichever directory has them.
    out["version"] = (next((v for v in map(source_version, dirs) if v), None)
                      or out["distribution"].get("version"))
    out["extensions"] = [e for d in dirs for e in extension_files(d)]
    out["source_tree"] = next((t for t in map(source_tree, dirs) if t), None)
    builds = [e["build"] for e in out["extensions"] if e.get("build")]
    out["build"] = builds[0] if builds else None
    out["warnings"] = consistency_warnings(out)
    return out


def consistency_warnings(prov: Dict[str, Any]) -> List[str]:
    """Signs of a stale or mixed installation: extension files built from different commits or versions, an
    extension older than the Python sources, an extension that carries no provenance."""
    warn: List[str] = []
    exts = prov.get("extensions", [])
    cores = [e for e in exts if e["file"].startswith(("_core", "_hip", "libturbomace_lammps"))]
    if not any(e["file"].startswith("_core") for e in exts):
        warn.append("no compiled extension module (_core) in the package: it is not built, or the files were removed")
    infos = [(e["file"], e.get("build")) for e in cores]
    missing = [f for f, b in infos if not b]
    if missing:
        warn.append("no build provenance in " + ", ".join(missing) + " (built before provenance was added, or stripped)")
    commits = {b.get("commit") for _, b in infos if b}
    if len(commits) > 1:
        warn.append("extension files were built from different commits: " + ", ".join(sorted(map(str, commits))))
    versions = {b.get("version") for _, b in infos if b}
    if prov.get("version") and versions and versions != {prov["version"]}:
        warn.append(f"package version {prov['version']} but the extension was built as {', '.join(sorted(map(str, versions)))}")
    tree = prov.get("source_tree")
    build = prov.get("build")
    if tree and tree.get("commit") and build and build.get("commit") not in (None, "unknown") \
            and build["commit"] != tree["commit"]:
        warn.append(f"the source tree is at {tree['commit'][:10]} but the extension was built from "
                    f"{build['commit'][:10]}: rebuild (pip install -e .) if C++ changed in between")
    return warn


def describe(prov: Dict[str, Any]) -> str:
    """The human-readable form of :func:`provenance`."""
    if not prov.get("installed"):
        return "turbomace is not installed in this environment (python " + prov["python"] + ")"
    b = prov.get("build") or {}
    commit = b.get("commit", "unknown")
    dirty = {"true": ", with uncommitted changes", "false": ", clean"}.get(str(b.get("dirty")), "")
    lines = [f"turbomace {prov.get('version')} (commit {commit[:12] if commit else 'unknown'}{dirty})"]
    if b:
        opts = []
        if b.get("cuda"):
            opts.append("CUDA " + (b.get("cuda_toolkit") or "") + (f" sm {b['cuda_architectures']}" if b.get("cuda_architectures") else ""))
        if b.get("metal"):
            opts.append("Metal")
        if b.get("hip"):
            opts.append(" ".join(["HIP", *(b[k] for k in ("hip_version", "hip_compiler", "hip_architectures")
                                           if b.get(k))]))
        opts.append("OpenMP" if b.get("openmp") else "no OpenMP")
        opts.append("dispersion" if b.get("dispersion") else "no dispersion")
        if b.get("isa_variants"):
            opts.append("CPU modules base+" + "+".join(b["isa_variants"]))
        if b.get("native"):
            opts.append("-march=native")
        lines.append(f"  built with {b.get('compiler', '?')} ({b.get('build_type', '?')}): " + ", ".join(opts))
        if b.get("blas"):
            lines.append("  BLAS at build: " + b["blas"])
    else:
        lines.append("  no build provenance in the extension files")
    lines.append(f"  package: {prov['package_dir']}")
    dist = prov.get("distribution", {})
    if dist.get("installed"):
        lines.append(f"  pip: turbomace {dist.get('version')}" + (" (editable)" if dist.get("editable") else ""))
    for e in prov.get("extensions", []):
        lines.append(f"  {e['file']}: {e['bytes'] / 1e6:.1f} MB")
    for w in prov.get("warnings", []):
        lines.append("  WARNING: " + w)
    return "\n".join(lines)

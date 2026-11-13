"""Bind one completed CMake build's settings to the installed native extension.

Call immediately after installing from --build-dir. This is provenance supplied
by the build workflow, not an attempt to infer flags from a compiled binary.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cache(cache_path):
    """Keep backend compiler/dependency settings without importing any backend."""
    cache = {}
    prefixes = ("TURBOMACE_", "CMAKE_CXX_", "CMAKE_CUDA_", "CMAKE_HIP_", "CMAKE_SHARED_LINKER_FLAGS",
                "CMAKE_MODULE_LINKER_FLAGS", "CMAKE_EXE_LINKER_FLAGS", "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
                "BLAS_", "BLA_", "OpenMP_", "CUDA_", "CUDAToolkit_", "HIP_", "ROCM_", "hip_",
                "hipblas_", "hipcub_", "rocblas_", "AMDDeviceLibs_")
    for line in cache_path.read_text().splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        typed_key, value = line.split("=", 1)
        key, kind = typed_key.split(":", 1)
        if kind == "INTERNAL" or key.endswith("-ADVANCED"):
            continue
        if key.startswith(prefixes) or key in {"CMAKE_BUILD_TYPE", "CMAKE_GENERATOR", "CMAKE_MAKE_PROGRAM"}:
            cache[key] = value
    return cache


def hip_library_hashes(extension):
    """Record the AMD runtime/BLAS libraries resolved for this installed extension."""
    result = subprocess.run(["ldd", str(extension)], capture_output=True, text=True, timeout=15, check=True)
    libraries = {}
    for line in result.stdout.splitlines():
        if not re.match(r"\s*lib(?:amdhip64|hipblas|rocblas|hsa-runtime64)[^\s]*\s+=>", line):
            continue
        resolved = line.split("=>", 1)[1].strip().split(" (", 1)[0]
        path = Path(resolved)
        if not path.is_file():
            raise RuntimeError(f"unresolved HIP runtime/BLAS dependency: {line.strip()}")
        libraries[str(path.resolve())] = file_hash(path)
    if not libraries:
        raise RuntimeError("no HIP runtime/BLAS libraries resolved for the installed HIP extension")
    return libraries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    cache_path = args.build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        parser.error(f"CMake cache missing: {cache_path}")
    import turbomace._core as core

    cache = read_cache(cache_path)
    versions = {}
    for key in ("CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_HOST_COMPILER", "CMAKE_HIP_COMPILER"):
        compiler = cache.get(key)
        if compiler and Path(compiler).is_file():
            result = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=15, check=True)
            versions[key] = result.stdout.strip()
    libraries = {}
    for key, value in cache.items():
        if key.startswith(("BLAS_", "OpenMP_", "CUDA_")) and "LIB" in key.upper():
            for entry in value.split(";"):
                path = Path(entry)
                if path.is_file():
                    libraries[str(path.resolve())] = file_hash(path)
    extensions = [core]
    settings = {
        "cache": cache, "compiler_versions": versions, "blas_libraries": libraries,
        "cmake_project_sha256": file_hash(ROOT / "CMakeLists.txt"),
        "build_packages": {name: importlib.metadata.version(name)
                           for name in ("nanobind", "scikit-build-core")},
    }
    if cache.get("TURBOMACE_HIP", "OFF").upper() in {"ON", "TRUE", "YES", "1"}:
        # Ordinary builds never probe/import the optional AMD module.
        import turbomace._hip as hip
        extensions.append(hip)
        settings["hip_libraries"] = hip_library_hashes(hip.__file__)
    for extension in extensions:
        extension_hash = file_hash(extension.__file__)
        manifest = {"schema_version": 1, "extension_sha256": extension_hash, "settings": settings}
        output = ROOT / "build" / "provenance" / f"{extension_hash}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"Recorded native build provenance: {output}")


if __name__ == "__main__":
    main()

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
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    cache_path = args.build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        parser.error(f"CMake cache missing: {cache_path}")
    import turbomace._core as core

    cache = {}
    prefixes = ("TURBOMACE_", "CMAKE_CXX_", "CMAKE_CUDA_", "CMAKE_SHARED_LINKER_FLAGS",
                "CMAKE_MODULE_LINKER_FLAGS", "CMAKE_EXE_LINKER_FLAGS", "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
                "BLAS_", "BLA_", "OpenMP_", "CUDA_", "CUDAToolkit_")
    for line in cache_path.read_text().splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        typed_key, value = line.split("=", 1)
        key, kind = typed_key.split(":", 1)
        if kind == "INTERNAL" or key.endswith("-ADVANCED"):
            continue
        if key.startswith(prefixes) or key in {"CMAKE_BUILD_TYPE", "CMAKE_GENERATOR", "CMAKE_MAKE_PROGRAM"}:
            cache[key] = value
    versions = {}
    for key in ("CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_HOST_COMPILER"):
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
    extension_hash = file_hash(core.__file__)
    manifest = {
        "schema_version": 1,
        "extension_sha256": extension_hash,
        "settings": {
            "cache": cache, "compiler_versions": versions, "blas_libraries": libraries,
            "cmake_project_sha256": file_hash(ROOT / "CMakeLists.txt"),
            "build_packages": {name: importlib.metadata.version(name)
                               for name in ("nanobind", "scikit-build-core")},
        },
    }
    output = ROOT / "build" / "provenance" / f"{extension_hash}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Recorded native build provenance: {output}")


if __name__ == "__main__":
    main()

"""Audit the final Linux HIP wheel with ROCm LLVM, without importing or installing it.

For the CI profile with concrete gfx targets and uncompressed HIP v4 bundles.
Each linked library can contain many concatenated bundles. Listing the entire
section once with clang-offload-bundler only checks the first translation unit.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import zipfile


MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
HIP = "hipv4-amdgcn-amd-amdhsa--"


def bundles(data):
    """Walk the binary Clang offload bundle format, skipping linker padding between objects."""
    start = 0
    while start < len(data):
        if not data.startswith(MAGIC, start):
            raise ValueError(f"expected an uncompressed Clang offload bundle at offset {start}")
        cursor = start + len(MAGIC)

        def read(size):
            nonlocal cursor
            cursor += size
            if cursor > len(data):
                raise ValueError(f"truncated offload directory at offset {start}")
            return data[cursor - size:cursor]

        count, = struct.unpack("<Q", read(8))
        entries = []
        for _ in range(count):
            offset, length, name_len = struct.unpack("<QQQ", read(24))
            target_id = read(name_len).decode("ascii")
            if target_id.startswith("host-") and length == 0:
                continue
            if not target_id.startswith(HIP):
                raise ValueError(f"unexpected image {target_id!r} at offset {start}")
            entries.append((start + offset, length, target_id[len(HIP):]))
        if not entries:
            raise ValueError(f"missing HIP images at offset {start}")
        images = {}
        for offset, length, arch in sorted(entries):
            if offset < cursor or not length or offset + length > len(data):
                raise ValueError(f"invalid extent for {arch} at offset {offset}")
            if arch in images:
                raise ValueError(f"duplicate image for {arch} at offset {start}")
            cursor = offset + length
            images[arch] = data[offset:cursor]
        yield start, images
        start = cursor
        while start < len(data) and data[start] == 0:
            start += 1


def llvm(tool, data, *args):
    result = subprocess.run([tool, *args], input=data, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError(f"{tool} failed: {result.stderr.decode(errors='replace')}")
    return result.stdout


def inspect_images(data, targets, llvm_bin):
    """Verify both the bundle labels and the actual ISA of every device ELF."""
    records = []
    for offset, images in bundles(data):
        if sorted(images) != sorted(targets):
            raise ValueError(f"bundle at offset {offset} has {sorted(images)}, expected {sorted(targets)}")
        hashes = {}
        for arch, image in images.items():
            header = llvm(llvm_bin / "llvm-readobj", image, "--file-headers", "-").decode()
            if ("AMDGPU_HSA" not in header or "EM_AMDGPU" not in header or "Type: SharedObject" not in header or
                    not re.search(rf"\bEF_AMDGPU_MACH_AMDGCN_{arch.upper()}\b", header)):
                raise ValueError(f"device ELF disagrees with {arch} label at bundle offset {offset}")
            hashes[arch] = hashlib.sha256(image).hexdigest()
        records.append(dict(offset=offset, image_sha256=hashes))
    if not records:
        raise ValueError("empty .hip_fatbin")
    return records


def dependencies(dynamic, gpu, *, system_libraries=False):
    """Direct dependencies and highest required version in each standard host ABI family."""
    needed = sorted(re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic))
    if not needed:
        raise ValueError("missing shared-library dependency list")
    paths = [line.strip() for line in dynamic.splitlines() if "(RPATH)" in line or "(RUNPATH)" in line]
    if system_libraries and paths:
        raise ValueError(f"embedded runtime search path: {paths}")
    if system_libraries and any("/" in name for name in needed):
        raise ValueError(f"expected bare dependency names: {needed}")
    if gpu:
        for lib in ("libamdhip64.so.", "libhipblas.so."):
            if not any(name.startswith(lib) for name in needed):
                raise ValueError(f"missing direct dependency on {lib}")
    else:
        if ".hip_fatbin" in dynamic:
            raise ValueError("device code in CPU library")
        unexpected = [name for name in needed if name.startswith(
            ("libamdhip", "libhip", "librocblas", "libhsa-runtime", "libcuda", "libcublas"))]
        if unexpected:
            raise ValueError(f"GPU dependencies in CPU library: {unexpected}")
    versions = {}
    for family, version in re.findall(r"Name: (GLIBC|GLIBCXX|CXXABI|GOMP|OMP)_([0-9.]+)\b", dynamic):
        values = tuple(map(int, version.split(".")))
        versions[family] = max(values, versions.get(family, ()))
    result = dict(needed=needed, required_versions={k: ".".join(map(str, v)) for k, v in sorted(versions.items())})
    if paths:
        result["runtime_paths"] = paths
    return result


def inspect(wheel, targets, llvm_bin, *, system_libraries=False):
    libraries = {}
    with zipfile.ZipFile(wheel) as archive:
        for pattern, gpu in ((r"_core\.[^/]+\.so", False), (r"_hip\.[^/]+\.so", True),
                             (r"libturbomace_lammps\.so", False), (r"libturbomace_lammps_hip\.so", True)):
            names = [n for n in archive.namelist() if re.fullmatch("turbomace/" + pattern, n)]
            if len(names) != 1:
                raise ValueError(f"expected one {pattern} in the wheel, found {names}")
            name = names[0]
            data = archive.read(name)
            try:
                dynamic = llvm(llvm_bin / "llvm-readelf", data, "-SW", "-d", "-V", "-").decode()
                entry = dependencies(dynamic, gpu, system_libraries=system_libraries)
                entry["sha256"] = hashlib.sha256(data).hexdigest()
                if gpu:
                    section = llvm(llvm_bin / "llvm-objcopy", data, "--dump-section", ".hip_fatbin=-", "-", os.devnull)
                    entry["bundles"] = inspect_images(section, targets, llvm_bin)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            libraries[name] = entry
    return dict(wheel=wheel.name, sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                targets=sorted(targets), libraries=libraries, system_libraries_checked=system_libraries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--system-libraries", action="store_true",
                        help="require bare dependency names and no embedded runtime search paths")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report")
    args = parser.parse_args(argv)
    concrete = all(re.fullmatch("gfx[0-9][0-9a-f]+", a) for a in args.targets)
    if not concrete or len(set(args.targets)) != len(args.targets):
        parser.error("use distinct concrete gfx targets without feature suffixes")
    if args.output.exists():
        parser.error("choose a new output file")
    tools = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm/bin"
    try:
        report = inspect(args.wheel, args.targets, tools, system_libraries=args.system_libraries)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for name, entry in report["libraries"].items():
        print(f"{name}: {len(entry.get('bundles', []))} bundles, {entry['required_versions']}")


if __name__ == "__main__":
    main()

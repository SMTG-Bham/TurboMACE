"""Check the installed Linux HIP wheel, including CPU isolation, in a fresh interpreter.

This checks the CI distribution profile (portable CPU build, dispersion and both
LAMMPS libraries). No GPU or PyTorch is needed. Use --cpu-only on a host without ROCm.
"""

import argparse
import ctypes
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_package(wheel, name, directory):
    """Compare installed files with a trusted wheel. Never use archive paths to open local files."""
    members = [p for p in wheel.namelist() if p.startswith(name + "/") and not p.endswith("/")]
    require(name + "/__init__.py" in members and len(set(members)) == len(members),
            f"missing or duplicate package members for {name}")
    installed = {name + "/" + path.relative_to(directory).as_posix(): path
                 for path in directory.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    missing = set(members) - installed.keys()
    extra = sorted(key for key in installed.keys() - set(members) if key.endswith((".so", ".py")))
    require(not missing and not extra, f"{name} wheel mismatch: missing {sorted(missing)}, extra {extra}")
    for key in members:
        with wheel.open(key) as expected, installed[key].open("rb") as actual:
            while True:
                block = expected.read(1024 * 1024)
                require(block == actual.read(1024 * 1024), f"installed file differs from wheel: {key}")
                if not block:
                    break
    return len(members)


def check_installation(path):
    """Check the import locations before importing the installed modules."""
    count = 0
    with zipfile.ZipFile(path) as wheel:
        for name in ("turbomace", "turbomace_doctor"):
            spec = importlib.util.find_spec(name)
            dirs = spec.submodule_search_locations if spec else None
            require(dirs and len(dirs) == 1, f"expected one installed {name} package, got {dirs}")
            directory = Path(next(iter(dirs))).resolve()
            require(directory.is_relative_to(Path(sys.prefix).resolve()),
                    f"expected a wheel installed under {sys.prefix}, got {directory}")
            count += check_package(wheel, name, directory)
    print(f"Matched {count} installed package files against {path}", flush=True)


def cpu_isolated():
    require("torch" not in sys.modules and "turbomace._hip" not in sys.modules,
            "CPU discovery or import initialized torch or _hip")
    gpu_libs = ("libamdhip64.", "libhipblas", "librocblas.", "libhsa-runtime64.", "libhiprtc.",
                "libcuda.", "libcudart.", "libcublas")
    loaded = {Path(line.split(maxsplit=5)[-1]).name for line in Path("/proc/self/maps").read_text().splitlines()}
    unexpected = sorted(name for name in loaded if name.startswith(gpu_libs))
    require(not unexpected, f"CPU path loaded GPU libraries: {unexpected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", required=True, help="expected CMake gfx targets, separated by spaces")
    parser.add_argument("--cpu-only", action="store_true", help="stop before importing the AMD extension")
    parser.add_argument("--wheel", type=Path, help="compare both installed packages with this trusted wheel before import")
    args = parser.parse_args()
    if args.wheel:
        check_installation(args.wheel)
    from turbomace_doctor.info import provenance

    installed = {item["file"]: item.get("build") for item in provenance()["extensions"]}
    require("turbomace" not in sys.modules, "reading build metadata imported the inference package")
    cpu_isolated()
    from turbomace import _core

    package = Path(_core.__file__).resolve().parent
    require(package.is_relative_to(Path(sys.prefix).resolve()), f"expected a wheel installed under {sys.prefix}, got {package}")
    build = json.loads(_core.build_info_json)
    require(not _core.has_cuda and build["hip"] and not build["native"] and build["dispersion"],
            f"unexpected CPU configuration: {build}")
    require(set(build["hip_architectures"].split(",")) == set(args.targets), f"unexpected target list: {build}")
    require(build["hip_version"] and build["hip_compiler"].startswith("Clang "), f"missing HIP provenance: {build}")
    modules = list(package.glob("_hip.*.so"))
    require(len(modules) == 1, f"expected one _hip extension, found {modules}")
    cpu_lib, hip_lib = "libturbomace_lammps.so", "libturbomace_lammps_hip.so"
    for name in (Path(_core.__file__).name, modules[0].name, cpu_lib, hip_lib):
        require(installed.get(name) == build, f"missing or inconsistent build metadata for {name}")
    cpu = ctypes.CDLL(str(package / cpu_lib))
    cpu.turbomace_lammps_api.restype = ctypes.POINTER(ctypes.c_int)
    require(cpu.turbomace_lammps_api()[0] == 13, "unexpected LAMMPS CPU API version")
    cpu_isolated()
    print(f"CPU import and LAMMPS isolation passed for {package} ({build['commit']})", flush=True)
    if args.cpu_only:
        return

    from turbomace import _hip

    info = _hip.build_info()
    require(_hip.has_inference and info["architectures"] == build["hip_architectures"], f"unexpected HIP build: {info}")
    require((info["fp32_feature_bytes"], info["fp64_feature_bytes"]) == (4, 8), f"wrong feature widths: {info}")
    require(callable(_hip.check_device), "missing HIP image check")
    require(_hip.has_experimental_md and _hip.MdPreArgs().langevin == 0, "missing HIP MD support")
    require(_hip.has_experimental_halo and _hip.has_experimental_regen and _hip.has_experimental_dispersion,
            "missing HIP halo, edge regeneration or dispersion support")
    for name in ("evaluate", "compute_ptr", "set_charge"):
        require(hasattr(_hip.DispersionContext, name), f"missing DispersionContext.{name}")
    for cls in (_hip.HipEngine, _hip.HipEngineF32):
        for name in ("set_owned_rows", "set_halo", "clear_halo", "halo_width"):
            require(hasattr(cls, name), f"missing {cls.__name__}.{name}")
    for name in ("md_pre", "md_pre_split", "md_post", "md_begin", "md_com", "md_com_split",
                 "md_flags", "md_status", "md_twice_ke", "md_sum", "md_log"):
        require(callable(getattr(_hip, name)), f"missing _hip.{name}")
    native = ctypes.CDLL(str(package / hip_lib))
    native.turbomace_lammps_hip_api.restype = ctypes.POINTER(ctypes.c_int)
    require(native.turbomace_lammps_hip_api()[0] == 1, "unexpected LAMMPS HIP API version")
    print(f"HIP imports passed for {info['architectures']} with {build['hip_compiler']} and HIP {build['hip_version']}")


if __name__ == "__main__":
    main()

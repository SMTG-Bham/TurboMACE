"""Generate HIP device code from the migrated Vanderfast sources, leaving CPU and CUDA builds untouched."""
from __future__ import annotations

import argparse
from pathlib import Path
import re


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"recheck HIP dispersion adaptation of {old!r}")
    return source.replace(old, new)


def profile(name, source):
    """Collect stage events only for explicit resident profiling runs."""
    if name not in ("bridge.cu", "context.cu", "d4_context.cu"):
        return source
    source = '#include "hip_dispersion_profile.hpp"\nusing turbomace::hip_detail::DispersionProfile;\n' + source
    if name == "bridge.cu":
        source = replace(source, "  const std::size_t n;", "  DispersionProfile profile;\n  const std::size_t n;")
        source = replace(source, "  if (energy_eV == 0", "  DispersionProfile::Scope measure(impl_->profile);\n"
                         "  if (energy_eV == 0")
        source = replace(source, "  if (impl_->n != 0 && positions_A == nullptr)",
                         "  impl_->profile.last.clear();\n  if (impl_->n != 0 && positions_A == nullptr)")
        source = replace(source, '  return {{"evaluations", result.evaluations}',
                         '  DispersionProfile::Metrics metrics{{"evaluations", result.evaluations}')
        return replace(source, '{"capacity_edges", result.capacity_edges}};',
                       '{"capacity_edges", result.capacity_edges}};\n'
                       '  metrics.insert(impl_->profile.last.begin(), impl_->profile.last.end());\n'
                       '  return metrics;')
    resident = "!resident" if name == "context.cu" else "device_output == nullptr"
    source = replace(source, "StageTimer timer(options.collect_timings && " + resident + ", s, events);",
                     "StageTimer timer(DispersionProfile::active || (options.collect_timings && " + resident +
                     "), s, events);")
    diagnostics = "      DispersionProfile::charge(result.eeq);\n" if name == "d4_context.cu" else ""
    tail = ("q" if name == "d4_context.cu" else "nullptr") + ", properties, *device_output, s);\n"
    start = "sums.data(), " + tail
    return replace(source, start + "      return result;", start + diagnostics +
                   "      DispersionProfile::stages(timer, stream);\n      return result;")


def adapt(name, source):
    source = profile(name, source)
    # Every shared-memory handoff must be a block barrier. Run one logical
    # 32-lane item per block in the two kernels with intra-item dependencies.
    # A barrier in a partial wave of a multi-item block can deadlock.
    if name == "d3_math.hpp":
        source = '#include <hip/hip_runtime.h>\n' + source
    elif name == "k_atm.cu":
        source = replace(source, "constexpr int kAtmWarps = 2,", "constexpr int kAtmWarps = 1,")
        source = replace(source, "kWarpsPerBlock", "1", 2)
        source = replace(source, "kWarpBlock", "kWarpSize", 2)
        source = replace(source, "__syncwarp()", "__syncthreads()", 3)
    elif name == "k_pencils.cu":
        source = replace(source, "kWarpsPerBlock", "1", source.count("kWarpsPerBlock"))
        source = replace(source, "kWarpBlock", "kWarpSize", source.count("kWarpBlock"))
        source = replace(source, "__syncwarp()", "__syncthreads()", 2)
    elif name == "k_eeq_solver.cu":
        source = replace(source, "constexpr int kSmallThreads = 256;", "constexpr int kSmallThreads = kWarpSize;")
        source = replace(source, "__syncwarp()", "__syncthreads()", 3)
        # The AMD shared-memory budget is per block and includes the pivot vector.
        source = replace(source, "cudaDevAttrMaxSharedMemoryPerBlockOptin", "hipDeviceAttributeMaxSharedMemoryPerBlock")
        source = replace(source, "sizeof(double)) <= optin;", "sizeof(double)) + sizeof(int) * kSmallMaxRows <= optin;")
        for kernel in ("lu_small_kernel", "molecule_charges_kernel"):
            source = replace(source, f"  VF_CUDA_CHECK(cudaFuncSetAttribute({kernel}, "
                                     "cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));\n", "")
        source = source.replace("__ldcg(", "*(")
    elif name == "cuda_check.cu":
        source = replace(source, """    case cudaErrorMisalignedAddress:
    case cudaErrorIllegalInstruction:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorHardwareStackError:""", """    case hipErrorContextIsDestroyed:
    case hipErrorUnknown:""")
        source = replace(source, """    case cudaErrorSystemDriverMismatch:
    case cudaErrorCompatNotSupportedOnDevice:
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorUnsupportedPtxVersion:
    case cudaErrorDevicesUnavailable:""", """    case hipErrorNoBinaryForGpu:
    case hipErrorInvalidKernelFile:
    case hipErrorInvalidDeviceFunction:""")
    elif name == "cub_primitives.cu":
        start = source.index("#include <cub/")
        source = (source[:start] + "#include <hipcub/device/device_radix_sort.hpp>\n"
                  "#include <rocprim/device/device_scan.hpp>" + source[source.index("#endif", start) + 6:])
        source = replace(source, "cub::DeviceRadixSort", "hipcub::DeviceRadixSort")
        source = replace(source, "cub::DeviceScan::ExclusiveSum(temp, temp_bytes, in, out, n, stream)",
                         "rocprim::exclusive_scan(temp, temp_bytes, in, out, 0LL, static_cast<std::size_t>(n), "
                         "rocprim::plus<long long>{}, stream)")
    elif name == "views.cuh":
        source = replace(source, "#if CUDART_VERSION < 13000", "#if 1")

    # Leave loop unrolling to the AMD compiler. In particular, forcing every
    # ATM template to unroll the screened derivative path can exhaust registers.
    source = re.sub(r"(?m)^[ \t]*#pragma unroll[ \t]*\n", "", source)
    source = source.replace('#include "../core/', '#include "core/')
    source = source.replace('../common/checked_math.hpp', 'common/checked_math.hpp')
    source = source.replace('../common/env.hpp', 'common/env.hpp')
    if "__syncwarp" in source:
        raise ValueError(f"unaudited subgroup barrier in {name}")
    if "__shfl" in source or "__ballot" in source:
        for fn, target in (("shfl_down", "shuffle_down32"), ("shfl_xor", "shuffle_xor32"),
                           ("shfl", "shuffle32"), ("ballot", "ballot32")):
            source = re.sub(r"__" + fn + r"_sync\((?:kAllLanes|kFullMask), ",
                            "::turbomace::hip_detail::subgroup::" + target + "(", source)
        if "__shfl" in source or "__ballot" in source:
            raise ValueError(f"unaudited subgroup operation in {name}")
        source = '#include "hip_subgroup.hpp"\n' + source
    source = source.replace("<cuda_runtime.h>", "<hip/hip_runtime.h>")
    source = source.replace("<cooperative_groups.h>", "<hip/hip_cooperative_groups.h>")
    source = source.replace("__CUDACC__", "__HIP__").replace("__CUDA_ARCH__", "__HIP_DEVICE_COMPILE__")
    source = source.replace("src/cuda/", "src/hip/").replace("cuda::", "amd::").replace("::cuda", "::amd")
    source = re.sub(r"\bcuda(?=[A-Z])", "hip", source)
    source = source.replace("hipDevAttrMultiProcessorCount", "hipDeviceAttributeMultiprocessorCount")
    source = source.replace("hipDevAttr", "hipDeviceAttribute").replace("hipDeviceProp ", "hipDeviceProp_t ")
    source = source.replace("hipErrorLaunchTimeout", "hipErrorLaunchTimeOut")
    source = source.replace("hipErrorECCUncorrectable", "hipErrorECCNotCorrectable")
    source = source.replace("hipMallocHost", "hipHostMalloc").replace("hipFreeHost", "hipHostFree")
    source = re.sub(r"\bCUDA\b", "HIP", source)
    # The cleanup operations in destructors are deliberately best effort.
    source = re.sub(r"(?m)^( *(?:if \(.+\) |~DeviceGuard\(\) \{ )?)"
                    r"(hip(?:Free(?:Async)?|HostFree|GetLastError|SetDevice|(?:Stream|Event)(?:Destroy|Synchronize)"
                    r"|MemPoolDestroy)\(.+?\);|hipGetLastError\(\);)", r"\1(void)\2", source)
    source = source.replace("DispersionContext", "HipDispersionContext")
    return source.replace("turbomace/dispersion.hpp", "turbomace/hip_dispersion.hpp")


def generate(root: Path, output: Path):
    base = root / "cpp/dispersion"

    def emit(path, relative):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = f"// Generated from {path.relative_to(root).as_posix()} by hip_dispersion.py.\n"
        data += adapt(path.name, path.read_text())
        if not dest.exists() or dest.read_text() != data:
            dest.write_text(data)

    for path in sorted((base / "src/cuda").glob("*.cu*")):
        name = path.with_suffix(".hip").name if path.suffix == ".cu" else path.name
        emit(path, "src/hip/" + name)
    emit(base / "bridge.cu", "bridge.hip")
    for name in ("d3_math.hpp", "pencils.hpp"):
        emit(base / "src/common" / name, "src/common/" + name)
    emit(root / "cpp/include/turbomace/dispersion.hpp", "turbomace/hip_dispersion.hpp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, args.output)

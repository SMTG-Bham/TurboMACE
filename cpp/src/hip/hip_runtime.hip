#include "turbomace/hip_runtime.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include "hip_buffer.hpp"

namespace turbomace::hip_backend {

int device_count() {
  int count = 0;
  const hipError_t result = hipGetDeviceCount(&count);
  if (result == hipErrorNoDevice) {
    (void)hipGetLastError();
    return 0;
  }
  hip_detail::check_hip(result, "hipGetDeviceCount");
  return count;
}

DeviceInfo device_info(int index) {
  if (index < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  if (index >= device_count()) throw std::out_of_range("HIP device index is out of range");
  hipDeviceProp_t properties{};
  hip_detail::check_hip(hipGetDeviceProperties(&properties, index), "hipGetDeviceProperties");
  return {index, properties.name, properties.gcnArchName, properties.warpSize, properties.totalGlobalMem};
}

std::string pci_bus_id(int index) {
  if (index < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  if (index >= device_count()) throw std::out_of_range("HIP device index is out of range");
  char id[32]{};
  hip_detail::check_hip(hipDeviceGetPCIBusId(id, sizeof(id), index), "hipDeviceGetPCIBusId");
  return id;
}

namespace {
// The runtime resolves feature-qualified and generic gfx images for the
// selected device. Query a kernel from the same CMake target as inference
// without launching work, allocating user buffers or touching a user stream.
__global__ void image_probe() {}
}  // namespace

void check_device(int index) {
  hip_detail::DeviceGuard guard(index);
  hipDeviceProp_t properties{};
  hip_detail::check_hip(hipGetDeviceProperties(&properties, index), "hipGetDeviceProperties");
  if (properties.warpSize != 32 && properties.warpSize != 64)
    throw std::runtime_error("HIP engine requires wave32 or wave64");
  hipFuncAttributes attributes{};
  const auto result = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(image_probe));
  if (result == hipErrorNoBinaryForGpu || result == hipErrorInvalidDeviceFunction)
    hip_detail::throw_hip_error(result, "HIP cannot load a TurboMACE kernel for hip:" + std::to_string(index) +
        " (" + properties.name + ", " + properties.gcnArchName + "). Compiled targets: " TM_HIP_TARGETS
        ". Check the ROCm runtime and rebuild with a matching CMAKE_HIP_ARCHITECTURES target. HIP reported " +
        hipGetErrorString(result));
  hip_detail::check_hip(result, "hipFuncGetAttributes(TurboMACE image probe)");
}

MemoryInfo mem_get_info(int index) {
  if (index < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  if (index >= device_count()) throw std::out_of_range("HIP device index is out of range");
  hip_detail::DeviceGuard guard(index);
  MemoryInfo result{};
  hip_detail::check_hip(hipMemGetInfo(&result.free, &result.total), "hipMemGetInfo");
  return result;
}

int runtime_version() {
  int version = 0;
  hip_detail::check_hip(hipRuntimeGetVersion(&version), "hipRuntimeGetVersion");
  return version;
}

int compiled_hip_version() { return HIP_VERSION; }

}  // namespace turbomace::hip_backend

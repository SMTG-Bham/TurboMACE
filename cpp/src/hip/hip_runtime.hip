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

#pragma once

#include <cstddef>
#include <string>

namespace turbomace::hip_backend {

// Runtime discovery is deliberately separate from inference availability. Importing
// _hip binds these functions but does not select a device or initialize the runtime.
struct DeviceInfo {
  int index;
  std::string name;
  std::string architecture;
  int wave_size;
  size_t total_memory;
};

struct MemoryInfo {
  size_t free;
  size_t total;
};

int device_count();
DeviceInfo device_info(int index);
std::string pci_bus_id(int index);
// Require a loadable kernel image for this logical device. Discovery stays
// available even for devices that cannot execute this particular build.
void check_device(int index);
MemoryInfo mem_get_info(int index);
int runtime_version();
int compiled_hip_version();
size_t fp64_feature_bytes();
size_t fp32_feature_bytes();

}  // namespace turbomace::hip_backend

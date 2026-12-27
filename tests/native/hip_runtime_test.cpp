// Test discovery/error semantics against the host stand-in, not an AMD device.
#include "runtime_fixture.hpp"
#include "hip_precision.hip"
#include "hip_precision_f32.hip"

#include <cassert>

int main() {
  namespace runtime = turbomace::hip_backend;
  hip_test::current_device = 1;
  assert(runtime::device_count() == 2);
  assert(runtime::pci_bus_id(0) == "0000:ca:00.0" && runtime::pci_bus_id(1) == "0000:61:00.0");
  const auto first = runtime::device_info(0);
  const auto second = runtime::device_info(1);
  assert(first.index == 0 && first.architecture == "gfx90a" && first.wave_size == 64);
  assert(second.index == 1 && second.architecture == "gfx1100" && second.wave_size == 32);
  assert(first.total_memory == (size_t(16) << 30));
  assert(hip_test::current_device == 1);  // querying another GPU must not select it
  assert(hip_test::probed_device == -1);
  runtime::check_device(0);
  assert(hip_test::probed_device == 0 && hip_test::current_device == 1);
  for (auto code : {hipErrorNoBinaryForGpu, hipErrorInvalidDeviceFunction}) {
    hip_test::inject("hipFuncGetAttributes", code);
    bool rejected = false;
    try { runtime::check_device(1); }
    catch (const turbomace::hip_detail::RuntimeError& e) {
      const std::string message(e.what());
      rejected = message.find("hip:1 (Mock AMD GPU 1, gfx1100)") != std::string::npos &&
                 message.find("Compiled targets: gfx90a,gfx1100") != std::string::npos &&
                 message.find("CMAKE_HIP_ARCHITECTURES") != std::string::npos;
    }
    assert(rejected && hip_test::probed_device == 1 && hip_test::last_error == hipSuccess);
  }
  hip_test::inject("hipFuncGetAttributes", hipErrorOutOfMemory);
  bool oom = false;
  try { runtime::check_device(0); }
  catch (const turbomace::hip_detail::OutOfMemory&) { oom = true; }
  assert(oom && hip_test::current_device == 1 && hip_test::last_error == hipSuccess);
  runtime::check_device(0);
  const auto memory = runtime::mem_get_info(0);
  assert(memory.free == (size_t(8) << 30) && memory.total == first.total_memory);
  assert(hip_test::current_device == 1);
  hip_test::inject("hipMemGetInfo");
  bool memory_failed = false;
  try { (void)runtime::mem_get_info(0); }
  catch (const turbomace::hip_detail::RuntimeError&) { memory_failed = true; }
  assert(memory_failed && hip_test::current_device == 1 && hip_test::last_error == hipSuccess);
  assert(runtime::runtime_version() == hip_test::runtime_version);
  assert(runtime::compiled_hip_version() == HIP_VERSION);
  assert(runtime::fp32_feature_bytes() == 4 && runtime::fp64_feature_bytes() == 8);

  for (int invalid : {-1, 2}) {
    bool rejected = false;
    try { (void)runtime::device_info(invalid); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { (void)runtime::pci_bus_id(invalid); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { (void)runtime::mem_get_info(invalid); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected && hip_test::current_device == 1);
  }
  hip_test::inject("hipGetDeviceCount", hipErrorNoDevice);
  assert(runtime::device_count() == 0);
  assert(hip_test::last_error == hipSuccess);
  for (const char* operation : {"hipGetDeviceCount", "hipGetDeviceProperties", "hipDeviceGetPCIBusId", "hipRuntimeGetVersion"}) {
    hip_test::inject(operation);
    bool reported = false;
    try {
      if (std::string(operation) == "hipRuntimeGetVersion") (void)runtime::runtime_version();
      else if (std::string(operation) == "hipDeviceGetPCIBusId") (void)runtime::pci_bus_id(0);
      else (void)runtime::device_info(0);
    } catch (const turbomace::hip_detail::RuntimeError& error) {
      reported = std::string(error.what()).find(operation) != std::string::npos;
    }
    assert(reported);  // a broken runtime must not look like an empty device list
    assert(hip_test::last_error == hipSuccess && hip_test::current_device == 1);
  }
  assert(hip_test::allocations.empty() && hip_test::streams.empty());
}

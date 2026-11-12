// Test discovery/error semantics against the host stand-in, not an AMD device.
#include "hip_runtime.hip"
#include "hip_precision.hip"
#include "hip_precision_f32.hip"

#include <cassert>

int main() {
  namespace runtime = turbomace::hip_backend;
  hip_test::current_device = 1;
  assert(runtime::device_count() == 2);
  const auto first = runtime::device_info(0);
  const auto second = runtime::device_info(1);
  assert(first.index == 0 && first.architecture == "gfx90a" && first.wave_size == 64);
  assert(second.index == 1 && second.architecture == "gfx1100" && second.wave_size == 32);
  assert(first.total_memory == (size_t(16) << 30));
  assert(hip_test::current_device == 1);  // querying another GPU must not select it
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
    try { (void)runtime::mem_get_info(invalid); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected && hip_test::current_device == 1);
  }
  hip_test::inject("hipGetDeviceCount", hipErrorNoDevice);
  assert(runtime::device_count() == 0);
  assert(hip_test::last_error == hipSuccess);
  for (const char* operation : {"hipGetDeviceCount", "hipGetDeviceProperties", "hipRuntimeGetVersion"}) {
    hip_test::inject(operation);
    bool reported = false;
    try {
      if (std::string(operation) == "hipRuntimeGetVersion") (void)runtime::runtime_version();
      else (void)runtime::device_info(0);
    } catch (const turbomace::hip_detail::RuntimeError& error) {
      reported = std::string(error.what()).find(operation) != std::string::npos;
    }
    assert(reported);  // a broken runtime must not look like an empty device list
    assert(hip_test::last_error == hipSuccess && hip_test::current_device == 1);
  }
  assert(hip_test::allocations.empty() && hip_test::streams.empty());
}

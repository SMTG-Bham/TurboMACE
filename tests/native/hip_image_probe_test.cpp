// Exercise the classification of probe outcomes on the host. The fake device at index 0 is gfx90a.
#define __global__
#define TM_HIP_TARGETS "gfx1100"
#include "hip_runtime.hip"
#undef __global__
#include "hip_image_check.hpp"

#include <cassert>

int main() {
  const auto rejects_run = [](const std::string& expected, const std::string& compiled, bool reject) {
    try {
      check_hip_image(expected, compiled, reject);
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };
  hip_test::current_device = 1;
  check_hip_image("gfx90a", "gfx90a", false);
  assert(hip_test::probed_device == 0 && hip_test::current_device == 1);
  assert(rejects_run("gfx90a", TM_HIP_TARGETS, true));  // unexpected success
  assert(rejects_run("gfx90a", TM_HIP_TARGETS, false));
  assert(rejects_run("gfx90a", "gfx90a", true));
  assert(rejects_run("gfx942", TM_HIP_TARGETS, true));
  for (auto error : {hipErrorNoBinaryForGpu, hipErrorInvalidDeviceFunction}) {
    hip_test::inject("hipFuncGetAttributes", error);
    check_hip_image("gfx90a", TM_HIP_TARGETS, true);
    hip_test::inject("hipFuncGetAttributes", error);
    assert(rejects_run("gfx90a", "gfx942", true));  // the error must identify the compiled image
    hip_test::inject("hipFuncGetAttributes", error);
    assert(rejects_run("gfx90a", "gfx90a", false));
  }
  for (auto error : {hipErrorOutOfMemory, hipErrorInvalidValue}) {
    hip_test::inject("hipFuncGetAttributes", error);
    assert(rejects_run("gfx90a", TM_HIP_TARGETS, true));
  }
  for (const char* operation : {"hipGetDeviceCount", "hipGetDeviceProperties", "hipRuntimeGetVersion"}) {
    hip_test::inject(operation, hipErrorNoBinaryForGpu);
    assert(rejects_run("gfx90a", TM_HIP_TARGETS, true));
  }
  hip_test::device_count = 0;
  assert(rejects_run("gfx90a", TM_HIP_TARGETS, true));
  assert(hip_test::last_error == hipSuccess && hip_test::current_device == 1);
}

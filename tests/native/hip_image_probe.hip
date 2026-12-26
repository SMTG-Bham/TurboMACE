// Build in isolation from the multi-architecture wheel. Use exactly the runtime check called by HostEngine.
#include "hip_runtime.hip"
#include "hip_image_check.hpp"

int main(int argc, char** argv) {
  if (argc != 3 || (std::string(argv[2]) != "accept" && std::string(argv[2]) != "reject")) {
    std::cerr << "usage: hip-image-probe EXPECTED_DEVICE_GFX accept|reject\n";
    return 2;
  }
  try {
    check_hip_image(argv[1], TM_HIP_TARGETS, std::string(argv[2]) == "reject");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}

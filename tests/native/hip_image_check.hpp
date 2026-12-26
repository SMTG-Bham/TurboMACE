#pragma once
// Compare the production runtime probe with one explicitly compiled target.
// The failure control must see the intended device before testing its image.
#include "turbomace/hip_runtime.hpp"
#include "hip_errors.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

inline void check_hip_image(const std::string& expected, const std::string& compiled, bool reject) {
  namespace hip = turbomace::hip_backend;
  if (hip::device_count() < 1) throw std::runtime_error("no AMD GPU on which to check the image");
  const auto device = hip::device_info(0);
  std::cout << "hip:0 " << device.name << " " << device.architecture << " wave" << device.wave_size
            << ", compiled " << compiled << ", HIP " << hip::compiled_hip_version()
            << ", runtime " << hip::runtime_version() << std::endl;
  if (device.architecture.substr(0, device.architecture.find(':')) != expected)
    throw std::runtime_error("unexpected device, need " + expected);
  if ((compiled == expected) == reject)
    throw std::runtime_error("probe target does not match the requested control");
  try {
    hip::check_device(0);
  } catch (const turbomace::hip_detail::RuntimeError& e) {
    // Discovery errors, allocation failures and generic runtime errors are never evidence of a missing image.
    const std::string prefix = "HIP cannot load a TurboMACE kernel for hip:0 (" + device.name + ", " +
                               device.architecture + "). Compiled targets: " + compiled + ".";
    const std::string message = e.what();
    if (!reject || message.rfind(prefix, 0) != 0 || message.find("CMAKE_HIP_ARCHITECTURES") == std::string::npos)
      throw;
    std::cout << "Expected image refusal: " << message << std::endl;
    return;
  }
  if (reject) throw std::runtime_error("the incompatible image unexpectedly loaded");
  std::cout << "Matching kernel image accepted" << std::endl;
}

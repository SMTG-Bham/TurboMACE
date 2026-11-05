#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "cuda_resources.hpp"

namespace turbomace::cuda_detail {

struct NvrtcHeader {
  const char* name;
  const char* source;
};

// Compilation is independent of the calling thread's CUDA context. In
// particular, Symcon compiles parts concurrently and loads all resulting
// modules later on the engine thread, only after every part has succeeded.
inline bool compile_nvrtc(const std::string& source, const char* name, const std::string& architecture,
                          std::vector<char>& cubin, const char* diagnostic_name,
                          const NvrtcHeader* header = nullptr) {
  const char* options[] = {architecture.c_str(), "--std=c++17", "-default-device"};
  NvrtcProgram program;
  if (nvrtcCreateProgram(&program.handle, source.c_str(), name, header ? 1 : 0,
                         header ? &header->source : nullptr, header ? &header->name : nullptr) != NVRTC_SUCCESS)
    return false;
  if (nvrtcCompileProgram(program, 3, options) != NVRTC_SUCCESS) {
    size_t size = 0;
    nvrtcGetProgramLogSize(program, &size);
    std::string log(size, '\0');
    nvrtcGetProgramLog(program, log.data());
    fprintf(stderr, "turbomace: NVRTC %s failed (using the generic kernel):\n%s\n", diagnostic_name, log.c_str());
    return false;
  }
  size_t size = 0;
  nvrtcGetCUBINSize(program, &size);
  cubin.resize(size);
  nvrtcGetCUBIN(program, cubin.data());
  return true;
}

}  // namespace turbomace::cuda_detail

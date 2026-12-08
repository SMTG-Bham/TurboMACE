#include "cuda_compile.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>

namespace {
int token, creates = 0, destroys = 0;
bool fail_create = false, fail_compile = false;
const turbomace::cuda_detail::NvrtcHeader* expected_header = nullptr;
constexpr char compiled[] = {'a', '\0', 'b'};
}

nvrtcResult nvrtcCreateProgram(nvrtcProgram* out, const char* source, const char* name, int count,
                               const char* const* headers, const char* const* names) {
  assert(std::strcmp(source, "kernel source") == 0 && std::strcmp(name, "kernel.cu") == 0);
  assert(count == (expected_header ? 1 : 0));
  if (expected_header) {
    assert(headers[0] == expected_header->source && names[0] == expected_header->name);
  } else {
    assert(headers == nullptr && names == nullptr);
  }
  if (fail_create) return 1;
  *out = &token;
  ++creates;
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcCompileProgram(nvrtcProgram p, int count, const char* const* options) {
  assert(p == &token && count == 3);
  assert(std::strcmp(options[0], "--gpu-architecture=sm_80") == 0);
  assert(std::strcmp(options[1], "--std=c++17") == 0 && std::strcmp(options[2], "-default-device") == 0);
  return fail_compile ? 1 : NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram p, std::size_t* size) {
  assert(p == &token && fail_compile);
  *size = sizeof("expected failure");
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetProgramLog(nvrtcProgram p, char* log) {
  assert(p == &token && fail_compile);
  std::memcpy(log, "expected failure", sizeof("expected failure"));
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram p, std::size_t* size) {
  assert(p == &token && !fail_compile);
  *size = sizeof(compiled);
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcGetCUBIN(nvrtcProgram p, char* cubin) {
  assert(p == &token && !fail_compile);
  std::memcpy(cubin, compiled, sizeof(compiled));
  return NVRTC_SUCCESS;
}
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* p) {
  assert(*p == &token);
  *p = nullptr;
  ++destroys;
  return NVRTC_SUCCESS;
}

nvrtcResult nvrtcVersion(int* major, int* minor) {  // part of the on-disk cache key (cuda_kernel_cache.hpp)
  *major = 12;
  *minor = 6;
  return NVRTC_SUCCESS;
}

int main() {
  setenv("TM_KERNEL_CACHE", "0", 1);  // every call must reach NVRTC: no hits from (or writes to) the user's cache
  using namespace turbomace::cuda_detail;
  NvrtcApi api;  // the entry points the engine would load with dlopen (cuda_nvrtc.hpp, #501)
  api.version = nvrtcVersion;
  api.create = nvrtcCreateProgram;
  api.destroy = nvrtcDestroyProgram;
  api.compile = nvrtcCompileProgram;
  api.log_size = nvrtcGetProgramLogSize;
  api.log = nvrtcGetProgramLog;
  api.cubin_size = nvrtcGetCUBINSize;
  api.cubin = nvrtcGetCUBIN;
  assert(api.complete());
  nvrtc_api_override() = &api;
  std::vector<char> cubin;
  auto compile = [&] { return compile_nvrtc("kernel source", "kernel.cu", "--gpu-architecture=sm_80",
                                           cubin, "test kernel", expected_header); };
  fail_create = true;
  assert(!compile() && creates == 0 && destroys == 0);
  fail_create = false;
  fail_compile = true;
  assert(!compile() && creates == 1 && destroys == 1 && cubin.empty());
  fail_compile = false;
  assert(compile() && creates == 2 && destroys == 2);
  assert(cubin == std::vector<char>(compiled, compiled + sizeof(compiled)));
  const NvrtcHeader header{"shared.cuh", "header source"};
  expected_header = &header;
  assert(compile() && creates == 3 && destroys == 3);
}

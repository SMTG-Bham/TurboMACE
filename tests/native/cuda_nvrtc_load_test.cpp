// The engine finds the libnvrtc that turbomace._core_loader preloads from NVIDIA's pip packages (nvidia/cu13/lib has
// only libnvrtc.so.13) by its soname. cuda_nvrtc.hpp is included here as cuda_kernel_cache.cu and cuda_symcon.cu
// include it, before any <cuda.h>: the versioned name must not depend on the includer (the CUDA 13 wheel tried only
// libnvrtc.so and ran its generic kernels).
#include "cuda_compile.hpp"

#include <dlfcn.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
  using namespace turbomace::cuda_detail;
  unsetenv("TM_NVRTC_LIBRARY");
  const std::vector<std::string> names = nvrtc_library_candidates();
  assert(names.size() == 2 && names[0] == "libnvrtc.so.13" && names[1] == "libnvrtc.so");
  if (argc > 1) {  // a stub libnvrtc (soname libnvrtc.so.13) in a directory off the library path, preloaded by path
    if (!dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL)) {
      fprintf(stderr, "preload: %s\n", dlerror());
      return 1;
    }
    const NvrtcApi* api = nvrtc_api();
    assert(api && api->provider == "libnvrtc.so.13");
    int major = 0, minor = 0;
    assert(api->version(&major, &minor) == NVRTC_SUCCESS && major == 13 && minor == 2);
  }
  return 0;
}

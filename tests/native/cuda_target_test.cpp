#include "cuda_runtime.h"

#include <cassert>
#include <string>

enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor };
struct cudaFuncAttributes { int ptxVersion; };

namespace {
int version = 75, image = 75, queries = 0;
bool fail = false;
}  // namespace

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  assert(device == 2);
  if (fail) return cudaErrorInvalidValue;
  *value = attr == cudaDevAttrComputeCapabilityMajor ? version / 10 : version % 10;
  return cudaSuccess;
}
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, void (*kernel)()) {
  assert(kernel);
  ++queries;
  attr->ptxVersion = image;
  return fail ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "injected query failure"; }

#include "cuda_target.hpp"

void kernel() {}

int main() {
  using namespace turbomace::cuda_detail;
  for (int target : {75, 80, 86, 90, 100, 120}) {
    version = target;
    assert(nvrtc_architecture(2) == "--gpu-architecture=sm_" + std::to_string(target));
  }
  version = 70;
  try {
    nvrtc_architecture(2);
    assert(false);
  } catch (const std::invalid_argument& e) {
    assert(std::string(e.what()).find("7.5") != std::string::npos);
  }

  version = 90;  // may be running JITed compute_75 PTX
  assert(ampere_image(kernel) == bool(AMPERE_ONLY));
  image = 80;
  assert(ampere_image(kernel));
  assert(queries == (AMPERE_ONLY ? 0 : 2));
  fail = true;
  try {
    nvrtc_architecture(2);
    assert(false);
  } catch (const RuntimeError&) {}
  try {
    assert(ampere_image(kernel));
    assert(AMPERE_ONLY);
  } catch (const RuntimeError&) {
    assert(!AMPERE_ONLY);
  }
}

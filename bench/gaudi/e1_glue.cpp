// E1 glue library: registers the custom TPC kernel "tm_e1_axpy_f32" with the Gaudi graph compiler.
//
// Exercises the mechanisms the TurboMACE engine will rely on:
//   * an ELF embedded at build time (variant 0);
//   * ELFs registered at run time by the host process and selected by a variant key passed in the
//     node's user params (the NVRTC-style specialisation route);
//   * scalar parameters and affine tensor access patterns.
// Only the glue entry points and tm_e1_register are exported. The library uses no C++ runtime
// (no STL, exceptions or RTTI), so it never pulls a libstdc++ into the graph compiler's process.
#include <tpc_kernel_lib_interface.h>

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

using namespace tpc_lib_api;

#define TM_EXPORT extern "C" __attribute__((visibility("default")))

#ifndef AXPY_ELF_PATH
#error "AXPY_ELF_PATH must name the compiled TPC object"
#endif
__asm__(".section .rodata\n.balign 64\n.global tm_e1_axpy_elf_start\ntm_e1_axpy_elf_start:\n.incbin \"" AXPY_ELF_PATH
        "\"\n.global tm_e1_axpy_elf_end\ntm_e1_axpy_elf_end:\n.previous\n");
extern "C" const unsigned char tm_e1_axpy_elf_start[], tm_e1_axpy_elf_end[];

namespace {

const char* kGuid = "tm_e1_axpy_f32";

struct E1Params {  // must match the host side
  float alpha, beta;
  uint64_t variant;
};

struct Entry {
  uint64_t key;
  unsigned char* elf;
  uint32_t size;
};
constexpr int kMaxEntries = 256;
pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
Entry g_registry[kMaxEntries];
int g_n = 0;

}  // namespace

// Returns 0 on success, -1 when the registry is full or memory is exhausted.
TM_EXPORT int tm_e1_register(uint64_t key, const void* elf, uint32_t size) {
  unsigned char* copy = static_cast<unsigned char*>(malloc(size));
  if (!copy) return -1;
  memcpy(copy, elf, size);
  pthread_mutex_lock(&g_mu);
  int rc = 0;
  int i = 0;
  while (i < g_n && g_registry[i].key != key) ++i;
  if (i < g_n) {
    free(g_registry[i].elf);
  } else if (g_n < kMaxEntries) {
    ++g_n;
  } else {
    rc = -1;
  }
  if (rc == 0) g_registry[i] = Entry{key, copy, size};
  pthread_mutex_unlock(&g_mu);
  if (rc != 0) free(copy);
  return rc;
}

TM_EXPORT uint64_t GetLibVersion() { return 1; }

TM_EXPORT GlueCodeReturn GetKernelGuids(DeviceId deviceId, uint32_t* kernelCount, GuidInfo* guids) {
  if (deviceId != DEVICE_ID_GAUDI2) {
    *kernelCount = 0;
    return GLUE_SUCCESS;
  }
  if (guids == nullptr || *kernelCount == 0) {
    *kernelCount = 1;
    return GLUE_SUCCESS;
  }
  memset(&guids[0], 0, sizeof(GuidInfo));
  strncpy(guids[0].name, kGuid, MAX_NODE_NAME - 1);
  *kernelCount = 1;
  return GLUE_SUCCESS;
}

TM_EXPORT GlueCodeReturn GetShapeInference(DeviceId, const ShapeInferenceParams* in, ShapeInferenceOutput* out) {
  if (in->inputTensorsNr != 1 || in->outputTensorsNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  out->outputTensors[0]->geometry = in->inputTensors[0]->geometry;
  return GLUE_SUCCESS;
}

TM_EXPORT GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* params,
                                              HabanaKernelInstantiation* inst) {
  if (strcmp(params->guid.name, kGuid) != 0) return GLUE_NODE_NOT_FOUND;
  if (params->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if (params->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  if (params->nodeParams.nodeParamsSize != sizeof(E1Params) || !params->nodeParams.nodeParams)
    return GLUE_KERNEL_INVALID_SCALAR_ARGUMENT;
  const auto& x = params->inputTensors[0].geometry;
  if (x.dataType != DATA_F32 || params->outputTensors[0].geometry.dataType != DATA_F32)
    return GLUE_INCOMPATIBLE_DATA_TYPE;
  if (x.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
  const E1Params p = *static_cast<const E1Params*>(params->nodeParams.nodeParams);

  // Pick the ELF: variant 0 is the embedded build, others must have been registered.
  // Registered entries are never freed while the process runs, so the pointer stays valid.
  const unsigned char* elf = tm_e1_axpy_elf_start;
  uint32_t elf_size = uint32_t(tm_e1_axpy_elf_end - tm_e1_axpy_elf_start);
  if (p.variant != 0) {
    pthread_mutex_lock(&g_mu);
    int i = 0;
    while (i < g_n && g_registry[i].key != p.variant) ++i;
    const bool found = i < g_n;
    if (found) {
      elf = g_registry[i].elf;
      elf_size = g_registry[i].size;
    }
    pthread_mutex_unlock(&g_mu);
    if (!found) return GLUE_FAILED;
  }

  inst->indexSpaceRank = 2;
  inst->indexSpaceGeometry[0] = (x.maxSizes[0] + 63) / 64;
  inst->indexSpaceGeometry[1] = x.maxSizes[1];
  TensorAccessPattern* aps[2] = {&inst->inputTensorAccessPattern[0], &inst->outputTensorAccessPattern[0]};
  for (TensorAccessPattern* ap : aps) {
    ap->allRequired = 0;
    ap->mapping[0] = {0, 64.f, 0.f, 63.f, false};
    ap->mapping[1] = {1, 1.f, 0.f, 0.f, false};
  }
  inst->auxiliaryTensorNr = 0;
  memcpy(&inst->kernel.scalarParams[0], &p.alpha, 4);
  memcpy(&inst->kernel.scalarParams[1], &p.beta, 4);
  inst->kernel.paramsNr = 2;
  if (inst->kernel.elfSize < elf_size) {
    inst->kernel.elfSize = elf_size;
    return GLUE_INSUFFICIENT_ELF_BUFFER;
  }
  memcpy(inst->kernel.kernelElf, elf, elf_size);
  inst->kernel.elfSize = elf_size;
  return GLUE_SUCCESS;
}

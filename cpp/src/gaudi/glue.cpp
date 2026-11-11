// Generic pass-through glue library for TPC micro-benchmarks (bench/gaudi E2-E4).
//
// One GUID, "tm_bench_f32". The host decides everything: which registered ELF to run (variant
// key), the index-space geometry and the scalar parameters travel in the node's user params.
// Every tensor is declared allRequired, so the graph compiler never slices these nodes; that is
// what CSR/gather kernels need anyway. No C++ runtime is used (see e1_glue.cpp).
#include <tpc_kernel_lib_interface.h>

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

using namespace tpc_lib_api;

#define TM_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

struct BenchParams {  // must match bench/gaudi/bench_util.hpp
  uint64_t variant;
  uint32_t rank;
  uint32_t n_scalars;
  uint64_t geometry[5];
  uint32_t scalars[32];
  uint32_t n_aux;        // auxiliary tensors, appended after the outputs in the kernel signature
  uint32_t aux_sram;     // bit i: ask the graph compiler to place aux tensor i in SRAM
  uint64_t aux_key[4];   // registered blobs (tm_bench_register_aux)
};

struct Blob {
  uint64_t key;
  void* data;
  uint64_t bytes;
  uint32_t dims;
  uint64_t sizes[5];
};
constexpr int kMaxBlobs = 64;
Blob g_blobs[kMaxBlobs];
int g_nb = 0;

struct Entry {
  uint64_t key;
  unsigned char* elf;
  uint32_t size;
};
constexpr int kMaxEntries = 1024;
pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
Entry g_registry[kMaxEntries];
int g_n = 0;

}  // namespace

TM_EXPORT int tm_bench_register(uint64_t key, const void* elf, uint32_t size) {
  unsigned char* copy = static_cast<unsigned char*>(malloc(size));
  if (!copy) return -1;
  memcpy(copy, elf, size);
  pthread_mutex_lock(&g_mu);
  int i = 0;
  while (i < g_n && g_registry[i].key != key) ++i;
  int rc = 0;
  if (i < g_n) free(g_registry[i].elf);
  else if (g_n < kMaxEntries) ++g_n;
  else rc = -1;
  if (rc == 0) g_registry[i] = Entry{key, copy, size};
  pthread_mutex_unlock(&g_mu);
  if (rc != 0) free(copy);
  return rc;
}

// Registers a float32 constant tensor that a node can attach as an auxiliary tensor.
TM_EXPORT int tm_bench_register_aux(uint64_t key, const void* data, uint64_t bytes, uint32_t dims,
                                    const uint64_t* sizes) {
  if (dims < 1 || dims > 5) return -1;
  void* copy = malloc(bytes);
  if (!copy) return -1;
  memcpy(copy, data, bytes);
  pthread_mutex_lock(&g_mu);
  int rc = 0;
  if (g_nb < kMaxBlobs) {
    Blob& b = g_blobs[g_nb++];
    b.key = key;
    b.data = copy;
    b.bytes = bytes;
    b.dims = dims;
    for (uint32_t d = 0; d < dims; ++d) b.sizes[d] = sizes[d];
  } else {
    rc = -1;
  }
  pthread_mutex_unlock(&g_mu);
  if (rc) free(copy);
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
  strncpy(guids[0].name, "tm_bench_f32", MAX_NODE_NAME - 1);
  *kernelCount = 1;
  return GLUE_SUCCESS;
}

// Output shapes are always declared by the host; keep whatever the graph says.
TM_EXPORT GlueCodeReturn GetShapeInference(DeviceId, const ShapeInferenceParams*, ShapeInferenceOutput*) {
  return GLUE_SUCCESS;
}

TM_EXPORT GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* params,
                                              HabanaKernelInstantiation* inst) {
  if (strcmp(params->guid.name, "tm_bench_f32") != 0) return GLUE_NODE_NOT_FOUND;
  if (params->nodeParams.nodeParamsSize != sizeof(BenchParams) || !params->nodeParams.nodeParams)
    return GLUE_KERNEL_INVALID_SCALAR_ARGUMENT;
  const BenchParams* p = static_cast<const BenchParams*>(params->nodeParams.nodeParams);
  if (p->rank < 1 || p->rank > 5 || p->n_scalars > 32) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;

  const unsigned char* elf = nullptr;
  uint32_t elf_size = 0;
  pthread_mutex_lock(&g_mu);
  for (int i = 0; i < g_n; ++i)
    if (g_registry[i].key == p->variant) {
      elf = g_registry[i].elf;
      elf_size = g_registry[i].size;
    }
  pthread_mutex_unlock(&g_mu);
  if (!elf) return GLUE_FAILED;

  inst->indexSpaceRank = p->rank;
  for (uint32_t d = 0; d < p->rank; ++d) inst->indexSpaceGeometry[d] = p->geometry[d];
  for (uint32_t t = 0; t < params->inputTensorNr; ++t) inst->inputTensorAccessPattern[t].allRequired = 1;
  for (uint32_t t = 0; t < params->outputTensorNr; ++t) inst->outputTensorAccessPattern[t].allRequired = 1;
  // Auxiliary tensors: the graph compiler first asks for sizes (no buffer), then supplies buffers
  // that the glue fills with the registered constant data.
  if (p->n_aux > 4) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  bool need_more = false;
  for (uint32_t a = 0; a < p->n_aux; ++a) {
    const Blob* b = nullptr;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_nb; ++i)
      if (g_blobs[i].key == p->aux_key[a]) b = &g_blobs[i];
    pthread_mutex_unlock(&g_mu);
    if (!b) return GLUE_FAILED;
    AuxTensor& at = inst->auxiliaryTensors[a];
    memset(&at.geometry, 0, sizeof(at.geometry));
    at.geometry.dims = b->dims;
    for (uint32_t d = 0; d < b->dims; ++d) at.geometry.maxSizes[d] = at.geometry.minSizes[d] = b->sizes[d];
    at.geometry.dataType = DATA_F32;
    at.sramAlloc = (p->aux_sram >> a) & 1u;
    at.noInit = 0;
    if (at.pData == nullptr || at.bufferSize < b->bytes) {
      at.bufferSize = b->bytes;
      need_more = true;
    } else {
      memcpy(at.pData, b->data, b->bytes);
      at.bufferSize = b->bytes;
    }
  }
  inst->auxiliaryTensorNr = p->n_aux;
  if (need_more) return GLUE_INSUFFICIENT_AUX_BUFFER_SIZE;
  for (uint32_t i = 0; i < p->n_scalars; ++i) inst->kernel.scalarParams[i] = p->scalars[i];
  inst->kernel.paramsNr = p->n_scalars;
  if (inst->kernel.elfSize < elf_size) {
    inst->kernel.elfSize = elf_size;
    return GLUE_INSUFFICIENT_ELF_BUFFER;
  }
  memcpy(inst->kernel.kernelElf, elf, elf_size);
  inst->kernel.elfSize = elf_size;
  return GLUE_SUCCESS;
}

// The engine's CUDA runtime stand-in (scripts/cuda_stub) plus the runtime API and vector types the
// dispersion sources use, for a clang syntax check without the CUDA toolkit
// (cpp/dispersion/tools/check_cuda_syntax.sh). Declarations only; not a substitute for an nvcc build.
#pragma once
#include "../../../../scripts/cuda_stub/cuda_runtime.h"

#define CUDART_VERSION 12000

struct int4 { int x, y, z, w; };
__host__ __device__ inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
struct double4 { double x, y, z, w; };

typedef struct CUmemPoolHandle_st* cudaMemPool_t;
typedef struct CUevent_st* cudaEvent_t;
enum cudaMemAllocationType { cudaMemAllocationTypePinned = 1 };
enum cudaMemLocationType { cudaMemLocationTypeDevice = 1 };
enum cudaMemAllocationHandleType { cudaMemHandleTypeNone = 0 };
enum cudaMemPoolAttr { cudaMemPoolAttrReleaseThreshold = 4 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
struct cudaMemLocation { cudaMemLocationType type; int id; };
struct cudaMemPoolProps {
  cudaMemAllocationType allocType;
  cudaMemAllocationHandleType handleTypes;
  cudaMemLocation location;
  void* win32SecurityAttributes;
  size_t maxSize;
  unsigned short usage;
  unsigned char reserved[54];
};
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount; size_t totalGlobalMem; };
#define cudaStreamNonBlocking 0x01
#define cudaEventDisableTiming 0x02

cudaError_t cudaGetDevice(int*);
cudaError_t cudaGetDeviceCount(int*);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
const char* cudaGetErrorName(cudaError_t);
cudaError_t cudaMemGetInfo(size_t*, size_t*);
cudaError_t cudaMallocHost(void**, size_t);
template <class T> cudaError_t cudaMallocHost(T** p, size_t n) { return cudaMallocHost((void**)p, n); }
cudaError_t cudaFreeHost(void*);
cudaError_t cudaFreeAsync(void*, cudaStream_t);
cudaError_t cudaMallocFromPoolAsync(void**, size_t, cudaMemPool_t, cudaStream_t);
template <class T> cudaError_t cudaMallocFromPoolAsync(T** p, size_t n, cudaMemPool_t m, cudaStream_t s) {
  return cudaMallocFromPoolAsync((void**)p, n, m, s);
}
cudaError_t cudaMemPoolCreate(cudaMemPool_t*, const cudaMemPoolProps*);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void*);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0);
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);

__device__ unsigned long long atomicOr(unsigned long long*, unsigned long long);
__device__ unsigned long long atomicMax(unsigned long long*, unsigned long long);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ double atomicAdd(double*, double);
__device__ int atomicAdd(int*, int);
__device__ long long __double_as_longlong(double);
__device__ bool isfinite(double);
__device__ unsigned long long atomicMin(unsigned long long*, unsigned long long);
__device__ int atomicMin(int*, int);
__device__ int atomicMax(int*, int);
__device__ unsigned atomicOr(unsigned*, unsigned);
__device__ unsigned atomicAdd(unsigned*, unsigned);
__device__ long long atomicAdd(long long*, long long);
template <class T> __device__ T __shfl_down_sync(unsigned, T, unsigned, int = 32);
template <class T> __device__ T __shfl_xor_sync(unsigned, T, int, int = 32);
template <class T> __device__ T __shfl_sync(unsigned, T, int, int = 32);
template <class T> __device__ T __ldg(const T*);
__device__ unsigned __ballot_sync(unsigned, int);
__device__ int __popc(unsigned);
__device__ void __syncthreads();
__device__ void __syncwarp(unsigned = 0xffffffffu);
__device__ double fmin(double, double);
__device__ double fmax(double, double);
__device__ double erf(double);
__device__ double erfc(double);
__device__ double rsqrt(double);
__device__ double log(double);
__device__ double floor(double);
__device__ int min(int, int);
__device__ int max(int, int);
__device__ long long min(long long, long long);
__device__ long long max(long long, long long);
__device__ double min(double, double);
__device__ double max(double, double);
// The engine stub's enums are closed; extra enumerators are spelled as casts.
#define cudaDevAttrKernelExecTimeout static_cast<cudaDeviceAttr>(17)
#define cudaDevAttrMultiProcessorCount static_cast<cudaDeviceAttr>(16)
#define cudaDevAttrCooperativeLaunch static_cast<cudaDeviceAttr>(95)
__device__ double fma(double, double, double);
__device__ double ceil(double);
__device__ double round(double);
__device__ double nearbyint(double);
__device__ double rint(double);
__device__ double cbrt(double);
__device__ double expm1(double);
__device__ double log1p(double);
__device__ double copysign(double, double);
__device__ bool isnan(double);
__device__ bool isinf(double);
__host__ __device__ double __dmul_rn(double, double);
__host__ __device__ double __dadd_rn(double, double);
__host__ __device__ double __dsub_rn(double, double);
__host__ __device__ double __fma_rn(double, double, double);
__device__ double __longlong_as_double(long long);
__device__ int __ffs(unsigned);
__device__ int __clz(unsigned);

// Diagnostic for the masked left-endpoint codec. One warp reads 32 adjacent columns.
// Compile with nvcc -std=c++17 -O3 -arch=sm_100 -shared -Xcompiler -fPIC decode.cu -o decode.so
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct Descriptor {
  unsigned mask, start;
  float scale;
};
static_assert(sizeof(Descriptor) == 12);

template <bool Packed, bool Check>
__global__ void evaluate(int count, int rows, int groups, const float4* __restrict__ table,
                         const float2* __restrict__ ab, const Descriptor* __restrict__ index,
                         const unsigned* __restrict__ cd, float2* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int lane = threadIdx.x & 31;
  const int block = i >> 5;
  // All column groups of an edge sample the same row and the same offset.
  const unsigned edge = unsigned(block / groups);
  const unsigned hash = edge * 2654435769u;
  const int g = Check ? block : int(__umulhi(hash, unsigned(rows))) * groups + block % groups;
  float a, b, c, d;
  if constexpr (Packed) {
    const Descriptor desc = index[g];
    const float2 p = ab[g * 32 + lane];
    a = p.x;
    b = p.y;
    const unsigned bit = 1u << lane;
    const unsigned start = desc.start + 2 * lane - __popc(desc.mask & (bit - 1u));
    const unsigned first = cd[start];
    if (desc.mask & bit) {
      const __half2 v = __halves2half2(__ushort_as_half(first & 65535u), __ushort_as_half(first >> 16));
      const float2 q = __half22float2(v);
      c = q.x * desc.scale;
      d = q.y * desc.scale;
    } else {
      c = __uint_as_float(first);
      d = __uint_as_float(cd[start + 1]);
    }
  } else {
    const float4 p = table[g * 32 + lane];
    a = p.x;
    b = p.y;
    c = p.z;
    d = p.w;
  }
  const float t = float(hash & 1023u) / 1024.f;
  out[i] = Check ? make_float2(c, d) : make_float2(a + t * (b + t * (c + t * d)), b + t * (2*c + t*3*d));
}

extern "C" int launch(int mode, int count, int rows, int groups, const float4* table, const float2* ab,
                      const Descriptor* index, const unsigned* cd, float2* out, cudaStream_t stream) {
  if (count <= 0 || rows <= 0 || groups <= 0 || (count % 32)) return int(cudaErrorInvalidValue);
  const int blocks = (count + 255) / 256;
  if (mode == 0)
    evaluate<false, false><<<blocks, 256, 0, stream>>>(count, rows, groups, table, ab, index, cd, out);
  else if (mode == 1)
    evaluate<true, false><<<blocks, 256, 0, stream>>>(count, rows, groups, table, ab, index, cd, out);
  else if (mode == 2 && count == rows * groups * 32)
    evaluate<true, true><<<blocks, 256, 0, stream>>>(count, rows, groups, table, ab, index, cd, out);
  else
    return int(cudaErrorInvalidValue);
  return int(cudaGetLastError());
}

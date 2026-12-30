#pragma once
// Packed-weight small-GEMM kernel of the CPU linear layers. One call writes rows [0, m) of one block:
//
//   C[r][j] = (C[r][j] +) ((sum over sources q, in order, of sum over k = 0..K_q-1, in order, of A_q[r][k] P_q[k][j])
//                          + bias[j])
//
// Every output element is one accumulator that starts at 0 and takes the products in that fixed order (one fused
// multiply-add each where the ISA build has FMA, a multiply and an add otherwise), then the bias, then the old value
// of C when accumulating. Nothing depends on how the rows are split into calls or on where a row falls in a register
// tile, so the results are the same for any thread count and any row chunking. They differ from a BLAS GEMM at
// rounding level (another summation order, and all paths into a block summed in one accumulator).
//
// Weights are packed once (pack_panels) into column panels of kPW = kNV vectors: panel g holds rows k = 0..K-1 of
// columns [g kPW, (g + 1) kPW), contiguous, zero past the last column, so the kernel never needs a column tail.
// The micro-kernel keeps kMR rows x kNV vectors of accumulators in registers; a row tail uses the same kernel with
// fewer rows.
//
// CPU-only header (not shared with the GPU hosts); templates and inline functions instantiated per ISA module.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "turbomace/aligned_alloc.hpp"
#include "turbomace/engine.hpp"  // real
#include "simd.hpp"

namespace turbomace {
TM_PREC_BEGIN
namespace lin {

// Own vector type: 64 bytes in the v4 build (AVX-512), simd.hpp's width elsewhere (32 bytes on x86, 16 on arm64).
// With 32-byte vectors the kernel reaches the 256-bit FMA peak but OpenBLAS's AVX-512 kernels stay faster from 64
// rows on; with 64-byte vectors it is the faster at every row count measured. The rest of the v4 module keeps
// 256-bit vectors (512-bit ones are slower there); OpenBLAS already runs 512-bit FMAs in these layers.
#if defined(__AVX512F__)
#define TM_LIN_VBYTES 64
constexpr int kMR = 6, kNV = 4;  // 24 accumulators of the 32 vector registers
#elif defined(__AVX2__)
#define TM_LIN_VBYTES TM_SIMD_BYTES
constexpr int kMR = 6, kNV = 2;  // 12 accumulators of 16
#else
#define TM_LIN_VBYTES TM_SIMD_BYTES
// 12 accumulator registers either way: 32-byte vectors as pairs of SSE registers (x86 baseline), or two 16-byte
// vectors per row (arm64, 12 of its 32 registers). The results do not depend on the tile shape (see above).
constexpr int kMR = 6, kNV = TM_SIMD_BYTES == 16 ? 2 : 1;
#endif
typedef real V __attribute__((vector_size(TM_LIN_VBYTES)));
typedef real VU __attribute__((vector_size(TM_LIN_VBYTES), aligned(sizeof(real)), may_alias));
constexpr int kW = TM_LIN_VBYTES / int(sizeof(real));  // lanes per vector
constexpr int kPW = kNV * kW;                          // columns per panel
constexpr int kHalf = kNV == 4 ? 2 : kNV;              // vectors of the tile for a panel at most half full
constexpr int kMaxSrc = 16;    // sources (paths) per written block the kernel takes

using Packed = std::vector<real, AlignedAlloc<real>>;

inline int64_t n_panels(int64_t n) { return (n + kPW - 1) / kPW; }

// Pack the K x n matrix B (B[k][j] = src[k * sk + j * sj]) into panels: forward weights W[mi, mo] are
// (sk, sj) = (mo, 1), the transposed weights of the backward pass (B = W^T, K = mo, n = mi) are (1, mo).
inline void pack_panels(const real* src, int64_t K, int64_t n, int64_t sk, int64_t sj, Packed& out) {
  const int64_t np = n_panels(n);
  out.assign(size_t(np * K * kPW), real(0));
  for (int64_t g = 0; g < np; ++g)
    for (int64_t k = 0; k < K; ++k) {
      real* d = out.data() + (g * K + k) * kPW;
      for (int64_t c = 0; c < kPW && g * kPW + c < n; ++c) d[c] = src[k * sk + (g * kPW + c) * sj];
    }
}
// a bias row padded with zeros to whole panels
inline void pack_bias(const real* b, int64_t n, Packed& out) {
  out.assign(size_t(n_panels(n) * kPW), real(0));
  std::copy(b, b + n, out.begin());
}

struct Src {
  const real* A;  // row 0 of this call
  int64_t lda;
  const real* P;  // packed panels (pack_panels)
  int64_t K;
};

__attribute__((always_inline)) inline V vload(const real* p) { return *reinterpret_cast<const VU*>(p); }
__attribute__((always_inline)) inline void vstore(real* p, V x) { *reinterpret_cast<VU*>(p) = x; }
// one broadcast instruction from a vector initialiser (simd::splat's element loop compiles to a chain of inserts)
template <size_t... I>
__attribute__((always_inline)) inline V bcast_(real x, std::index_sequence<I...>) {
  return V{((void)I, x)...};
}
__attribute__((always_inline)) inline V bcast(real x) { return bcast_(x, std::make_index_sequence<kW>{}); }
// Keep a loaded weight vector in a register (GCC, x86 with AVX; elsewhere a no-op): for tiles of 2 and 3 rows GCC
// otherwise folds the load into every FMA as a memory operand and the loop becomes load-bound (2 rows took 2.6x the
// time of 1 row in the v4 microbenchmark). Only there: on larger tiles of the v3 build it cost 5-10%.
__attribute__((always_inline)) inline V keep(V x) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__AVX__)
  __asm__("" : "+v"(x));
#endif
  return x;
}

// MR rows x one panel (columns [j0, j0 + kPW), nj of them inside C), or its first NV vectors when nj fits in them
template <int MR, int NV = kNV>
__attribute__((always_inline)) inline void tile(const Src* s, int ns, int64_t r0, int64_t g, int64_t nj,
                                               const real* bias, real* __restrict C, int64_t ldc, bool acc,
                                               bool pf = false) {
  if (pf)  // fetch the tile's output lines for writing while its products run (see gemm)
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < NV; ++v) __builtin_prefetch(C + (r0 + r) * ldc + g * kPW + v * kW, 1, 3);
  V a[MR][NV];
  for (int r = 0; r < MR; ++r)
    for (int v = 0; v < NV; ++v) a[r][v] = V{};
  for (int q = 0; q < ns; ++q) {
    const int64_t K = s[q].K, lda = s[q].lda;
    const real* __restrict A = s[q].A + r0 * lda;
    const real* __restrict P = s[q].P + g * K * kPW;
    for (int64_t k = 0; k < K; ++k) {
      V b[NV];
      for (int v = 0; v < NV; ++v) b[v] = MR <= 3 ? keep(vload(P + k * kPW + v * kW)) : vload(P + k * kPW + v * kW);
      for (int r = 0; r < MR; ++r) {
        const V x = bcast(A[r * lda + k]);
        for (int v = 0; v < NV; ++v) a[r][v] = a[r][v] + x * b[v];
      }
    }
  }
  if (bias)
    for (int v = 0; v < NV; ++v) {
      const V bv = vload(bias + g * kPW + v * kW);
      for (int r = 0; r < MR; ++r) a[r][v] = a[r][v] + bv;
    }
  const int64_t j0 = g * kPW;
  if (nj == NV * kW) {
    for (int r = 0; r < MR; ++r) {
      real* c = C + (r0 + r) * ldc + j0;
      for (int v = 0; v < NV; ++v) {
        if (acc)
          vstore(c + v * kW, vload(c + v * kW) + a[r][v]);
        else
          vstore(c + v * kW, a[r][v]);
      }
    }
  } else {  // the last panel of a block whose width is not a whole panel: the same sums, stored lane by lane
    for (int r = 0; r < MR; ++r) {
      real* c = C + (r0 + r) * ldc + j0;
      for (int64_t j = 0; j < nj; ++j) {
        const real t = a[r][j / kW][j % kW];
        c[j] = acc ? c[j] + t : t;
      }
    }
  }
}

template <int MR, int NV = kNV>
__attribute__((noinline)) void tile_rows(const Src* s, int ns, int64_t r0, int64_t g, int64_t nj, const real* bias,
                                         real* C, int64_t ldc, bool acc, bool pf = false) {
  tile<MR, NV>(s, ns, r0, g, nj, bias, C, ldc, acc, pf);
}
template <int... R>
inline void tail(int mr, const Src* s, int ns, int64_t r0, int64_t g, int64_t nj, const real* bias, real* C,
                 int64_t ldc, bool acc, std::integer_sequence<int, R...>) {
  ((mr == R + 1 ? tile_rows<R + 1>(s, ns, r0, g, nj, bias, C, ldc, acc) : void()), ...);
}
inline bool lin_prefetch() {  // TM_LIN_PREFETCH=0: no write prefetch (for comparisons)
  static const bool on = [] {
    const char* s = std::getenv("TM_LIN_PREFETCH");
    return !(s && *s == '0');
  }();
  return on;
}

constexpr int64_t kMC = 4 * kMR;       // rows per block of gemm
constexpr int64_t kMCWide = 16 * kMR;  // rows per block when the packed weights exceed kWideBytes
constexpr int64_t kWideBytes = int64_t(1) << 20;

// C[0..m)[0..n) of one block from ns sources (bias: pack_bias row or null; acc: add to C instead of storing).
// Rows are taken in blocks of kMC so that the A rows of a block stay in L1 across the panels. Every panel of the
// packed weights is read once per block of rows, so weights larger than L2 (the attention edge MLP's 256 x 1280
// output layer and its transpose, 2.6 MB in fp64) are streamed from L3 once per kMC rows; above kWideBytes the blocks
// are kMCWide rows (fewer passes over the weights; kMC-row blocks stay faster for weights up to 512 KB). Only the
// order in which tiles are visited changes: every output element takes the same operations, so the bits are the same.
inline void gemm(const Src* s, int ns, int64_t m, int64_t n, const real* bias, real* C, int64_t ldc, bool acc) {
  if (ns == 0) {  // a block no path writes (a skip connection's higher-l outputs): zeros (+ bias), no products
    // The values the tiles would store: each accumulator starts at +0, takes the bias, then is added to C or stored.
    // Through the tiles this cost a call, an accumulator spill and a write-back per 6 x kPW tile (MACE-MP-0's
    // layer-1 skip, 384 of its 512 output columns: the op took 3x as long as with OpenBLAS on Grace).
    for (int64_t r = 0; r < m; ++r) {
      real* c = C + r * ldc;
      for (int64_t j = 0; j < n; ++j) {
        const real t = bias ? real(0) + bias[j] : real(0);
        c[j] = acc ? c[j] + t : t;
      }
    }
    return;
  }
  const int64_t np = n_panels(n);
  int64_t wbytes = 0;
  for (int q = 0; q < ns; ++q) wbytes += s[q].K * np * kPW * int64_t(sizeof(real));
  const int64_t mc = wbytes > kWideBytes ? kMCWide : kMC;
  // Wide blocks also prefetch each tile's output lines for writing at the tile's start (TM_LIN_PREFETCH=0: not):
  // the edge MLP's output layer writes [E, 1280] rows far larger than the caches, and its 6 x kPW tiles stalled on
  // the stores' cache misses after only 256 products each (that layer in the att128 model at 320 atoms, Ice
  // Lake v4, one thread: fp64 57 -> 62 GFLOP/s, fp32 122 -> 135; +13% at 16 threads). Values are untouched: the
  // same bits.
  const bool pf = mc == kMCWide && lin_prefetch();
  for (int64_t m0 = 0; m0 < m; m0 += mc) {
    const int64_t m1 = std::min(m, m0 + mc);
    for (int64_t g = 0; g < np; ++g) {
      const int64_t nj = std::min<int64_t>(kPW, n - g * kPW);
      int64_t r = m0;
      // A last panel of at most half its width (96 columns in fp32 with AVX-512: 64 + 32) takes half the vectors and
      // twice the rows: as many accumulators, and no products with the panel's empty half. The same sums, so the same
      // bits.
      if (kHalf < kNV && nj <= kPW / 2)
        for (; r + 2 * kMR <= m1; r += 2 * kMR) tile_rows<2 * kMR, kHalf>(s, ns, r, g, nj, bias, C, ldc, acc, pf);
      for (; r + kMR <= m1; r += kMR) tile_rows<kMR>(s, ns, r, g, nj, bias, C, ldc, acc, pf);
      if (r < m1) tail(int(m1 - r), s, ns, r, g, nj, bias, C, ldc, acc, std::make_integer_sequence<int, kMR - 1>{});
    }
  }
}

}  // namespace lin
TM_PREC_END
}  // namespace turbomace

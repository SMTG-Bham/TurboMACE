// Standalone timing harness (#501): 3xTF32 linear Y[M, N] = X[M, K] W[K, N] on the tensor cores.
//   ref : the k_lin_tc2 scheme of main (cuda_node_ops.cu): 128 x 64 CTA tile, 8 warps of 32 x 32, K chunks of 32
//         through a two-stage cp.async pipeline of A and B in shared memory, split hi/lo in the kernel.
//   pers: persistent CTAs (one column block each), W's column block pre-split into hi/lo B fragments resident in shared
//         memory (K x 64 x 8 B: 64 KB at K = 128), A fragments read straight from global memory in a permuted k order
//         (a thread's float4 of A feeds four k8 steps), no A shared memory and no per-stage barrier. Variants: PF = 1
//         prefetches the next k32 chunk of A into registers; MINB = CTAs per SM in __launch_bounds__.
// Both sum the same products per output (three MMAs per k8 into a fresh fragment, then one add, k8 steps ascending);
// the permutation regroups which k go into one MMA, so the two agree to rounding, not bit for bit.
// nvcc -O3 -arch=sm_80 -std=c++17 lt.cu -o lt && ./lt [M] [K] [N] [reps]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)

__device__ __forceinline__ unsigned tf32i(float x) { return (__float_as_uint(x) + 0x1000u) & 0xffffe000u; }
__device__ __forceinline__ void split_i(float x, unsigned& hi, unsigned& lo) {
  hi = tf32i(x);
  lo = tf32i(x - __uint_as_float(hi));
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const unsigned d = unsigned(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(ok ? 16 : 0));
}

// ---------------------------------------------------------------- reference (k_lin_tc2 of main, one segment)
constexpr int T2M = 128, T2N = 64, T2K = 32, T2AS = T2K + 4, T2BS = T2N + 8, T2THREADS = 256;
constexpr int T2A_FLOATS = T2M * T2AS, T2B_FLOATS = T2K * T2BS;
constexpr int T2_SMEM = 4 * 2 * (T2A_FLOATS + T2B_FLOATS);

__global__ void __launch_bounds__(T2THREADS, 2) k_ref(const float* __restrict__ X, const float* __restrict__ Wt,
                                                       float* __restrict__ Y, int rows, int K, int cols) {
  constexpr int MT = 2, NT = 4, ST = 2;
  extern __shared__ __align__(16) float sm2[];
  float* As = sm2;
  float* Bs = sm2 + ST * T2A_FLOATS;
  const int b = int(blockIdx.x);
  const int tiles_n = (cols + T2N - 1) / T2N;
  const int r0 = b / tiles_n * T2M, c0 = b % tiles_n * T2N;
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const int nst = (K + T2K - 1) / T2K;
  float acc[MT][NT][4] = {};
  int lk = 0;
  auto issue = [&](int buf) {
    float* Ad = As + buf * T2A_FLOATS;
    float* Bd = Bs + buf * T2B_FLOATS;
#pragma unroll
    for (int j = 0; j < T2M * 8 / T2THREADS; ++j) {
      const int idx = tid + T2THREADS * j, row = idx >> 3, kv = (idx & 7) * 4, k = lk + kv;
      const bool ok = r0 + row < rows && k < K;
      cp16(&Ad[row * T2AS + kv], ok ? X + int64_t(r0 + row) * K + k : X, ok);
    }
#pragma unroll
    for (int j = 0; j < T2K * T2N / 4 / T2THREADS; ++j) {
      const int idx = tid + T2THREADS * j, kk = idx >> 4, cv = (idx & 15) * 4, k = lk + kk, c = c0 + cv;
      const bool ok = k < K && c < cols;
      cp16(&Bd[kk * T2BS + cv], ok ? Wt + int64_t(k) * cols + c : Wt, ok);
    }
    lk += T2K;
  };
  for (int s = 0; s < ST - 1; ++s) {
    if (s < nst) issue(s);
    asm volatile("cp.async.commit_group;");
  }
  for (int s = 0; s < nst; ++s) {
    asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2));
    __syncthreads();
    if (s + ST - 1 < nst) issue((s + ST - 1) % ST);
    asm volatile("cp.async.commit_group;");
    const float* A = As + (s % ST) * T2A_FLOATS;
    const float* B = Bs + (s % ST) * T2B_FLOATS;
#pragma unroll
    for (int kb = 0; kb < T2K; kb += 8) {
      unsigned ah[MT][4], al[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int rb = (wm * 32 + mt * 16 + g) * T2AS + kb + t;
        split_i(A[rb], ah[mt][0], al[mt][0]);
        split_i(A[rb + 8 * T2AS], ah[mt][1], al[mt][1]);
        split_i(A[rb + 4], ah[mt][2], al[mt][2]);
        split_i(A[rb + 8 * T2AS + 4], ah[mt][3], al[mt][3]);
      }
      unsigned bh[NT][2], bl[NT][2];
      float tmp[MT][NT][4];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = wn * 32 + nt * 8 + g;
        split_i(B[(kb + t) * T2BS + n], bh[nt][0], bl[nt][0]);
        split_i(B[(kb + t + 4) * T2BS + n], bh[nt][1], bl[nt][1]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int q = 0; q < 4; ++q) tmp[mt][nt][q] = 0.f;
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], al[mt], bh[nt][0], bh[nt][1]);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], ah[mt], bl[nt][0], bl[nt][1]);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], ah[mt], bh[nt][0], bh[nt][1]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[mt][nt][q] += tmp[mt][nt][q];
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = c0 + wn * 32 + nt * 8 + 2 * t;
      if (col >= cols) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + wm * 32 + mt * 16 + g + 8 * h;
        if (row >= rows) continue;
        *reinterpret_cast<float2*>(Y + int64_t(row) * cols + col) = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
      }
    }
}

// ---------------------------------------------------------------- persistent, B resident, A from global
// B fragment of k8 step s (global), n8 tile j (of the 8 in the 64-column block), lane (g, t): {hi b0, hi b1, lo b0, lo b1}
// with b0 = W[k0 + 4t + q][c0 + 8j + g], b1 = W[k0 + 16 + 4t + q][...], k0 = 32 (s / 4), q = s % 4: the k permutation
// that lets one float4 of A at k0 + 4t (and one at k0 + 16 + 4t) supply a thread's A values for the four steps q.
template <int PF, int MINB>
__global__ void __launch_bounds__(256, MINB) k_pers(const float* __restrict__ X, const float* __restrict__ Wt,
                                                     float* __restrict__ Y, int rows, int K, int cols) {
  constexpr int MT = 2, NT = 4;
  extern __shared__ __align__(16) uint4 bfrag[];  // [K/8][8][32]
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const int c0 = int(blockIdx.y) * 64;
  const int nsteps = K / 8;
  for (int i = tid; i < nsteps * 8 * 32; i += 256) {
    const int s = i / 256, j = (i / 32) % 8, ln = i % 32, gg = ln >> 2, tt = ln & 3;
    const int k0 = 32 * (s / 4), q = s % 4, c = c0 + 8 * j + gg;
    const float w0 = c < cols ? Wt[int64_t(k0 + 4 * tt + q) * cols + c] : 0.f;
    const float w1 = c < cols ? Wt[int64_t(k0 + 16 + 4 * tt + q) * cols + c] : 0.f;
    unsigned h0, l0, h1, l1;
    split_i(w0, h0, l0);
    split_i(w1, h1, l1);
    bfrag[i] = make_uint4(h0, h1, l0, l1);
  }
  __syncthreads();
  const int nrb = (rows + 127) / 128;
  for (int rb = int(blockIdx.x); rb < nrb; rb += int(gridDim.x)) {
    const int r0 = rb * 128 + wm * 32;
    float acc[MT][NT][4] = {};
    float4 ra[MT][2][2], rn[MT][2][2];  // [mt][row half][k half]
    auto load = [&](float4 (&d)[MT][2][2], int k0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + mt * 16 + g + 8 * h;
          const float* p = X + int64_t(row < rows ? row : 0) * K + k0 + 4 * t;
          d[mt][h][0] = __ldg(reinterpret_cast<const float4*>(p));
          d[mt][h][1] = __ldg(reinterpret_cast<const float4*>(p + 16));
        }
    };
    load(ra, 0);
    for (int k0 = 0; k0 < K; k0 += 32) {
      if (PF && k0 + 32 < K) load(rn, k0 + 32);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        unsigned ah[MT][4], al[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const float* a00 = reinterpret_cast<const float*>(&ra[mt][0][0]);
          const float* a10 = reinterpret_cast<const float*>(&ra[mt][1][0]);
          const float* a01 = reinterpret_cast<const float*>(&ra[mt][0][1]);
          const float* a11 = reinterpret_cast<const float*>(&ra[mt][1][1]);
          split_i(a00[q], ah[mt][0], al[mt][0]);
          split_i(a10[q], ah[mt][1], al[mt][1]);
          split_i(a01[q], ah[mt][2], al[mt][2]);
          split_i(a11[q], ah[mt][3], al[mt][3]);
        }
        const int s = k0 / 8 + q;
        uint4 bf[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) bf[nt] = bfrag[(s * 8 + wn * 4 + nt) * 32 + lane];
        float tmp[MT][NT][4] = {};
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], al[mt], bf[nt].x, bf[nt].y);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], ah[mt], bf[nt].z, bf[nt].w);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma(tmp[mt][nt], ah[mt], bf[nt].x, bf[nt].y);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) acc[mt][nt][qq] += tmp[mt][nt][qq];
      }
      if (PF) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            ra[mt][h][0] = rn[mt][h][0];
            ra[mt][h][1] = rn[mt][h][1];
          }
      } else if (k0 + 32 < K) {
        load(ra, k0 + 32);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int col = c0 + wn * 32 + nt * 8 + 2 * t;
        if (col >= cols) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + mt * 16 + g + 8 * h;
          if (row >= rows) continue;
          *reinterpret_cast<float2*>(Y + int64_t(row) * cols + col) =
              make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        }
      }
  }
}

int main(int argc, char** argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 1630000, K = argc > 2 ? atoi(argv[2]) : 128, N = argc > 3 ? atoi(argv[3]) : 128;
  const int reps = argc > 4 ? atoi(argv[4]) : 20;
  if (K % 32 || N % 64) {
    fprintf(stderr, "K must be a multiple of 32 and N of 64\n");
    return 1;
  }
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(size_t(M) * K), w(size_t(K) * N);
  for (auto& v : x) v = nd(rng);
  for (auto& v : w) v = nd(rng) / std::sqrt(float(K));
  float *dx, *dw, *dy0, *dy1;
  CK(cudaMalloc(&dx, x.size() * 4));
  CK(cudaMalloc(&dw, w.size() * 4));
  CK(cudaMalloc(&dy0, size_t(M) * N * 4));
  CK(cudaMalloc(&dy1, size_t(M) * N * 4));
  CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  int nsm = 0;
  CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::vector<double> ref_rows;
  auto check = [&](float* dy, const char* name) {
    std::vector<float> y(size_t(M) * N);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int r = 0; r < M; r += std::max(1, M / 997))
      for (int c = 0; c < N; ++c) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += double(x[size_t(r) * K + k]) * w[size_t(k) * N + c];
        worst = std::max(worst, std::abs(y[size_t(r) * N + c] - s) / (1.0 + std::abs(s)));
      }
    printf("  %-28s max error vs fp64 %.2e\n", name, worst);
  };
  auto timeit = [&](auto launch, const char* name, float* dy) {
    launch();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int i = 0; i < reps; ++i) {
      CK(cudaEventRecord(e0));
      launch();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float t = 0;
      CK(cudaEventElapsedTime(&t, e0, e1));
      ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const double flop = 3.0 * 2.0 * double(M) * K * N;
    printf("%-30s median %.3f ms  min %.3f ms  (%.1f TFLOP/s of 3xTF32 MMA work)\n", name, ms[ms.size() / 2], ms[0],
           flop / (ms[ms.size() / 2] * 1e-3) / 1e12);
    check(dy, name);
  };
  printf("M %d  K %d  N %d  SMs %d\n", M, K, N, nsm);
  CK(cudaFuncSetAttribute(k_ref, cudaFuncAttributeMaxDynamicSharedMemorySize, T2_SMEM));
  const int ncta_ref = ((M + T2M - 1) / T2M) * (N / T2N);
  timeit([&] { k_ref<<<ncta_ref, T2THREADS, T2_SMEM>>>(dx, dw, dy0, M, K, N); }, "ref (k_lin_tc2 scheme)", dy0);
  const int smem = (K / 8) * 8 * 32 * 16;
  auto pers = [&](auto kern, int ctas_per_sm, const char* name) {
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int occ = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem));
    const int per = std::max(1, std::min(occ, ctas_per_sm));
    const dim3 grid(unsigned(std::max(1, nsm * per / (N / 64))), unsigned(N / 64));
    cudaFuncAttributes fa;
    CK(cudaFuncGetAttributes(&fa, kern));
    char label[96];
    snprintf(label, sizeof label, "%s (%d regs, %d CTA/SM)", name, fa.numRegs, per);
    timeit([&] { kern<<<grid, 256, smem>>>(dx, dw, dy1, M, K, N); }, label, dy1);
  };
  pers(k_pers<1, 1>, 1, "pers PF=1 minb=1");
  pers(k_pers<1, 2>, 2, "pers PF=1 minb=2");
  pers(k_pers<0, 2>, 2, "pers PF=0 minb=2");
  pers(k_pers<0, 1>, 1, "pers PF=0 minb=1");
  return 0;
}

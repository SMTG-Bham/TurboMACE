// CUDA FourierD3: the steps of fd3_host.cpp as kernels on one stream, with cuFFT for the transforms.
// Spreading adds with fp64 atomics (results agree with the host to rounding, not bit for bit across runs); every
// reduction is in a fixed order.

#include <cuda_runtime.h>
#include <cufft.h>

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "fd3_host_impl.hpp"
#include "fd3_math.hpp"
#include "turbomace/fourier_d3.hpp"

namespace turbomace {

namespace {

using namespace fd3;

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("FourierD3 CUDA: ") + what + ": " + cudaGetErrorString(err));
}
void check(cufftResult err, const char* what) {
  if (err != CUFFT_SUCCESS) throw std::runtime_error(std::string("FourierD3 cuFFT: ") + what + " failed (" +
                                                     std::to_string(static_cast<int>(err)) + ")");
}

template <class T>
struct DeviceBuffer {
  T* ptr = nullptr;
  std::size_t count = 0;
  void reserve(std::size_t n) {
    if (n <= count) return;
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    check(cudaMalloc(&ptr, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    count = n;
  }
  void upload(const T* host, std::size_t n) {
    reserve(n);
    if (n) check(cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  ~DeviceBuffer() {
    if (ptr) cudaFree(ptr);
  }
};

struct Geometry {  // host metadata passed by value to the kernels
  double cell[9], inv[9], invb[9];
  int nb[3], range[3];
  int mesh[3], half, order, species, rank;
  double rcut_b, rc2;
};

constexpr int kThreads = 256;

inline unsigned blocks_for(long long n) { return static_cast<unsigned>(std::max<long long>(1, (n + kThreads - 1) / kThreads)); }

__device__ inline int floor_div(int a, int b) { return static_cast<int>(floor(double(a) / b)); }

// fixed-order warp reduction: lane 0 receives the sum
__device__ inline double warp_sum(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// ------------------------------------------------------------------------------------------------ positions, bins
__global__ void k_wrap(Geometry g, long long n, const double* __restrict__ positions, const int* __restrict__ idx,
                       double* __restrict__ pos, double* __restrict__ frac, int* __restrict__ image,
                       int* __restrict__ key, int* __restrict__ value) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long long src = idx ? idx[i] : i;
  double p[3];
  for (int c = 0; c < 3; ++c) pos[3 * i + c] = p[c] = positions[3 * src + c];
  int b[3];
  for (int a = 0; a < 3; ++a) {
    const double f = p[0] * g.inv[a] + p[1] * g.inv[3 + a] + p[2] * g.inv[6 + a];
    const double fl = floor(f);
    double w = f - fl;
    int img = static_cast<int>(fl);
    if (w >= 1.0) w = 0.0, ++img;
    image[3 * i + a] = img;
    frac[3 * i + a] = f;
    b[a] = min(g.nb[a] - 1, static_cast<int>(w * g.nb[a]));
  }
  key[i] = (b[0] * g.nb[1] + b[1]) * g.nb[2] + b[2];
  value[i] = static_cast<int>(i);
}

__global__ void k_bin_start(int nbins, long long n, const int* __restrict__ keys, int* __restrict__ start) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b > nbins) return;
  long long lo = 0, hi = n;  // first sorted position with key >= b
  while (lo < hi) {
    const long long mid = (lo + hi) / 2;
    if (keys[mid] < b) lo = mid + 1;
    else hi = mid;
  }
  start[b] = static_cast<int>(lo);
}

struct Bins {
  const int* start;
  const int* list;
  const int* bin_of;
  const int* image;
  const double* pos;
};

// The neighbours of atom i, lanes `lane`, `lane + stride`, ... of each bin's atoms (one warp per atom: stride 32).
template <class F>
__device__ inline void neighbors(const Geometry& g, const Bins& b, long long i, int lane, int stride, F&& f) {
  const int bi = b.bin_of[i];
  const int nb1 = g.nb[1], nb2 = g.nb[2], nb0 = g.nb[0];
  const int b0 = bi / (nb1 * nb2), b1 = (bi / nb2) % nb1, b2 = bi % nb2;
  const int ni0 = b.image[3 * i], ni1 = b.image[3 * i + 1], ni2 = b.image[3 * i + 2];
  const double pi0 = b.pos[3 * i], pi1 = b.pos[3 * i + 1], pi2 = b.pos[3 * i + 2];
  for (int o0 = -g.range[0]; o0 <= g.range[0]; ++o0) {
    const int q0 = b0 + o0, s0 = floor_div(q0, nb0), c0 = q0 - s0 * nb0;
    for (int o1 = -g.range[1]; o1 <= g.range[1]; ++o1) {
      const int q1 = b1 + o1, s1 = floor_div(q1, nb1), c1 = q1 - s1 * nb1;
      for (int o2 = -g.range[2]; o2 <= g.range[2]; ++o2) {
        const int q2 = b2 + o2, s2 = floor_div(q2, nb2), c2 = q2 - s2 * nb2;
        const int bin = (c0 * nb1 + c1) * nb2 + c2;
        for (int k = b.start[bin] + lane; k < b.start[bin + 1]; k += stride) {
          const int j = b.list[k];
          const int T0 = s0 - b.image[3 * j] + ni0, T1 = s1 - b.image[3 * j + 1] + ni1,
                    T2 = s2 - b.image[3 * j + 2] + ni2;
          if (j == i && T0 == 0 && T1 == 0 && T2 == 0) continue;
          double d[3];
          const double pj[3] = {b.pos[3 * j], b.pos[3 * j + 1], b.pos[3 * j + 2]};
          const double pi[3] = {pi0, pi1, pi2};
          for (int c = 0; c < 3; ++c)
            d[c] = (pj[c] - pi[c]) + (T0 * g.cell[c] + T1 * g.cell[3 + c] + T2 * g.cell[6 + c]);
          const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
          if (r2 < g.rc2 && r2 > 0.0) f(j, d, sqrt(r2));
        }
      }
    }
  }
}

__global__ void k_cn_forward(Geometry g, Bins b, long long n, const int* __restrict__ species,
                             const double* __restrict__ rcov, double* __restrict__ theta,
                             unsigned long long* __restrict__ edges) {
  const long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32;  // one warp per atom
  const int lane = threadIdx.x & 31;
  if (i >= n) return;  // the whole warp
  const int x = species[i];
  double sum = 0.0;
  unsigned long long count = 0;
  neighbors(g, b, i, lane, 32, [&](int j, const double*, double r) {
    double f, df;
    counting(r / kBohr, rcov[x] + rcov[species[j]], g.rcut_b, &f, &df);
    sum += f;
    ++count;
  });
  sum = warp_sum(sum);
  for (int o = 16; o > 0; o >>= 1) count += __shfl_down_sync(0xffffffffu, count, o);
  if (lane == 0) {
    theta[i] = sum;
    atomicAdd(edges, count);
  }
}

// ------------------------------------------------------------------------------------------------ rank factors
__global__ void k_coefficients(Geometry g, long long n, const int* __restrict__ species,
                               const double* __restrict__ theta, const double* __restrict__ cnref,
                               const int* __restrict__ nref, const double* __restrict__ v,
                               const double* __restrict__ lam, const double* __restrict__ phi0,
                               const double* __restrict__ frac, double* __restrict__ coef,
                               double* __restrict__ dcoef, double* __restrict__ eself, long long* __restrict__ base,
                               double* __restrict__ sw, double* __restrict__ sdw) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int x = species[i], R = g.rank;
  double logit[7], w[7], dl[7];
  double top = -INFINITY;
  for (int p = 0; p < nref[x]; ++p) {
    const double d = theta[i] - cnref[x * 7 + p];
    logit[p] = -4.0 * d * d;
    dl[p] = -8.0 * d;
    top = fmax(top, logit[p]);
  }
  double total = 0.0, mean = 0.0;
  for (int p = 0; p < nref[x]; ++p) total += (w[p] = exp(logit[p] - top));
  for (int p = 0; p < nref[x]; ++p) {
    w[p] /= total;
    mean += w[p] * dl[p];
  }
  double self = 0.0;
  for (int l = 0; l < R; ++l) {
    double c = 0.0, dc = 0.0;
    for (int p = 0; p < nref[x]; ++p) {
      const double vp = v[(x * 7 + p) * R + l];
      c += w[p] * vp;
      dc += w[p] * (dl[p] - mean) * vp;
    }
    coef[i * R + l] = c;
    dcoef[i * R + l] = dc;
    self += c * c * lam[l];
  }
  eself[i] = 0.5 * (self * phi0[x]);
  for (int a = 0; a < 3; ++a) {
    const double u = frac[3 * i + a] * g.mesh[a];
    const double fl = floor(u);
    base[3 * i + a] = static_cast<long long>(fl);
    spline_weights(u - fl, g.order, sw + (3 * i + a) * g.order, sdw + (3 * i + a) * g.order);
  }
}

// ------------------------------------------------------------------------------------------------ spreading
__global__ void k_spread(Geometry g, long long n, const int* __restrict__ species, const double* __restrict__ coef,
                         const long long* __restrict__ base, const double* __restrict__ sw,
                         double* __restrict__ grid, std::size_t M) {
  const int o = g.order;
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (t >= n * o * o) return;
  const long long i = t / (o * o);
  const int k0 = static_cast<int>((t / o) % o), k1 = static_cast<int>(t % o);
  const int K0 = g.mesh[0], K1 = g.mesh[1], K2 = g.mesh[2], R = g.rank;
  const double* w0 = sw + 3 * i * o;
  const double* w1 = w0 + o;
  const double* w2 = w1 + o;
  const long long* bs = base + 3 * i;
  const std::size_t i0 = static_cast<std::size_t>(positive_mod(bs[0] - k0, K0));
  const std::size_t i1 = static_cast<std::size_t>(positive_mod(bs[1] - k1, K1));
  const double w01 = w0[k0] * w1[k1];
  const std::size_t row = (i0 * K1 + i1) * K2;
  const int x = species[i];
  for (int k2 = 0; k2 < o; ++k2) {
    const std::size_t site = row + static_cast<std::size_t>(positive_mod(bs[2] - k2, K2));
    const double w = w01 * w2[k2];
    for (int l = 0; l < R; ++l) atomicAdd(grid + std::size_t(x * R + l) * M + site, w * coef[i * R + l]);
  }
}

// ------------------------------------------------------------------------------------------------ k space
__device__ inline int tri_index(int S, int x, int y) {
  return x <= y ? x * S - x * (x - 1) / 2 + (y - x) : y * S - y * (y - 1) / 2 + (x - y);
}

__device__ inline void kvec(const Geometry& g, int h0, int h1, int h2, double* k) {
  for (int a = 0; a < 3; ++a)
    k[a] = 2.0 * kPi * (g.invb[a * 3 + 0] * h0 + g.invb[a * 3 + 1] * h1 + g.invb[a * 3 + 2] * h2);
}

__global__ void k_table(Geometry g, const PairConst* __restrict__ pairs, const double* __restrict__ b0,
                        const double* __restrict__ b1, const double* __restrict__ b2, double* __restrict__ kbar,
                        double* __restrict__ dtab, std::size_t Mh) {
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (t >= (long long)Mh) return;
  const int K0 = g.mesh[0], K1 = g.mesh[1], K2 = g.mesh[2], H = g.half, S = g.species;
  const int m2 = t % H, m1 = (t / H) % K1, m0 = static_cast<int>(t / ((long long)H * K1));
  const int h0 = fftfreq(m0, K0), h1 = fftfreq(m1, K1), h2 = fftfreq(m2, K2);
  const int q0 = fftfreq((K0 - m0) % K0, K0), q1 = fftfreq((K1 - m1) % K1, K1), q2 = fftfreq((K2 - m2) % K2, K2);
  const bool mirror = q0 == -h0 && q1 == -h1 && q2 == -h2;
  double k1[3], k2[3];
  kvec(g, h0, h1, h2, k1);
  const double n1 = sqrt(k1[0] * k1[0] + k1[1] * k1[1] + k1[2] * k1[2]);
  double n2 = n1;
  if (!mirror) {
    kvec(g, q0, q1, q2, k2);
    n2 = sqrt(k2[0] * k2[0] + k2[1] * k2[1] + k2[2] * k2[2]);
  }
  const double b = (b0[m0] * b1[m1]) * b2[m2];
  for (int x = 0; x < S; ++x)
    for (int y = x; y < S; ++y) {
      double v1, d1 = 0.0, v2, d2 = 0.0;
      pair_kernel(pairs[x * S + y], n1, &v1, dtab ? &d1 : nullptr);
      if (mirror) v2 = v1, d2 = d1;
      else pair_kernel(pairs[x * S + y], n2, &v2, dtab ? &d2 : nullptr);
      const std::size_t p = std::size_t(tri_index(S, x, y)) * Mh + t;
      kbar[p] = mirror ? v1 * b : 0.5 * (v1 + v2) * b;
      if (dtab) {  // [pairs][points] at the point's own k, then at its mirror's (they differ on Nyquist indices only)
        const std::size_t second = std::size_t(S * (S + 1) / 2) * Mh;
        dtab[p] = n1 < 1e-12 ? 0.0 : b * d1 / n1;
        dtab[second + p] = n2 < 1e-12 ? 0.0 : b * d2 / n2;
      }
    }
}

template <int W>
__device__ inline void block_sum(double (&v)[W], double* out) {  // fixed-order tree in shared memory
  __shared__ double sh[W][kThreads / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int c = 0; c < W; ++c) {
    const double s = warp_sum(v[c]);
    if (lane == 0) sh[c][warp] = s;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (int c = 0; c < W; ++c) {
      double s = 0.0;
      for (int w = 0; w < kThreads / 32; ++w) s += sh[c][w];
      out[c] = s;
    }
  __syncthreads();  // sh may be reused by a following call
}

// MAXS: a compile-time bound on the element count, so the per-point arrays stay in registers
template <int MAXS>
__global__ void k_kspace(Geometry g, const PairConst* __restrict__ pairs, const double* __restrict__ b0,
                         const double* __restrict__ b1, const double* __restrict__ b2,
                         const double* __restrict__ kbar, const double* __restrict__ dtab,
                         const double* __restrict__ lam, cufftDoubleComplex* __restrict__ spec, std::size_t Mh,
                         double scale, double* __restrict__ partial) {
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  double acc[7] = {0, 0, 0, 0, 0, 0, 0};
  if (t < (long long)Mh) {
    const int K0 = g.mesh[0], K1 = g.mesh[1], K2 = g.mesh[2], H = g.half, S = g.species, R = g.rank;
    const int m2 = t % H, m1 = (t / H) % K1, m0 = static_cast<int>(t / ((long long)H * K1));
    const double weight = (m2 == 0 || 2 * m2 == K2) ? 1.0 : 2.0;
    const bool need_virial = dtab != nullptr;
    bool mirror = true;
    double k1[3] = {0, 0, 0}, k2[3] = {0, 0, 0};
    const std::size_t second = std::size_t(S * (S + 1) / 2) * Mh;  // the mirror's derivatives in dtab
    if (need_virial) {
      const int h0 = fftfreq(m0, K0), h1 = fftfreq(m1, K1), h2 = fftfreq(m2, K2);
      const int q0 = fftfreq((K0 - m0) % K0, K0), q1 = fftfreq((K1 - m1) % K1, K1), q2 = fftfreq((K2 - m2) % K2, K2);
      mirror = q0 == -h0 && q1 == -h1 && q2 == -h2;
      kvec(g, h0, h1, h2, k1);
      if (!mirror) kvec(g, q0, q1, q2, k2);  // Nyquist indices: the mirror point's own k
    }
    double e_point = 0.0, d1 = 0.0, d2 = 0.0;
    double Fr[MAXS], Fi[MAXS];
    for (int l = 0; l < R; ++l) {
#pragma unroll
      for (int x = 0; x < MAXS; ++x) {
        if (x >= S) break;
        const cufftDoubleComplex f = spec[std::size_t(x * R + l) * Mh + t];
        Fr[x] = f.x;
        Fi[x] = f.y;
      }
#pragma unroll
      for (int x = 0; x < MAXS; ++x) {
        if (x >= S) break;
        double gr = 0.0, gi = 0.0, sr = 0.0, si = 0.0, ur = 0.0, ui = 0.0;
#pragma unroll
        for (int y = 0; y < MAXS; ++y) {
          if (y >= S) break;
          const std::size_t p = std::size_t(tri_index(S, x, y)) * Mh + t;
          gr += kbar[p] * Fr[y];
          gi += kbar[p] * Fi[y];
          if (need_virial) {
            sr += dtab[p] * Fr[y];
            si += dtab[p] * Fi[y];
            if (!mirror) {
              ur += dtab[second + p] * Fr[y];
              ui += dtab[second + p] * Fi[y];
            }
          }
        }
        gr *= lam[l];
        gi *= lam[l];
        e_point += Fr[x] * gr + Fi[x] * gi;  // Re(conj(F) G)
        if (need_virial) {
          d1 += lam[l] * (Fr[x] * sr + Fi[x] * si);
          if (!mirror) d2 += lam[l] * (Fr[x] * ur + Fi[x] * ui);
        }
        spec[std::size_t(x * R + l) * Mh + t] = make_cuDoubleComplex(scale * gr, scale * gi);
      }
    }
    acc[0] = weight * e_point;
    if (need_virial) {
      const double f1 = mirror ? weight * d1 : 0.5 * weight * d1, f2 = 0.5 * weight * d2;
      const int ab[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
      for (int c = 0; c < 6; ++c) {
        acc[1 + c] = f1 * k1[ab[c][0]] * k1[ab[c][1]];
        if (!mirror) acc[1 + c] += f2 * k2[ab[c][0]] * k2[ab[c][1]];
      }
    }
  }
  block_sum<7>(acc, partial + 7 * blockIdx.x);
}

// ------------------------------------------------------------------------------------------------ gather
__global__ void k_gather(Geometry g, long long n, const int* __restrict__ species, const double* __restrict__ pot,
                         std::size_t M, const double* __restrict__ coef, const double* __restrict__ dcoef,
                         const double* __restrict__ lam, const double* __restrict__ phi0,
                         const double* __restrict__ eself, const long long* __restrict__ base,
                         const double* __restrict__ sw, const double* __restrict__ sdw, double* __restrict__ gtheta,
                         double* __restrict__ dpos, const int* __restrict__ idx, double* __restrict__ node_energy,
                         bool accumulate) {
  const long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32;  // one warp per atom
  const int lane = threadIdx.x & 31;
  if (i >= n) return;
  const int o = g.order, K0 = g.mesh[0], K1 = g.mesh[1], K2 = g.mesh[2], R = g.rank;
  const int x = species[i];
  const double* w0 = sw + 3 * i * o;
  const double* w1 = w0 + o;
  const double* w2 = w1 + o;
  const double* d0 = sdw + 3 * i * o;
  const double* d1 = d0 + o;
  const double* d2 = d1 + o;
  const long long* bs = base + 3 * i;
  int i2s[kMaxOrder];
  for (int k2 = 0; k2 < o; ++k2) i2s[k2] = static_cast<int>(positive_mod(bs[2] - k2, K2));
  double du[3] = {0, 0, 0}, gt = 0.0, half = 0.0;
  for (int l = 0; l < R; ++l) {
    const double* p_l = pot + std::size_t(x * R + l) * M;
    double p = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (int t = lane; t < o * o; t += 32) {  // the lanes share the (k0, k1) rows of the stencil
      const int k0 = t / o, k1 = t % o;
      const std::size_t i0 = static_cast<std::size_t>(positive_mod(bs[0] - k0, K0));
      const std::size_t i1 = static_cast<std::size_t>(positive_mod(bs[1] - k1, K1));
      const double* row = p_l + (i0 * K1 + i1) * K2;
      double r = 0.0, rd = 0.0;
      for (int k2 = 0; k2 < o; ++k2) {
        const double value = row[i2s[k2]];
        r += w2[k2] * value;
        rd += d2[k2] * value;
      }
      p += (w0[k0] * w1[k1]) * r;
      g0 += (d0[k0] * w1[k1]) * r;
      g1 += (w0[k0] * d1[k1]) * r;
      g2 += (w0[k0] * w1[k1]) * rd;
    }
    p = warp_sum(p);
    g0 = warp_sum(g0);
    g1 = warp_sum(g1);
    g2 = warp_sum(g2);
    const double c = coef[i * R + l];
    du[0] += c * g0;
    du[1] += c * g1;
    du[2] += c * g2;
    half += c * p;
    gt += dcoef[i * R + l] * (p + lam[l] * c * phi0[x]);
  }
  if (lane != 0) return;  // lane 0 holds the sums
  gtheta[i] = gt;
  for (int c = 0; c < 3; ++c)
    dpos[3 * i + c] = du[0] * K0 * g.inv[c * 3 + 0] + du[1] * K1 * g.inv[c * 3 + 1] + du[2] * K2 * g.inv[c * 3 + 2];
  if (node_energy) {
    const double value = (eself[i] + 0.5 * half) * kHartree;
    double& out = node_energy[idx ? idx[i] : i];
    out = accumulate ? out + value : value;
  }
}

__global__ void k_cn_backward(Geometry g, Bins b, long long n, const int* __restrict__ species,
                              const double* __restrict__ rcov, const double* __restrict__ gtheta,
                              const double* __restrict__ dpos, double* __restrict__ wvir, const int* __restrict__ idx,
                              double* __restrict__ forces, bool accumulate) {
  const long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32;  // one warp per atom
  const int lane = threadIdx.x & 31;
  if (i >= n) return;
  const int x = species[i];
  const double gi = gtheta[i];
  double f[3] = {0, 0, 0}, w[6] = {0, 0, 0, 0, 0, 0};
  neighbors(g, b, i, lane, 32, [&](int j, const double* d, double r) {
    double v, dv;
    counting(r / kBohr, rcov[x] + rcov[species[j]], g.rcut_b, &v, &dv);
    if (dv == 0.0) return;
    const double dpr = dv / kBohr / r;
    const double both = (gi + gtheta[j]) * dpr;
    for (int c = 0; c < 3; ++c) f[c] -= both * d[c];
    if (wvir) {
      const double own = gi * dpr;
      w[0] += own * d[0] * d[0];
      w[1] += own * d[1] * d[1];
      w[2] += own * d[2] * d[2];
      w[3] += own * d[1] * d[2];
      w[4] += own * d[0] * d[2];
      w[5] += own * d[0] * d[1];
    }
  });
  for (int c = 0; c < 3; ++c) f[c] = warp_sum(f[c]);
  if (wvir)
    for (int c = 0; c < 6; ++c) w[c] = warp_sum(w[c]);
  if (lane != 0) return;
  if (wvir)
    for (int c = 0; c < 6; ++c) wvir[6 * i + c] = w[c];
  if (forces) {
    const long long dst = idx ? idx[i] : i;
    for (int c = 0; c < 3; ++c) {
      const double value = -(dpos[3 * i + c] + f[c]) * kHartree;
      forces[3 * dst + c] = accumulate ? forces[3 * dst + c] + value : value;
    }
  }
}

// one block: the energy (self terms + reciprocal sum) and the virial, in a fixed order
__global__ void k_finish(long long n, const double* __restrict__ eself, const double* __restrict__ wvir,
                         const double* __restrict__ partial, int partials, double volume, double* __restrict__ energy,
                         double* __restrict__ virial, bool accumulate) {
  double acc[7] = {0, 0, 0, 0, 0, 0, 0};  // eself, wcn[6]
  for (long long i = threadIdx.x; i < n; i += blockDim.x) {
    acc[0] += eself[i];
    if (wvir)
      for (int c = 0; c < 6; ++c) acc[1 + c] += wvir[6 * i + c];
  }
  double sums[7];
  block_sum<7>(acc, sums);
  double k[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int b = threadIdx.x; b < partials; b += blockDim.x)
    for (int c = 0; c < 7; ++c) k[c] += partial[7 * b + c];
  __syncthreads();
  double ksum[7];
  block_sum<7>(k, ksum);
  if (threadIdx.x != 0) return;
  const double e_rec = -0.5 / volume * ksum[0];
  const double total = (sums[0] + e_rec) * kHartree;
  if (energy) *energy = accumulate ? *energy + total : total;
  if (virial) {
    double w[6];
    for (int c = 0; c < 6; ++c) w[c] = 0.5 / volume * ksum[1 + c] + sums[1 + c] - (c < 3 ? e_rec : 0.0);
    const int map[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};
    for (int c = 0; c < 9; ++c) {
      const double value = w[map[c]] * kHartree;
      virial[c] = accumulate ? virial[c] + value : value;
    }
  }
}

}  // namespace

// ================================================================================================ context
struct CudaFourierD3Context::Impl {
  FourierD3Options opt;
  int device = 0;
  std::size_t n = 0;
  std::vector<std::int32_t> indices;
  SystemTables tab;
  bool tables_uploaded = false;
  DeviceBuffer<int> d_idx, d_species, d_nref;
  DeviceBuffer<double> d_rcov, d_cnref, d_v, d_lam, d_phi0, d_b[3];
  DeviceBuffer<PairConst> d_pairs;
  // per call
  DeviceBuffer<double> pos, frac, theta, coef, dcoef, eself, gtheta, dpos, wvir, sw, sdw, grid, kbar, dtab, partial;
  DeviceBuffer<long long> base;
  DeviceBuffer<int> image, key, value, key_sorted, value_sorted, bin_start;
  DeviceBuffer<unsigned char> cub_temp;
  DeviceBuffer<cufftDoubleComplex> spec;
  DeviceBuffer<unsigned long long> edges;
  FourierD3StartCell start_cell;
  std::array<int, 3> mesh{0, 0, 0};
  int plan_channels = 0;
  cufftHandle plan_r2c = 0, plan_c2r = 0;
  bool have_plans = false;
  double table_cell[9] = {};
  bool table_ok = false, dtable_ok = false;
  int table_builds = 0;
  cudaStream_t last_stream = nullptr;
  std::map<std::string, double> info;
  // TM_FD3_PROFILE=1: CUDA events between the stages, read (with a synchronisation) at the end of each call
  bool profile = false;
  cudaEvent_t events[8] = {};

  void destroy_plans() {
    if (have_plans) {
      cufftDestroy(plan_r2c);
      cufftDestroy(plan_c2r);
      have_plans = false;
    }
  }
};

CudaFourierD3Context::CudaFourierD3Context(std::vector<std::int32_t> numbers, FourierD3Options options, int device,
                                           std::vector<std::int32_t> indices)
    : impl_(std::make_unique<Impl>()) {
  fourier_d3_check_options(options);
  auto& s = *impl_;
  s.opt = options;
  s.device = device;
  s.n = numbers.size();
  if (!indices.empty() && indices.size() != numbers.size())
    throw std::invalid_argument("indices must have one entry per atom");
  for (auto v : indices)
    if (v < 0) throw std::invalid_argument("indices must be nonnegative");
  s.indices = std::move(indices);
  s.tab = make_tables(numbers, options);
  check(cudaSetDevice(device), "cudaSetDevice");
  const char* env = std::getenv("TM_FD3_PROFILE");
  s.profile = env && std::string(env) == "1";
  if (s.profile)
    for (auto& e : s.events) check(cudaEventCreate(&e), "event");
}

CudaFourierD3Context::~CudaFourierD3Context() {
  if (impl_) {
    cudaSetDevice(impl_->device);
    impl_->destroy_plans();
    if (impl_->profile)
      for (auto& e : impl_->events) cudaEventDestroy(e);
  }
}

std::size_t CudaFourierD3Context::size() const noexcept { return impl_->n; }
int CudaFourierD3Context::device() const noexcept { return impl_->device; }
std::int64_t CudaFourierD3Context::max_index() const noexcept {
  if (impl_->n == 0) return -1;
  if (impl_->indices.empty()) return static_cast<std::int64_t>(impl_->n) - 1;
  return *std::max_element(impl_->indices.begin(), impl_->indices.end());
}

void CudaFourierD3Context::set_decomposition(const std::vector<double>& lam, const std::vector<double>& v) {
  fd3::set_decomposition(impl_->tab, lam, v);
  impl_->tables_uploaded = false;
}

void CudaFourierD3Context::set_start_cell(const double* cell) { impl_->start_cell.set(cell); }

std::map<std::string, double> CudaFourierD3Context::info() const {
  auto& s = *impl_;
  auto out = s.info;
  if (s.edges.ptr && !out.empty()) {
    check(cudaSetDevice(s.device), "cudaSetDevice");
    check(cudaStreamSynchronize(s.last_stream), "synchronize");
    unsigned long long edges = 0;
    check(cudaMemcpy(&edges, s.edges.ptr, sizeof(edges), cudaMemcpyDeviceToHost), "edges");
    out["cn_edges"] = static_cast<double>(edges);
  }
  return out;
}

void CudaFourierD3Context::compute_ptr(std::uintptr_t positions, const double* cell, const bool* pbc,
                                       std::uintptr_t energy, std::uintptr_t forces, std::uintptr_t virial,
                                       std::uintptr_t node_energy, std::uintptr_t stream_ptr, bool accumulate) {
  auto& s = *impl_;
  check(cudaSetDevice(s.device), "cudaSetDevice");
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  s.last_stream = stream;
  Geometry g{};
  double det;
  check_cell(cell, pbc, g.inv, &det);
  check_cutoff(s.tab, s.opt.cn_cutoff);
  const long long n = static_cast<long long>(s.n);
  const int S = s.tab.setup.species, R = s.tab.setup.rank, order = s.opt.order;
  if (!s.tables_uploaded) {
    if (!s.indices.empty()) s.d_idx.upload(s.indices.data(), s.indices.size());
    s.d_species.upload(s.tab.species.data(), s.tab.species.size());
    s.d_nref.upload(s.tab.setup.nref.data(), S);
    s.d_rcov.upload(s.tab.setup.rcov.data(), S);
    s.d_cnref.upload(s.tab.setup.ref_cn.data(), s.tab.setup.ref_cn.size());
    s.d_v.upload(s.tab.setup.v.data(), s.tab.setup.v.size());
    s.d_lam.upload(s.tab.setup.lam.data(), R);
    s.d_phi0.upload(s.tab.phi0.data(), S);
    s.d_pairs.upload(s.tab.pairs.data(), s.tab.pairs.size());
    s.tables_uploaded = true;
  }
  const int* idx = s.indices.empty() ? nullptr : s.d_idx.ptr;
  const auto mesh = fourier_d3_mesh(s.opt, s.n, cell, s.start_cell.get());
  const int K0 = mesh[0], K1 = mesh[1], K2 = mesh[2], H = K2 / 2 + 1;
  const std::size_t M = std::size_t(K0) * K1 * K2, Mh = std::size_t(K0) * K1 * H;
  const int channels = S * R;
  if (mesh != s.mesh || channels != s.plan_channels) {
    s.destroy_plans();
    int dims[3] = {K0, K1, K2};
    check(cufftPlanMany(&s.plan_r2c, 3, dims, nullptr, 1, int(M), nullptr, 1, int(Mh), CUFFT_D2Z, channels), "plan");
    check(cufftPlanMany(&s.plan_c2r, 3, dims, nullptr, 1, int(Mh), nullptr, 1, int(M), CUFFT_Z2D, channels), "plan");
    s.have_plans = true;
    s.plan_channels = channels;
    if (mesh != s.mesh) {
      const auto b = euler_moduli(mesh, order);
      for (int a = 0; a < 3; ++a) s.d_b[a].upload(b[a].data(), b[a].size());
      s.table_ok = s.dtable_ok = false;
    }
    s.mesh = mesh;
  }
  if (std::memcmp(s.table_cell, cell, sizeof(s.table_cell)) != 0) {
    std::memcpy(s.table_cell, cell, sizeof(s.table_cell));
    s.table_ok = s.dtable_ok = false;
  }
  std::memcpy(g.cell, cell, sizeof(g.cell));
  for (int c = 0; c < 9; ++c) g.invb[c] = g.inv[c] * kBohr;
  const auto layout = bin_layout(g.inv, s.opt.cn_cutoff, s.n);
  for (int a = 0; a < 3; ++a) {
    g.nb[a] = layout.nb[a];
    g.range[a] = layout.range[a];
    g.mesh[a] = mesh[a];
  }
  g.half = H;
  g.order = order;
  g.species = S;
  g.rank = R;
  g.rcut_b = s.opt.cn_cutoff / kBohr;
  g.rc2 = s.opt.cn_cutoff * s.opt.cn_cutoff;
  const int nbins = layout.nb[0] * layout.nb[1] * layout.nb[2];
  const bool need_virial = virial != 0;

  // buffers
  const std::size_t nn = std::max<long long>(n, 1);
  s.pos.reserve(3 * nn);
  s.frac.reserve(3 * nn);
  s.image.reserve(3 * nn);
  s.key.reserve(nn);
  s.value.reserve(nn);
  s.key_sorted.reserve(nn);
  s.value_sorted.reserve(nn);
  s.bin_start.reserve(nbins + 1);
  s.theta.reserve(nn);
  s.coef.reserve(nn * R);
  s.dcoef.reserve(nn * R);
  s.eself.reserve(nn);
  s.gtheta.reserve(nn);
  s.dpos.reserve(3 * nn);
  if (need_virial) s.wvir.reserve(6 * nn);
  s.base.reserve(3 * nn);
  s.sw.reserve(3 * nn * order);
  s.sdw.reserve(3 * nn * order);
  s.grid.reserve(M * channels);
  s.spec.reserve(Mh * channels);
  s.edges.reserve(1);
  const unsigned kblocks = blocks_for(static_cast<long long>(Mh));
  s.partial.reserve(7 * std::size_t(kblocks));
  const int npairs = S * (S + 1) / 2;
  std::size_t cub_bytes = 0;
  check(cub::DeviceRadixSort::SortPairs(nullptr, cub_bytes, s.key.ptr, s.key_sorted.ptr, s.value.ptr,
                                        s.value_sorted.ptr, static_cast<int>(nn), 0, 32, stream),
        "sort size");
  s.cub_temp.reserve(cub_bytes);

  auto mark = [&](int k) {
    if (s.profile) check(cudaEventRecord(s.events[k], stream), "event");
  };
  mark(0);
  // positions, bins
  check(cudaMemsetAsync(s.edges.ptr, 0, sizeof(unsigned long long), stream), "memset");
  if (n > 0) {
    k_wrap<<<blocks_for(n), kThreads, 0, stream>>>(g, n, reinterpret_cast<const double*>(positions), idx, s.pos.ptr,
                                                   s.frac.ptr, s.image.ptr, s.key.ptr, s.value.ptr);
    int bits = 1;
    while ((1LL << bits) <= nbins) ++bits;
    check(cub::DeviceRadixSort::SortPairs(s.cub_temp.ptr, cub_bytes, s.key.ptr, s.key_sorted.ptr, s.value.ptr,
                                          s.value_sorted.ptr, static_cast<int>(n), 0, bits, stream),
          "sort");
  }
  k_bin_start<<<blocks_for(nbins + 1), kThreads, 0, stream>>>(nbins, n, s.key_sorted.ptr, s.bin_start.ptr);
  const Bins bins{s.bin_start.ptr, s.value_sorted.ptr, s.key.ptr, s.image.ptr, s.pos.ptr};
  check(cudaMemsetAsync(s.grid.ptr, 0, M * channels * sizeof(double), stream), "memset");
  if (n > 0) {
    k_cn_forward<<<blocks_for(32 * n), kThreads, 0, stream>>>(g, bins, n, s.d_species.ptr, s.d_rcov.ptr, s.theta.ptr,
                                                         s.edges.ptr);
  }
  mark(1);  // bins and coordination numbers
  if (n > 0) {
    k_coefficients<<<blocks_for(n), kThreads, 0, stream>>>(g, n, s.d_species.ptr, s.theta.ptr, s.d_cnref.ptr,
                                                           s.d_nref.ptr, s.d_v.ptr, s.d_lam.ptr, s.d_phi0.ptr,
                                                           s.frac.ptr, s.coef.ptr, s.dcoef.ptr, s.eself.ptr,
                                                           s.base.ptr, s.sw.ptr, s.sdw.ptr);
    k_spread<<<blocks_for(n * order * order), kThreads, 0, stream>>>(g, n, s.d_species.ptr, s.coef.ptr, s.base.ptr,
                                                                     s.sw.ptr, s.grid.ptr, M);
  }
  mark(2);  // rank factors and spreading
  check(cufftSetStream(s.plan_r2c, stream), "stream");
  check(cufftSetStream(s.plan_c2r, stream), "stream");
  check(cufftExecD2Z(s.plan_r2c, s.grid.ptr, s.spec.ptr), "D2Z");
  mark(3);
  if (!s.table_ok || (need_virial && !s.dtable_ok)) {
    s.kbar.reserve(npairs * Mh);
    if (need_virial) s.dtab.reserve(2 * npairs * Mh);
    k_table<<<kblocks, kThreads, 0, stream>>>(g, s.d_pairs.ptr, s.d_b[0].ptr, s.d_b[1].ptr, s.d_b[2].ptr, s.kbar.ptr,
                                              need_virial ? s.dtab.ptr : nullptr, Mh);
    s.table_ok = true;
    s.dtable_ok = need_virial;
    ++s.table_builds;
  }
  mark(4);  // k-space table (only when the cell or mesh changed)
  const double volume = std::fabs(det) / (kBohr * kBohr * kBohr);
  {
    auto kspace = S == 1 ? k_kspace<1> : S <= 2 ? k_kspace<2> : S <= 4 ? k_kspace<4> : S <= 8 ? k_kspace<8>
                                                                                          : k_kspace<kMaxSpecies>;
    kspace<<<kblocks, kThreads, 0, stream>>>(g, s.d_pairs.ptr, s.d_b[0].ptr, s.d_b[1].ptr, s.d_b[2].ptr, s.kbar.ptr,
                                             need_virial ? s.dtab.ptr : nullptr, s.d_lam.ptr, s.spec.ptr, Mh,
                                             -1.0 / volume, s.partial.ptr);
  }
  mark(5);
  check(cufftExecZ2D(s.plan_c2r, s.spec.ptr, s.grid.ptr), "Z2D");
  mark(6);
  double* ne = reinterpret_cast<double*>(node_energy);
  if (n > 0) {
    k_gather<<<blocks_for(32 * n), kThreads, 0, stream>>>(g, n, s.d_species.ptr, s.grid.ptr, M, s.coef.ptr, s.dcoef.ptr,
                                                     s.d_lam.ptr, s.d_phi0.ptr, s.eself.ptr, s.base.ptr, s.sw.ptr,
                                                     s.sdw.ptr, s.gtheta.ptr, s.dpos.ptr, idx, ne, accumulate);
    k_cn_backward<<<blocks_for(32 * n), kThreads, 0, stream>>>(g, bins, n, s.d_species.ptr, s.d_rcov.ptr, s.gtheta.ptr,
                                                          s.dpos.ptr, need_virial ? s.wvir.ptr : nullptr, idx,
                                                          reinterpret_cast<double*>(forces), accumulate);
  }
  k_finish<<<1, kThreads, 0, stream>>>(n, s.eself.ptr, need_virial ? s.wvir.ptr : nullptr, s.partial.ptr,
                                       static_cast<int>(kblocks), volume, reinterpret_cast<double*>(energy),
                                       reinterpret_cast<double*>(virial), accumulate);
  mark(7);  // gather, coordination backward, sums
  check(cudaGetLastError(), "launch");
  s.info = {{"mesh0", K0}, {"mesh1", K1}, {"mesh2", K2}, {"order", order}, {"rank", R},
            {"rank_error", s.tab.setup.rank_error}, {"species", S}, {"table_builds", s.table_builds}};
  if (s.profile) {
    check(cudaEventSynchronize(s.events[7]), "event");
    const char* names[7] = {"time_cn", "time_spread", "time_fft", "time_table", "time_kspace", "time_ifft",
                            "time_gather_backward"};
    float total = 0.f;
    for (int k = 0; k < 7; ++k) {
      float ms = 0.f;
      check(cudaEventElapsedTime(&ms, s.events[k], s.events[k + 1]), "elapsed");
      s.info[names[k]] = ms * 1e-3;
      total += ms;
    }
    s.info["time_total"] = total * 1e-3;
  }
}

}  // namespace turbomace

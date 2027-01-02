#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "../core/pencil_grid.hpp"
#include "cub_primitives.cuh"
#include "cuda_check.cuh"
#include "device_util.cuh"
#include "pencils.cuh"
#include "precision.cuh"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {

namespace {

constexpr int kPencils = 256;               // pencils that an atom looks at together
constexpr int kSiteBits = 26;               // of a count of sites, below a count of runs
constexpr unsigned kSites = (1u << kSiteBits) - 1;
constexpr int kLaunchAtoms = 1 << 18;       // keeps a launch short on GPUs that also drive a display
constexpr int kBoundThreads = 128;
constexpr int kBoundBlocks = 256;
// Blocks of the kernels over sites that a processor shall hold at a time, with up to ``M`` references for an atom. The
// kernels wait for memory much of their time, so more blocks gain more than fewer registers cost, until the loop spills.
template <class Real, int M = 1>
constexpr int kHeld = sizeof(Real) == sizeof(double) ? (M > 3 ? 5 : 6) : (M > 3 ? 6 : 8);

// Unsigned integers in the order of the doubles.
__device__ __forceinline__ unsigned long long ordered_bits(double value) {
  const auto bits = static_cast<unsigned long long>(__double_as_longlong(value));
  return (bits >> 63) != 0 ? ~bits : bits | (1ULL << 63);
}

double from_ordered_bits(unsigned long long bits) {
  bits = (bits >> 63) != 0 ? bits & ~(1ULL << 63) : ~bits;
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// The smallest and the largest coordinate along each row of the basis.
__global__ void bounds_kernel(const double4_32a* __restrict__ pos, int n, PencilGrid basis,
                              unsigned long long* __restrict__ scalars) {
  double lo[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, hi[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
  bool finite = true;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const double4_32a x = pos[i];
    for (int k = 0; k < 3; ++k) {
      const double f = x.x * basis.inverse[k] + x.y * basis.inverse[3 + k] + x.z * basis.inverse[6 + k];
      finite = finite && isfinite(f);
      lo[k] = fmin(lo[k], f);
      hi[k] = fmax(hi[k], f);
    }
  }
  if (!finite) atomicOr(scalars, kNotFinite);
  for (int k = 0; k < 3; ++k) {
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      lo[k] = fmin(lo[k], __shfl_down_sync(kAllLanes, lo[k], offset));
      hi[k] = fmax(hi[k], __shfl_down_sync(kAllLanes, hi[k], offset));
    }
    if (lane_id() == 0) {
      atomicMin(scalars + 1 + k, ordered_bits(lo[k]));
      atomicMax(scalars + 4 + k, ordered_bits(hi[k]));
    }
  }
}

__global__ void key_kernel(const double4_32a* __restrict__ pos, int n, PencilGrid grid, int* __restrict__ key,
                           int* __restrict__ index, unsigned long long* __restrict__ flags) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const double4_32a x = pos[i];
  double along[3], boxes[3];
  bin_coordinates(grid, into_box(grid, {x.x, x.y, x.z}, boxes), along);
  key[i] = pencil_bin(grid, along);
  index[i] = i;
  const double far = fmax(fmax(fabs(boxes[0]), fabs(boxes[1])), fabs(boxes[2]));
  if (!(isfinite(x.x) && isfinite(x.y) && isfinite(x.z))) {
    atomicOr(flags, kNotFinite);
  } else if (!(far <= 1.0e9)) {
    atomicOr(flags, kFarOutside);
  }
}

__global__ void gather_kernel(const double4_32a* __restrict__ pos, int n, PencilGrid grid,
                              const int* __restrict__ atom, double4_32a* __restrict__ sorted,
                              int4* __restrict__ whole) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const double4_32a x = pos[atom[i]];
  double boxes[3];
  const math::Vec3 moved = into_box(grid, {x.x, x.y, x.z}, boxes);
  sorted[i] = make_double4_32a(moved.x, moved.y, moved.z, x.w);
  if (whole != nullptr) {
    whole[i] = make_int4(static_cast<int>(whole_units(grid, moved.x)), static_cast<int>(whole_units(grid, moved.y)),
                         static_cast<int>(whole_units(grid, moved.z)), static_cast<int>(x.w));
  }
}

__global__ void pencil_start_kernel(const int* __restrict__ sorted_key, int n, long long bins,
                                    int* __restrict__ bin_start) {
  const long long b = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b > bins) return;
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (sorted_key[mid] < b) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  bin_start[b] = lo;
}

// The atoms of up to kPencils pencils, one after the other: the k-th site is atom ``k + offset`` of its run.
struct Runs {
  int offset[kPencils];
  int before[kPencils + 1];  // sites of the earlier runs
};

template <class Real>
struct Vector {
  Real x, y, z;
  __device__ __forceinline__ Real norm2() const { return fma(x, x, fma(y, y, z * z)); }
};

// The displacements from an atom, moved by the vector to the image of the box, to the sites. They are in units of
// ``unit(v)``.
template <class Real>
struct Centre;

template <>
struct Centre<double> {
  double x, y, z;
  __device__ __forceinline__ Centre(const PencilView&, int, math::Vec3 xi, math::Vec3 shift)
      : x(xi.x - shift.x), y(xi.y - shift.y), z(xi.z - shift.z) {}
  __device__ __forceinline__ Vector<double> to(const PencilView& v, int j, int& species) const {
    const double4_32a q = v.pos[j];
    species = static_cast<int>(q.w);
    return {q.x - x, q.y - y, q.z - z};
  }
  static __device__ __forceinline__ double unit(const PencilView&) { return 1.0; }
};

template <>
struct Centre<float> {
  unsigned x, y, z;
  __device__ __forceinline__ Centre(const PencilView& v, int i, math::Vec3, math::Vec3 shift) {
    const int4 p = v.whole[i];
    x = static_cast<unsigned>(p.x) - whole_units(v.grid, shift.x);
    y = static_cast<unsigned>(p.y) - whole_units(v.grid, shift.y);
    z = static_cast<unsigned>(p.z) - whole_units(v.grid, shift.z);
  }
  __device__ __forceinline__ Vector<float> to(const PencilView& v, int j, int& species) const {
    const int4 q = v.whole[j];
    species = q.w;
    return {static_cast<float>(static_cast<int>(static_cast<unsigned>(q.x) - x)),
            static_cast<float>(static_cast<int>(static_cast<unsigned>(q.y) - y)),
            static_cast<float>(static_cast<int>(static_cast<unsigned>(q.z) - z))};
  }
  static __device__ __forceinline__ float unit(const PencilView& v) { return static_cast<float>(v.grid.unit); }
};

// A sum in double precision over terms of either precision. Single ones add up in a part of their own, which goes to the
// sum at every flush().
template <class Real>
struct Total {
  double value = 0.0;
  __device__ __forceinline__ void add(double term) { value += term; }
  __device__ __forceinline__ void flush() {}
};

template <>
struct Total<float> {
  double value = 0.0;
  float part = 0.0f;
  __device__ __forceinline__ void add(float term) { part += term; }
  __device__ __forceinline__ void flush() {
    value += part;
    part = 0.0f;
  }
};

// Call ``site(j, x)`` for the sites that may lie within ``reach`` of the atom ``i`` at ``xi``, with x the Centre that
// gives the displacement. Each lane of the warp gets every 32nd site, in a fixed order. ``flush()`` follows every 32nd
// site of a lane, and ``image(shift)`` the sites of each box, which are those of the grid's own moved by ``shift``.
template <class Real, class Site, class Flush, class Image>
__device__ __forceinline__ void for_each_site(const PencilView& v, int i, math::Vec3 xi, float reach, Runs& runs,
                                              Site&& site, Flush&& flush, Image&& image) {
  const PencilGrid& g = v.grid;
  const int lane = lane_id();
  double along[3];
  bin_coordinates(g, xi, along);
  int at[3], lo[3], hi[3];
  float part[3];
  const float extent[3] = {reach * g.per_u, reach * g.per_v, reach * g.rise_w};
  for (int k = 0; k < 3; ++k) {
    const double whole = floor(along[k]);
    at[k] = static_cast<int>(whole);
    part[k] = static_cast<float>(along[k] - whole);
    lo[k] = at[k] + static_cast<int>(floorf(part[k] - extent[k]));
    hi[k] = at[k] + static_cast<int>(floorf(part[k] + extent[k]));
    if (!g.periodic[k]) {
      lo[k] = max(lo[k], 0);
      hi[k] = min(hi[k], g.bins[k] - 1);
    }
  }
  for (int m0 = floor_div(lo[0], g.bins[0]); m0 * g.bins[0] <= hi[0]; ++m0) {
    const int u0 = max(lo[0] - m0 * g.bins[0], 0);
    const int u1 = min(hi[0] - m0 * g.bins[0], g.bins[0] - 1);
    for (int m1 = floor_div(lo[1], g.bins[1]); m1 * g.bins[1] <= hi[1]; ++m1) {
      const int v0 = max(lo[1] - m1 * g.bins[1], 0);
      const int v1 = min(hi[1] - m1 * g.bins[1], g.bins[1] - 1);
      const int wide = v1 - v0 + 1;
      const int pencils = (u1 - u0 + 1) * wide;
      for (int m2 = floor_div(lo[2], g.bins[2]); m2 * g.bins[2] <= hi[2]; ++m2) {
        const math::Vec3 shift = box_vector(g, m0, m1, m2);
        const Centre<Real> x(v, i, xi, shift);
        const int first_bin = at[2] - m2 * g.bins[2];
        bool any = false;
        for (int base = 0; base < pencils; base += kPencils) {
          // the part of every pencil within reach, without the empty ones
          int sites = 0;
          int n_runs = 0;
          const int end = min(base + kPencils, pencils);
          for (int row = base; row < end; row += kWarpSize) {
            int start = 0;
            unsigned own = 0;
            const int t = row + lane;
            if (t < pencils) {
              const int u = u0 + t / wide;
              const int w = v0 + t % wide;
              const float a = static_cast<float>(u + m0 * g.bins[0] - at[0]) + (0.5f - part[0]);
              const float b = static_cast<float>(w + m1 * g.bins[1] - at[1]) + (0.5f - part[1]);
              float from, to;
              if (pencil_chord(g, reach, a, b, from, to)) {
                const int b0 = max(first_bin + static_cast<int>(floorf(part[2] + from)), 0);
                const int b1 = min(first_bin + static_cast<int>(floorf(part[2] + to)), g.bins[2] - 1);
                if (b0 <= b1) {
                  const int bins = (u * g.bins[1] + w) * g.bins[2];
                  start = v.bin_start[bins + b0];
                  own = static_cast<unsigned>(v.bin_start[bins + b1 + 1] - start);
                  if (own != 0) own |= 1u << kSiteBits;
                }
              }
            }
            unsigned sum = own;
            for (int offset = 1; offset < kWarpSize; offset *= 2) {
              const unsigned other = __shfl_sync(kAllLanes, sum, (lane - offset) & (kWarpSize - 1));
              if (lane >= offset) sum += other;
            }
            if (own != 0) {
              const unsigned before = sum - own;
              const int run = n_runs + static_cast<int>(before >> kSiteBits);
              runs.before[run] = sites + static_cast<int>(before & kSites);
              runs.offset[run] = start - runs.before[run];
            }
            sum = __shfl_sync(kAllLanes, sum, kWarpSize - 1);
            sites += static_cast<int>(sum & kSites);
            n_runs += static_cast<int>(sum >> kSiteBits);
          }
          if (sites == 0) continue;
          any = true;
          if (lane == 0) runs.before[n_runs] = sites;
          __syncwarp();
          int run = 0;
          int stop = runs.before[1];
          int offset = runs.offset[0];
          for (int k = lane; k < sites; k += kWarpSize) {
            if (k >= stop) {
              do {
                stop = runs.before[++run + 1];
              } while (k >= stop);
              offset = runs.offset[run];
            }
            site(k + offset, x);
            if constexpr (sizeof(Real) < sizeof(double)) {
              if ((k & (31 * kWarpSize)) == 31 * kWarpSize) flush();
            }
          }
          flush();
          __syncwarp();
        }
        if (any) image(shift);
      }
    }
  }
}

// The gradient of one atom from pair terms antisymmetric in the two ends, and its part of the virial. The sum of
// d x force over all pairs is regrouped into the atoms' positions times their gradients and the boxes' shifts times the
// forces from them, so it needs nothing per pair.
struct ForceSums {
  double all[3];
  double vir[6];  // in the order of Sym6
};

template <class Real>
struct Force {
  Total<Real> x, y, z;  // the lane's sums over the sites of the present box
  double unit;          // of the displacements
  ForceSums& sums;      // the warp's, in shared memory and written by its first lane

  __device__ __forceinline__ Force(ForceSums& shared, double length) : unit(length), sums(shared) {
    if (lane_id() == 0) {
      for (double& value : sums.all) value = 0.0;
      for (double& value : sums.vir) value = 0.0;
    }
  }

  __device__ __forceinline__ void add(Real scale, Vector<Real> d) {
    x.add(scale * d.x);
    y.add(scale * d.y);
    z.add(scale * d.z);
  }

  __device__ __forceinline__ void flush() {
    x.flush();
    y.flush();
    z.flush();
  }

  __device__ __forceinline__ void image(math::Vec3 shift) {
    const math::Vec3 box{warp_sum(x.value) * unit, warp_sum(y.value) * unit, warp_sum(z.value) * unit};
    if (lane_id() == 0) {
      sums.all[0] += box.x;
      sums.all[1] += box.y;
      sums.all[2] += box.z;
      outer(shift, {-0.5 * box.x, -0.5 * box.y, -0.5 * box.z});
    }
    x.value = y.value = z.value = 0.0;
  }

  __device__ __forceinline__ void outer(math::Vec3 a, math::Vec3 b) {
    sums.vir[0] += a.x * b.x;
    sums.vir[1] += a.y * b.y;
    sums.vir[2] += a.z * b.z;
    sums.vir[3] += a.y * b.z;
    sums.vir[4] += a.x * b.z;
    sums.vir[5] += a.x * b.y;
  }

  __device__ __forceinline__ void finish(const PencilGrid& g, math::Vec3 xi, int i, const AccumView& acc) {
    if (lane_id() != 0) return;
    const double* h = g.box;
    // from the middle of the box: the gradients add up to zero, so this only keeps the products small
    outer({xi.x - 0.5 * (h[0] + h[3] + h[6]), xi.y - 0.5 * (h[1] + h[4] + h[7]), xi.z - 0.5 * (h[2] + h[5] + h[8])},
          {sums.all[0], sums.all[1], sums.all[2]});
    for (int c = 0; c < 3; ++c) acc.grad[3 * i + c] += sums.all[c];
    for (int c = 0; c < 6; ++c) acc.vir[c * acc.n + i] += sums.vir[c];
  }
};

template <class Real>
__global__ void __launch_bounds__(kWarpBlock, kHeld<Real>)
pencil_cn_kernel(PencilView v, ModelView m, double cutoff, int first, double* __restrict__ cn,
                 unsigned long long* __restrict__ flags) {
  __shared__ Runs runs[kWarpsPerBlock];
  const int i = v.place(first + global_warp());
  if (i < 0) return;
  const double4_32a p = v.pos[i];
  const int row = static_cast<int>(p.w) * m.n_species;
  const Real unit = Centre<Real>::unit(v), unit2 = unit * unit;
  const Real cutoff2 = static_cast<Real>(cutoff * cutoff);
  Total<Real> sum;
  bool coincident = false;
  for_each_site<Real>(v, i, {p.x, p.y, p.z}, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                      [&](int j, const Centre<Real>& x) {
                        int species;
                        const Real r2 = x.to(v, j, species).norm2() * unit2;
                        if (r2 > cutoff2) return;
                        if (r2 < static_cast<Real>(math::kCnExclusionR2)) {
                          coincident = coincident || j != i;
                          return;
                        }
                        const Real slope = counting_radius(m, row + species, Real{}) * inverse_root(r2);
                        sum.add(reciprocal(Real{1} + exponential(static_cast<Real>(math::kKcn) - slope)));
                      },
                      [&] { sum.flush(); }, [](math::Vec3) {});
  const double total = warp_sum(sum.value);
  if (lane_id() == 0) cn[i] = total;
  if (coincident) atomicOr(flags, kCoincident);
}

template <class Real>
__global__ void pencil_contract_kernel(PencilView v, ModelView m, int stride, const double* __restrict__ w,
                                       Real* __restrict__ u) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int S = m.n_species;
  if (index >= static_cast<long long>(v.n) * S) return;
  const int t = static_cast<int>(index / v.n);
  const int j = static_cast<int>(index - static_cast<long long>(t) * v.n);
  const int sj = static_cast<int>(v.pos[j].w);
  const int nref = m.nref[sj];
  const double* block = m.c6ref + (sj * S + t) * kC6Block;
  for (int a = 0; a < stride; ++a) {
    double value = 0.0;
    for (int b = 0; b < nref; ++b) value += w[static_cast<long long>(j) * kRefPad + b] * block[b * kRefPad + a];
    u[index * stride + a] = static_cast<Real>(value);
  }
}

// The pair term at C6 = -1 and ``g``, its derivative with the distance divided by the distance.
template <bool Rational, class Real>
__device__ __forceinline__ Real pair_term(const ModelView& m, int pair, Real r2, Real& g) {
  if constexpr (Rational) return rational_pair(damping(m, pair, Real{}), r2, g);
  double slope;
  const double value = damped_pair(m, m.pair[pair], r2, slope);
  g = static_cast<Real>(slope);
  return static_cast<Real>(value);
}

template <class Real, int M, bool Derivatives, bool Rational, bool Charges>
__global__ void __launch_bounds__(kWarpBlock, (kHeld<Real, M>))
pencil_pair_kernel(PencilView v, ModelView m, double cutoff, int first, const double* __restrict__ w,
                   const double* __restrict__ dw, const double* __restrict__ dwq, const Real* __restrict__ u,
                   Real* __restrict__ dEdcn, AccumView acc) {
  __shared__ Runs runs[kWarpsPerBlock];
  __shared__ ForceSums sums[kWarpsPerBlock];
  const int i = v.place(first + global_warp());
  if (i < 0) return;
  const int stride = reference_stride<Real>(M);
  const double4_32a p = v.pos[i];
  const math::Vec3 xi{p.x, p.y, p.z};
  const int si = static_cast<int>(p.w);
  const int row = si * m.n_species;
  const Real* ui = u + static_cast<long long>(si) * v.n * stride;
  const Real unit = Centre<Real>::unit(v), unit2 = unit * unit;
  const Real cutoff2 = static_cast<Real>(cutoff * cutoff);
  Real wi[M], dwi[M], dwqi[Charges ? M : 1];
#pragma unroll
  for (int a = 0; a < M; ++a) {
    wi[a] = static_cast<Real>(w[static_cast<long long>(i) * kRefPad + a]);
    dwi[a] = Derivatives ? static_cast<Real>(dw[static_cast<long long>(i) * kRefPad + a]) : Real{};
    if constexpr (Charges) dwqi[a] = static_cast<Real>(dwq[static_cast<long long>(i) * kRefPad + a]);
  }
  Total<Real> energy, by_cn, by_q;
  Force<Real> force(sums[threadIdx.x / kWarpSize], unit);
  for_each_site<Real>(v, i, xi, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                      [&](int j, const Centre<Real>& x) {
                        int species;
                        const Vector<Real> d = x.to(v, j, species);
                        const Real r2 = d.norm2() * unit2;
                        Real uj[M];  // loaded with the position: most sites are within the cutoff
                        load_references<M>(ui + static_cast<long long>(j) * stride, uj);
                        if (r2 > cutoff2 || r2 < static_cast<Real>(DBL_EPSILON)) return;
                        Real gdisp;
                        const Real edisp = pair_term<Rational>(m, row + species, r2, gdisp);
                        Real c6 = uj[0] * wi[0], dc6 = uj[0] * dwi[0];  // (weights beyond an atom's references are zero)
#pragma unroll
                        for (int a = 1; a < M; ++a) {
                          c6 = fma(uj[a], wi[a], c6);
                          dc6 = fma(uj[a], dwi[a], dc6);
                        }
                        energy.add(c6 * edisp);
                        if constexpr (Derivatives) {
                          by_cn.add(dc6 * edisp);
                          force.add(c6 * gdisp, d);
                        }
                        if constexpr (Charges) {
                          Real dc6q = uj[0] * dwqi[0];
#pragma unroll
                          for (int a = 1; a < M; ++a) dc6q = fma(uj[a], dwqi[a], dc6q);
                          by_q.add(dc6q * edisp);
                        }
                      },
                      [&] {
                        energy.flush();
                        if constexpr (Derivatives) {
                          by_cn.flush();
                          force.flush();
                        }
                        if constexpr (Charges) by_q.flush();
                      },
                      [&](math::Vec3 shift) {
                        if constexpr (Derivatives) force.image(shift);
                      });
  const int atom = v.atom[i];
  const double e = warp_sum(energy.value);
  if (lane_id() == 0) acc.e_pair[atom] = -0.5 * e;
  if constexpr (Derivatives) {
    const double g = warp_sum(by_cn.value), gq = Charges ? warp_sum(by_q.value) : 0.0;
    if (lane_id() == 0) {
      if constexpr (Charges) {
        acc.g[atom] -= g;
        acc.gq[atom] -= gq;
      } else {
        dEdcn[i] = static_cast<Real>(-g);
      }
    }
    force.finish(v.grid, xi, atom, acc);
  }
}

template <class Real>
__global__ void __launch_bounds__(kWarpBlock, kHeld<Real>)
pencil_cn_reverse_kernel(PencilView v, ModelView m, double cutoff, int first, const Real* __restrict__ dEdcn,
                         AccumView acc) {
  __shared__ Runs runs[kWarpsPerBlock];
  __shared__ ForceSums sums[kWarpsPerBlock];
  const int i = v.place(first + global_warp());
  if (i < 0) return;
  const double4_32a p = v.pos[i];
  const math::Vec3 xi{p.x, p.y, p.z};
  const int row = static_cast<int>(p.w) * m.n_species;
  const Real unit = Centre<Real>::unit(v), unit2 = unit * unit;
  const Real cutoff2 = static_cast<Real>(cutoff * cutoff);
  const Real gi = dEdcn[i];
  Force<Real> force(sums[threadIdx.x / kWarpSize], unit);
  for_each_site<Real>(v, i, xi, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                      [&](int j, const Centre<Real>& x) {
                        int species;
                        const Vector<Real> d = x.to(v, j, species);
                        const Real r2 = d.norm2() * unit2;
                        const Real gj = dEdcn[j];
                        if (r2 > cutoff2 || r2 < static_cast<Real>(math::kCnExclusionR2)) return;
                        const Real back = inverse_root(r2);
                        const Real slope = counting_radius(m, row + species, Real{}) * back;
                        const Real e = exponential(static_cast<Real>(math::kKcn) - slope);
                        const Real count = reciprocal(Real{1} + e);
                        // the count's derivative is -count (1 - count) slope / r, and 1 - count = e count
                        force.add((gi + gj) * (e * count * count) * slope * (back * back), d);
                      },
                      [&] { force.flush(); }, [&](math::Vec3 shift) { force.image(shift); });
  force.finish(v.grid, xi, v.atom[i], acc);
}

__global__ void to_grid_kernel(const int* __restrict__ atom, long long total, const double* __restrict__ by_atom,
                               double* __restrict__ values) {
  const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < total) values[k] = by_atom[static_cast<long long>(atom[k / kRefPad]) * kRefPad + k % kRefPad];
}

__global__ void to_atoms_kernel(const int* __restrict__ atom, int n, const double* __restrict__ values,
                                double* __restrict__ by_atom) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) by_atom[atom[i]] = values[i];
}

template <class Real>
__global__ void add_by_atom_kernel(const int* __restrict__ atom, int n, const double* __restrict__ by_atom,
                                   Real* __restrict__ values) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) values[i] = static_cast<Real>(values[i] + by_atom[atom[i]]);
}

__global__ void place_kernel(const int* __restrict__ atom, int n, int* __restrict__ place) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) place[atom[i]] = i;
}

__global__ void gather_places_kernel(const int* __restrict__ place, const int* __restrict__ atoms, int count,
                                     int* __restrict__ rows) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) rows[i] = place[atoms[i]];
}

// Call ``launch(first, blocks)`` for groups of atoms, one warp for each atom.
template <class Launch>
void launch_atoms(int n, cudaStream_t stream, Launch&& launch) {
  for (int first = 0; first < n; first += kLaunchAtoms) {
    launch(first, static_cast<unsigned>((std::min(n - first, kLaunchAtoms) + kWarpsPerBlock - 1) / kWarpsPerBlock));
    VF_LAUNCH_CHECK(stream);
  }
}

}  // namespace

PencilSearch::PencilSearch(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters)
    : stream_(stream),
      sent_(Event::create()),
      scalars_(pool, stream, counters),
      key_(pool, stream, counters),
      sorted_key_(pool, stream, counters),
      index_(pool, stream, counters),
      atom_(pool, stream, counters),
      bin_start_(pool, stream, counters),
      rows_(pool, stream, counters),
      pos_(pool, stream, counters),
      whole_(pool, stream, counters),
      sort_temp_(pool, stream, counters) {}

bool PencilSearch::sort(const GeometryView& geometry, const Lattice& lattice, double cutoff, bool single) {
  n_ = geometry.n;
  single_ = single;
  const auto n = static_cast<std::size_t>(n_);
  scalars_.resize(7);
  host_scalars_.reserve(7);
  double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
  if (lattice.n_active == 3) {
    scalars_.zero_async();
  } else {
    unsigned long long* host = host_scalars_.data();
    host[0] = 0;
    for (int k = 0; k < 3; ++k) {
      host[1 + k] = ~0ULL;
      host[4 + k] = 0;
    }
    scalars_.upload_async(host, 7);
    PencilGrid basis;
    std::copy(lattice.inverse.begin(), lattice.inverse.end(), basis.inverse);
    const int blocks = std::min((n_ + kBoundThreads - 1) / kBoundThreads, kBoundBlocks);
    bounds_kernel<<<blocks, kBoundThreads, 0, stream_>>>(geometry.pos, n_, basis, scalars_.data());
    VF_LAUNCH_CHECK(stream_);
    scalars_.download_async(host, 7);
    VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (host[0] != 0) fail(ErrorCode::InvalidGeometry, "positions must be finite");
    for (int k = 0; k < 3; ++k) {
      lo[k] = from_ordered_bits(host[1 + k]);
      hi[k] = from_ordered_bits(host[4 + k]);
    }
  }
  if (!make_pencil_grid(lattice, lo, hi, n, cutoff, grid_)) return false;

  const long long bins = grid_.n_bins();
  key_.resize(n);
  sorted_key_.resize(n);
  index_.resize(n);
  atom_.resize(n);
  pos_.resize(n);
  if (single) whole_.resize(n);
  bin_start_.resize(static_cast<std::size_t>(bins) + 1);
  const int blocks = (n_ + 255) / 256;
  key_kernel<<<blocks, 256, 0, stream_>>>(geometry.pos, n_, grid_, key_.data(), index_.data(), scalars_.data());
  VF_LAUNCH_CHECK(stream_);
  int end_bit = 1;
  while ((1LL << end_bit) < bins) ++end_bit;
  std::size_t bytes = 0;
  VF_CUDA_CHECK(sort_pairs(nullptr, bytes, key_.data(), sorted_key_.data(), index_.data(), atom_.data(), n_, 0, end_bit,
                           stream_));
  sort_temp_.resize(bytes);
  VF_CUDA_CHECK(sort_pairs(sort_temp_.data(), bytes, key_.data(), sorted_key_.data(), index_.data(), atom_.data(), n_, 0,
                           end_bit, stream_));
  gather_kernel<<<blocks, 256, 0, stream_>>>(geometry.pos, n_, grid_, atom_.data(), pos_.data(),
                                               single ? whole_.data() : nullptr);
  VF_LAUNCH_CHECK(stream_);
  pencil_start_kernel<<<static_cast<unsigned>((bins + 1 + 255) / 256), 256, 0, stream_>>>(sorted_key_.data(), n_, bins,
                                                                                        bin_start_.data());
  VF_LAUNCH_CHECK(stream_);
  return true;
}

PencilView PencilSearch::view() const noexcept {
  return {grid_, pos_.data(), single_ ? whole_.data() : nullptr, atom_.data(), bin_start_.data(), n_, nullptr, n_};
}

PencilView PencilSearch::view_of(const int* atoms, std::int32_t count) {
  PencilView v = view();
  v.count = count;
  if (count == 0) return v;
  // The places in rising order, so that warps next to each other read the same sites. The buffers of the sort are free.
  place_kernel<<<(n_ + 255) / 256, 256, 0, stream_>>>(atom_.data(), n_, index_.data());
  VF_LAUNCH_CHECK(stream_);
  gather_places_kernel<<<(count + 255) / 256, 256, 0, stream_>>>(index_.data(), atoms, count, key_.data());
  VF_LAUNCH_CHECK(stream_);
  rows_.resize(static_cast<std::size_t>(count));
  int end_bit = 1;
  while ((n_ - 1) >> end_bit != 0) ++end_bit;
  std::size_t bytes = 0;
  VF_CUDA_CHECK(sort_pairs(nullptr, bytes, key_.data(), rows_.data(), atoms, sorted_key_.data(), count, 0, end_bit, stream_));
  sort_temp_.resize(bytes);
  VF_CUDA_CHECK(sort_pairs(sort_temp_.data(), bytes, key_.data(), rows_.data(), atoms, sorted_key_.data(), count, 0, end_bit,
                           stream_));
  v.rows = rows_.data();
  return v;
}

void PencilSearch::send_flags() {
  scalars_.download_async(host_scalars_.data(), 1);
  sent_.record(stream_);
}

unsigned long long PencilSearch::wait_flags() {
  VF_CUDA_CHECK(cudaEventSynchronize(sent_.get()));
  return host_scalars_.data()[0];
}

template <class Real>
void launch_pencil_cn(const PencilView& v, const ModelView& m, double cutoff, double* cn, unsigned long long* flags,
                      cudaStream_t stream) {
  launch_atoms(v.count, stream, [&](int first, unsigned blocks) {
    pencil_cn_kernel<Real><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, cn, flags);
  });
}

template <class Real>
void launch_pencil_contract(const PencilView& v, const ModelView& m, const double* w, Real* u, cudaStream_t stream) {
  constexpr int threads = 128;
  const long long total = static_cast<long long>(v.n) * m.n_species;
  pencil_contract_kernel<Real><<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0, stream>>>(
      v, m, reference_stride<Real>(m.max_nref), w, u);
  VF_LAUNCH_CHECK(stream);
}

template <class Real>
void launch_pencil_pair(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                        const Real* u, Real* dEdcn, const AccumView& acc, cudaStream_t stream) {
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    constexpr int M = decltype(max_nref)::value;
    const auto launch = [&](auto derivatives, auto rational) {
      constexpr bool D = decltype(derivatives)::value, R = decltype(rational)::value;
      launch_atoms(v.count, stream, [&](int first, unsigned blocks) {
        pencil_pair_kernel<Real, M, D, R, false><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, nullptr, u,
                                                                                    dEdcn, acc);
      });
    };
    if (m.damping != 0) {
      dw != nullptr ? launch(std::true_type{}, std::false_type{}) : launch(std::false_type{}, std::false_type{});
    } else {
      dw != nullptr ? launch(std::true_type{}, std::true_type{}) : launch(std::false_type{}, std::true_type{});
    }
  });
}

void launch_pencil_pair_d4(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                           const double* dwq, const double* u, const AccumView& acc, cudaStream_t stream) {
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    constexpr int M = decltype(max_nref)::value;
    launch_atoms(v.count, stream, [&](int first, unsigned blocks) {
      double* none = nullptr;
      if (dw != nullptr) {
        pencil_pair_kernel<double, M, true, true, true><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, dwq, u,
                                                                                           none, acc);
      } else {
        pencil_pair_kernel<double, M, false, true, false><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, dwq,
                                                                                             u, none, acc);
      }
    });
  });
}

void launch_to_grid(const PencilView& v, const double* by_atom, double* values, cudaStream_t stream) {
  const auto total = static_cast<long long>(v.n) * kRefPad;
  to_grid_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(v.atom, total, by_atom, values);
  VF_LAUNCH_CHECK(stream);
}

void launch_to_atoms(const PencilView& v, const double* values, double* by_atom, cudaStream_t stream) {
  to_atoms_kernel<<<(v.n + 255) / 256, 256, 0, stream>>>(v.atom, v.n, values, by_atom);
  VF_LAUNCH_CHECK(stream);
}

template <class Real>
void launch_add_by_atom(const PencilView& v, const double* by_atom, Real* values, cudaStream_t stream) {
  add_by_atom_kernel<Real><<<(v.n + 255) / 256, 256, 0, stream>>>(v.atom, v.n, by_atom, values);
  VF_LAUNCH_CHECK(stream);
}

template <class Real>
void launch_pencil_cn_reverse(const PencilView& v, const ModelView& m, double cutoff, const Real* dEdcn,
                              const AccumView& acc, cudaStream_t stream) {
  launch_atoms(v.count, stream, [&](int first, unsigned blocks) {
    pencil_cn_reverse_kernel<Real><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, dEdcn, acc);
  });
}

#define VF_PENCILS(Real)                                                                                              \
  template void launch_pencil_cn<Real>(const PencilView&, const ModelView&, double, double*, unsigned long long*,     \
                                       cudaStream_t);                                                                 \
  template void launch_pencil_contract<Real>(const PencilView&, const ModelView&, const double*, Real*, cudaStream_t); \
  template void launch_pencil_pair<Real>(const PencilView&, const ModelView&, double, const double*, const double*,   \
                                         const Real*, Real*, const AccumView&, cudaStream_t);                         \
  template void launch_add_by_atom<Real>(const PencilView&, const double*, Real*, cudaStream_t);                       \
  template void launch_pencil_cn_reverse<Real>(const PencilView&, const ModelView&, double, const Real*,              \
                                               const AccumView&, cudaStream_t);
VF_PENCILS(double)
VF_PENCILS(float)
#undef VF_PENCILS

}  // namespace vanderfast::cuda

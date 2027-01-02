#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "../core/pencil_grid.hpp"
#include "cub_primitives.cuh"
#include "cuda_check.cuh"
#include "device_util.cuh"
#include "pencils.cuh"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {

namespace {

constexpr int kPencils = 256;               // pencils that an atom looks at together
constexpr int kSiteBits = 26;               // of a count of sites, below a count of runs
constexpr unsigned kSites = (1u << kSiteBits) - 1;
constexpr int kLaunchAtoms = 1 << 18;       // keeps a launch short on GPUs that also drive a display
constexpr int kBoundThreads = 128;
constexpr int kBoundBlocks = 256;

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
                              const int* __restrict__ atom, double4_32a* __restrict__ sorted) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const double4_32a x = pos[atom[i]];
  double boxes[3];
  const math::Vec3 moved = into_box(grid, {x.x, x.y, x.z}, boxes);
  sorted[i] = make_double4_32a(moved.x, moved.y, moved.z, x.w);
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

// Call ``site(j, x)`` for the sites that may lie within ``reach`` of the atom at ``xi``, with x = xi moved so that
// pos[j] - x is the displacement. Each lane of the warp gets every 32nd site, in a fixed order. ``image(shift)`` follows
// the sites of each box, which are those of the grid's own moved by ``shift``.
template <class Site, class Image>
__device__ __forceinline__ void for_each_site(const PencilView& v, math::Vec3 xi, float reach, Runs& runs, Site&& site,
                                              Image&& image) {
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
        const math::Vec3 x{xi.x - shift.x, xi.y - shift.y, xi.z - shift.z};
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
          }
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

struct Force {
  math::Vec3 box{0.0, 0.0, 0.0};  // the lane's sum over the sites of the present box
  ForceSums& sums;                // the warp's, in shared memory and written by its first lane

  __device__ __forceinline__ explicit Force(ForceSums& shared) : sums(shared) {
    if (lane_id() == 0) {
      for (double& value : sums.all) value = 0.0;
      for (double& value : sums.vir) value = 0.0;
    }
  }

  __device__ __forceinline__ void add(double scale, math::Vec3 d) {
    box.x += scale * d.x;
    box.y += scale * d.y;
    box.z += scale * d.z;
  }

  __device__ __forceinline__ void image(math::Vec3 shift) {
    box = {warp_sum(box.x), warp_sum(box.y), warp_sum(box.z)};
    if (lane_id() == 0) {
      sums.all[0] += box.x;
      sums.all[1] += box.y;
      sums.all[2] += box.z;
      outer(shift, {-0.5 * box.x, -0.5 * box.y, -0.5 * box.z});
    }
    box = {0.0, 0.0, 0.0};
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

__global__ void pencil_cn_kernel(PencilView v, ModelView m, double cutoff, int first, double* __restrict__ cn,
                                 unsigned long long* __restrict__ flags) {
  __shared__ Runs runs[kWarpsPerBlock];
  const int i = first + global_warp();
  if (i >= v.n) return;
  const double4_32a p = v.pos[i];
  const math::Vec3 xi{p.x, p.y, p.z};
  const PairConst* row = m.pair + static_cast<int>(p.w) * m.n_species;
  const double cutoff2 = cutoff * cutoff;
  double sum = 0.0;
  bool coincident = false;
  for_each_site(v, xi, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                [&](int j, math::Vec3 x) {
                  const double4_32a q = v.pos[j];
                  const double r2 = math::norm2({q.x - x.x, q.y - x.y, q.z - x.z});
                  if (r2 > cutoff2) return;
                  if (r2 < math::kCnExclusionR2) {
                    coincident = coincident || j != i;
                    return;
                  }
                  const double e = exp(math::kKcn - math::kKcn * row[static_cast<int>(q.w)].rc_cn * rsqrt(r2));
                  sum += 1.0 / (1.0 + e);
                },
                [](math::Vec3) {});
  sum = warp_sum(sum);
  if (lane_id() == 0) cn[i] = sum;
  if (coincident) atomicOr(flags, kCoincident);
}

__global__ void pencil_contract_kernel(PencilView v, ModelView m, int stride, const double* __restrict__ w,
                                       double* __restrict__ u) {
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
    u[index * stride + a] = value;
  }
}

template <int M, bool Derivatives, bool Rational>
__global__ void pencil_pair_kernel(PencilView v, ModelView m, double cutoff, int first, const double* __restrict__ w,
                                   const double* __restrict__ dw, const double* __restrict__ u,
                                   double* __restrict__ dEdcn, AccumView acc) {
  __shared__ Runs runs[kWarpsPerBlock];
  __shared__ ForceSums sums[kWarpsPerBlock];
  const int i = first + global_warp();
  if (i >= v.n) return;
  const int stride = reference_stride(m.max_nref);
  const double4_32a p = v.pos[i];
  const math::Vec3 xi{p.x, p.y, p.z};
  const int si = static_cast<int>(p.w);
  const int nref = m.nref[si];
  const PairConst* row = m.pair + si * m.n_species;
  const double* ui = u + static_cast<long long>(si) * v.n * stride;
  const double cutoff2 = cutoff * cutoff;
  double wi[M], dwi[M];
#pragma unroll
  for (int a = 0; a < M; ++a) {
    wi[a] = w[static_cast<long long>(i) * kRefPad + a];
    dwi[a] = Derivatives ? dw[static_cast<long long>(i) * kRefPad + a] : 0.0;
  }
  double energy = 0.0;
  double by_cn = 0.0;
  Force force(sums[threadIdx.x / kWarpSize]);
  for_each_site(v, xi, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                [&](int j, math::Vec3 x) {
                  const double4_32a q = v.pos[j];
                  const math::Vec3 d{q.x - x.x, q.y - x.y, q.z - x.z};
                  const double r2 = math::norm2(d);
                  if (r2 > cutoff2 || r2 < DBL_EPSILON) return;
                  double edisp, gdisp;
                  const PairConst& pc = row[static_cast<int>(q.w)];
                  if constexpr (Rational) {
                    // one division for both terms: t6 = 1 / (r^6 + r0^6) and t8 = 1 / (r^8 + r0^8)
                    const double r4 = r2 * r2;
                    const double a = r4 * r2 + pc.r0_6;
                    const double b = r4 * r4 + pc.r0_8;
                    const double both = 1.0 / (a * b);
                    const double t6 = both * b;
                    const double t8 = both * a;
                    const double e8 = m.s8 * pc.kappa * t8;
                    edisp = m.s6 * t6 + e8;
                    gdisp = -2.0 * r4 * (3.0 * m.s6 * t6 * t6 + 4.0 * e8 * (r2 * t8));
                  } else {
                    edisp = damped_pair(m, pc, r2, gdisp);
                  }
                  const double* uj = ui + static_cast<long long>(j) * stride;
                  double c6 = 0.0;
                  double dc6 = 0.0;
#pragma unroll
                  for (int a = 0; a < M; ++a) {
                    if (a >= nref) break;
                    const double value = uj[a];
                    c6 += value * wi[a];
                    if constexpr (Derivatives) dc6 += value * dwi[a];
                  }
                  energy += c6 * edisp;
                  if constexpr (Derivatives) {
                    by_cn += dc6 * edisp;
                    force.add(c6 * gdisp, d);
                  }
                },
                [&](math::Vec3 shift) {
                  if constexpr (Derivatives) force.image(shift);
                });
  const int atom = v.atom[i];
  energy = warp_sum(energy);
  if (lane_id() == 0) acc.e_pair[atom] = -0.5 * energy;
  if constexpr (Derivatives) {
    by_cn = warp_sum(by_cn);
    if (lane_id() == 0) dEdcn[i] = -by_cn;
    force.finish(v.grid, xi, atom, acc);
  }
}

__global__ void pencil_cn_reverse_kernel(PencilView v, ModelView m, double cutoff, int first,
                                         const double* __restrict__ dEdcn, AccumView acc) {
  __shared__ Runs runs[kWarpsPerBlock];
  __shared__ ForceSums sums[kWarpsPerBlock];
  const int i = first + global_warp();
  if (i >= v.n) return;
  const double4_32a p = v.pos[i];
  const math::Vec3 xi{p.x, p.y, p.z};
  const PairConst* row = m.pair + static_cast<int>(p.w) * m.n_species;
  const double cutoff2 = cutoff * cutoff;
  const double gi = dEdcn[i];
  Force force(sums[threadIdx.x / kWarpSize]);
  for_each_site(v, xi, pencil_reach(cutoff), runs[threadIdx.x / kWarpSize],
                [&](int j, math::Vec3 x) {
                  const double4_32a q = v.pos[j];
                  const math::Vec3 d{q.x - x.x, q.y - x.y, q.z - x.z};
                  const double r2 = math::norm2(d);
                  if (r2 > cutoff2 || r2 < math::kCnExclusionR2) return;
                  const double back = rsqrt(r2);
                  const double slope = math::kKcn * row[static_cast<int>(q.w)].rc_cn * back;
                  const double e = exp(math::kKcn - slope);
                  const double count = 1.0 / (1.0 + e);
                  // the count's derivative is -count (1 - count) slope / r, and 1 - count = e count
                  force.add((gi + dEdcn[j]) * (e * count * count) * slope * (back * back), d);
                },
                [&](math::Vec3 shift) { force.image(shift); });
  force.finish(v.grid, xi, v.atom[i], acc);
}

unsigned warp_blocks(int atoms) { return static_cast<unsigned>((atoms + kWarpsPerBlock - 1) / kWarpsPerBlock); }

// Call ``launch(first, blocks)`` for groups of atoms, one warp for each atom.
template <class Launch>
void launch_atoms(int n, cudaStream_t stream, Launch&& launch) {
  for (int first = 0; first < n; first += kLaunchAtoms) {
    launch(first, warp_blocks(std::min(n - first, kLaunchAtoms)));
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
      pos_(pool, stream, counters),
      sort_temp_(pool, stream, counters) {}

bool PencilSearch::sort(const GeometryView& geometry, const Lattice& lattice, double cutoff) {
  n_ = geometry.n;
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
  gather_kernel<<<blocks, 256, 0, stream_>>>(geometry.pos, n_, grid_, atom_.data(), pos_.data());
  VF_LAUNCH_CHECK(stream_);
  pencil_start_kernel<<<static_cast<unsigned>((bins + 1 + 255) / 256), 256, 0, stream_>>>(sorted_key_.data(), n_, bins,
                                                                                        bin_start_.data());
  VF_LAUNCH_CHECK(stream_);
  return true;
}

PencilView PencilSearch::view() const noexcept { return {grid_, pos_.data(), atom_.data(), bin_start_.data(), n_}; }

void PencilSearch::send_flags() {
  scalars_.download_async(host_scalars_.data(), 1);
  sent_.record(stream_);
}

unsigned long long PencilSearch::wait_flags() {
  VF_CUDA_CHECK(cudaEventSynchronize(sent_.get()));
  return host_scalars_.data()[0];
}

void launch_pencil_cn(const PencilView& v, const ModelView& m, double cutoff, double* cn, unsigned long long* flags,
                      cudaStream_t stream) {
  launch_atoms(v.n, stream, [&](int first, unsigned blocks) {
    pencil_cn_kernel<<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, cn, flags);
  });
}

void launch_pencil_contract(const PencilView& v, const ModelView& m, const double* w, double* u, cudaStream_t stream) {
  constexpr int threads = 128;
  const long long total = static_cast<long long>(v.n) * m.n_species;
  pencil_contract_kernel<<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0, stream>>>(
      v, m, reference_stride(m.max_nref), w, u);
  VF_LAUNCH_CHECK(stream);
}

void launch_pencil_pair(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                        const double* u, double* dEdcn, const AccumView& acc, cudaStream_t stream) {
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    constexpr int M = decltype(max_nref)::value;
    launch_atoms(v.n, stream, [&](int first, unsigned blocks) {
      if (m.damping != 0) {
        if (dw != nullptr) {
          pencil_pair_kernel<M, true, false><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, u, dEdcn, acc);
        } else {
          pencil_pair_kernel<M, false, false><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, u, dEdcn,
                                                                               acc);
        }
      } else if (dw != nullptr) {
        pencil_pair_kernel<M, true, true><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, u, dEdcn, acc);
      } else {
        pencil_pair_kernel<M, false, true><<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, w, dw, u, dEdcn, acc);
      }
    });
  });
}

void launch_pencil_cn_reverse(const PencilView& v, const ModelView& m, double cutoff, const double* dEdcn,
                              const AccumView& acc, cudaStream_t stream) {
  launch_atoms(v.n, stream, [&](int first, unsigned blocks) {
    pencil_cn_reverse_kernel<<<blocks, kWarpBlock, 0, stream>>>(v, m, cutoff, first, dEdcn, acc);
  });
}

}  // namespace vanderfast::cuda

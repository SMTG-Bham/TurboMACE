#include "pipeline.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "../common/d3_math.hpp"
#include "../common/env.hpp"
#include "../core/neighbor_reuse.hpp"
#include "kernels.cuh"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {

namespace {

constexpr long long kBruteForceLimit = 1LL << 24;  // candidate pairs for the O(N^2) builder

__global__ void check_movement(const double4_32a* pos, const double* ref, int n,
                               AffineDeformation transform, bool reuse, unsigned long long* result) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto x = pos[i];
  if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z)) {
    atomicOr(result + 1, 1ULL);
    return;
  }
  if (!reuse) return;
  double u2 = 0;
  for (int c = 0; c < 3; ++c) {
    const double affine = ref[3*i] * transform.value[c] +
        ref[3*i+1] * transform.value[3+c] + ref[3*i+2] * transform.value[6+c];
    const double u = (c == 0 ? x.x : c == 1 ? x.y : x.z) - affine;
    u2 += u * u;
  }
  // Squared distances are nonnegative, so IEEE bit order equals numeric order.
  if (!isfinite(u2)) atomicOr(result + 1, 2ULL);
  else atomicMax(result, static_cast<unsigned long long>(__double_as_longlong(u2)));
}

__global__ void unpack_reference(const double4_32a* pos, double* ref, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { ref[3*i] = pos[i].x; ref[3*i+1] = pos[i].y; ref[3*i+2] = pos[i].z; }
}

// Bin the search basis with bins of about half the largest radius, capped at
// max(64, 4N) bins. The stencil reach is conservative for every direction.
CellGrid make_grid(const Lattice& lattice, const double* x, std::size_t n, double rmax) {
  CellGrid grid;
  std::memcpy(grid.inverse, lattice.inverse.data(), sizeof(grid.inverse));
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      const double s = x[3 * i] * grid.inverse[k] + x[3 * i + 1] * grid.inverse[3 + k] +
                       x[3 * i + 2] * grid.inverse[6 + k];
      lo[k] = i == 0 ? s : std::min(lo[k], s);
      hi[k] = i == 0 ? s : std::max(hi[k], s);
    }
  }
  const double width = rmax / 2.0;
  double extent[3];
  for (int k = 0; k < 3; ++k) {
    grid.periodic[k] = lattice.pbc[static_cast<std::size_t>(k)] ? 1 : 0;
    if (grid.periodic[k]) {
      if (std::max(std::fabs(lo[k]), std::fabs(hi[k])) > 1.0e9) {
        fail(ErrorCode::InvalidGeometry, "positions are too far outside the periodic cell");
      }
      extent[k] = lattice.spacing[static_cast<std::size_t>(k)];
    } else {
      extent[k] = hi[k] - lo[k];
      grid.origin[k] = lo[k];
    }
    grid.nb[k] = extent[k] > 0.0 ? std::max(1, static_cast<int>(std::floor(extent[k] / width))) : 1;
  }
  const long long limit = std::max<long long>(64, 4 * static_cast<long long>(n));
  while (grid.bins() > limit) {
    int largest = 0;
    for (int k = 1; k < 3; ++k) {
      if (grid.nb[k] > grid.nb[largest]) largest = k;
    }
    grid.nb[largest] = std::max(1, grid.nb[largest] / 2);
  }
  for (int k = 0; k < 3; ++k) {
    if (grid.periodic[k]) {
      grid.scale[k] = grid.nb[k];
      grid.reach[k] = static_cast<int>(std::floor(rmax * grid.nb[k] / extent[k])) + 1;
    } else if (extent[k] > 0.0) {
      grid.scale[k] = grid.nb[k] / extent[k];
      grid.reach[k] = std::min(static_cast<int>(std::floor(rmax * grid.scale[k])) + 1, grid.nb[k] - 1);
    } else {
      grid.scale[k] = 0.0;
      grid.reach[k] = 0;
    }
    if (grid.reach[k] > (1 << 20)) {
      fail(ErrorCode::InvalidGeometry, "the cell is too thin for the cutoff");
    }
  }
  return grid;
}

}  // namespace

int checked_device(int device) {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess || count == 0) {
    cudaGetLastError();
    fail(ErrorCode::CudaUnavailable,
         std::string("no CUDA device is available (") + cudaGetErrorString(status) + ")");
  }
  if (device < 0 || device >= count) {
    fail(ErrorCode::InvalidArgument, "CUDA device " + std::to_string(device) + " does not exist (" +
                                         std::to_string(count) + " available)");
  }
  return device;
}

bool NeighborCache::needs_rebuild(const Geometry& geometry, const Lattice& lattice,
                                  const std::array<double, kViewCount>& radius, double skin) const {
  return neighbor_rebuild_needed(valid, positions_, pbc_, radius_, inverse_, geometry, lattice, radius, skin);
}

void NeighborCache::ensure(const Geometry& geometry, const Lattice& lattice, const GeometryView& g, double4_32a* positions,
                           const std::array<double, kViewCount>& radius,
                           const ContextOptions& options, bool canonical_atm, EvalInfo& info,
                           ContextStats& stats) {
  if (!needs_rebuild(geometry, lattice, radius, options.skin)) {
    info.builder = builder_;
    graph.move(g, positions);
    return;
  }
  const std::size_t n = geometry.n_atoms;
  valid = false;
  BandSpec bands = make_bands(radius);
  bands.canonical_atm = canonical_atm ? 1 : 0;
  if (canonical_atm) bands.whole = std::max(bands.view_band[kViewCn], bands.view_band[kViewPair]);
  if (canonical_atm && bands.whole == 0 && bands.view_band[kViewAtm] >= 0) bands.split = 1;
  for (int k = 0; k < 3; ++k) bands.axis[k] = lattice.inverse[static_cast<std::size_t>(3 * k)];
  const double rmax = std::max({radius[0], radius[1], radius[2]});
  ImageBox box;
  const std::array<int, 3> range = move_into_cell(lattice, geometry.positions, n, rmax, shift_);
  box.images = 1;
  for (int k = 0; k < 3; ++k) {
    box.range[k] = range[static_cast<std::size_t>(k)];
    box.images = checked_mul<long long>(box.images, 2LL * box.range[k] + 1, "image count");
  }
  const long long candidates = checked_mul<long long>(
      checked_mul<long long>(box.images, static_cast<long long>(n), "candidate count"),
      static_cast<long long>(n), "candidate count");
  const bool brute = graph.has_partners() || options.builder == NeighborBuilder::BruteForce ||
                     (options.builder == NeighborBuilder::Auto && candidates <= kBruteForceLimit);
  graph.set_shift(shift_.data(), n);
  graph.move(g, positions);
  const double min_r2 =
      brute ? graph.build_brute_force(g, box, bands)
            : graph.build_cell_bins(g, box, make_grid(lattice, geometry.positions, n, rmax), bands);
  builder_ = brute ? "brute_force" : "cell_bins";
  stats.rebuilds += 1;
  if (options.reject_coincident && min_r2 < math::kCnExclusionR2) {
    fail(ErrorCode::CoincidentSites,
         "two distinct lattice sites are closer than 1e-6 bohr; the input geometry is unphysical");
  }
  positions_.assign(geometry.positions, geometry.positions + 3 * n);
  cell_ = geometry.cell;
  pbc_ = geometry.pbc;
  radius_ = radius;
  basis_ = lattice.basis;
  inverse_ = lattice.inverse;
  device_reference_valid_ = false;
  valid = true;
  info.rebuilt = true;
  info.builder = builder_;
}

void NeighborCache::check_device(const Geometry& geometry, const Lattice& lattice, const GeometryView& g,
                                 const std::array<double, kViewCount>& radius, double skin) {
  const std::size_t n = geometry.n_atoms;
  may_reuse_ = valid && positions_.size() == 3*n && pbc_ == geometry.pbc && radius_ == radius && skin > 0;
  for (int k = 0; k < 3; ++k)
    if (geometry.pbc[k] && skin >= 2 * lattice.spacing[k]) may_reuse_ = false;
  const auto transform = affine_deformation(inverse_, lattice.basis);
  strain_ = may_reuse_ ? strain_bound(transform) : 0;
  const double rmax = std::max({radius[0], radius[1], radius[2]});
  if (!(strain_ * rmax < skin)) may_reuse_ = false;
  if (may_reuse_ && !device_reference_valid_) {
    reference_dev_.upload_async(positions_.data(), 3*n);
    device_reference_valid_ = true;
  }
  movement_.resize(2);
  movement_.zero_async();
  movement_host_.reserve(2);
  if (n) {
    check_movement<<<(n+127)/128,128,0,stream_>>>(g.pos, reference_dev_.data(),
        static_cast<int>(n), transform, may_reuse_, movement_.data());
    VF_CUDA_CHECK(cudaGetLastError());
  }
  movement_.download_async(movement_host_.data(), 2);
}

void NeighborCache::ensure_device(const Geometry& geometry, const Lattice& lattice,
                                  const GeometryView& g, double4_32a* positions,
                                  const std::array<double, kViewCount>& radius,
                                  const ContextOptions& options, bool canonical_atm,
                                  EvalInfo& info, ContextStats& stats, bool checked) {
  const std::size_t n = geometry.n_atoms;
  if (!checked) check_device(geometry, lattice, g, radius, options.skin);
  // TODO(perf, #479): combine this 16-byte decision with the MACE adapter's Verlet
  // check. Keeping it native avoids downloading coordinates on every step.
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  if (movement_host_.data()[1] & 1ULL) {
    invalidate();
    fail(ErrorCode::InvalidGeometry, "positions must be finite");
  }
  double max_d2 = 0;
  std::memcpy(&max_d2, movement_host_.data(), sizeof(double));
  const double rmax = std::max({radius[0], radius[1], radius[2]});
  if (may_reuse_ && movement_host_.data()[1] == 0 && 2 * std::sqrt(max_d2) + strain_ * rmax < options.skin) {
    info.builder = builder_;
    graph.move(g, positions);
    return;
  }
  reference_dev_.resize(3*n);
  if (n) {
    unpack_reference<<<(n+127)/128,128,0,stream_>>>(g.pos, reference_dev_.data(), static_cast<int>(n));
    VF_CUDA_CHECK(cudaGetLastError());
  }
  rebuild_positions_.reserve(3*n);
  reference_dev_.download_async(rebuild_positions_.data(), 3*n);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  Geometry host = geometry;
  host.positions = rebuild_positions_.data();
  // Force the existing builder: the device predicate has already made the
  // decision and the host positions also permit safe image/bin bounds.
  valid = false;
  ensure(host, lattice, g, positions, radius, options, canonical_atm, info, stats);
  device_reference_valid_ = true;
}

void Molecules::set(const std::vector<std::int32_t>& first_atoms, std::size_t n, const Stream& stream) {
  const std::size_t m = first_atoms.empty() ? 0 : first_atoms.size() - 1;
  if (m == 0 || first_atoms.front() != 0 || static_cast<std::size_t>(first_atoms.back()) != n ||
      !std::is_sorted(first_atoms.begin(), first_atoms.end())) {
    fail(ErrorCode::InvalidArgument, "the first atoms of the molecules must rise from 0 to the number of atoms");
  }
  std::vector<int2> ranges(n);
  largest = 0;
  for (std::size_t k = 0; k < m; ++k) {
    const int2 range{first_atoms[k], first_atoms[k + 1]};
    std::fill(ranges.begin() + range.x, ranges.begin() + range.y, range);
    largest = std::max(largest, range.y - range.x);
  }
  first.upload_async(first_atoms.data(), m + 1);
  partners.upload_async(ranges.data(), n);
  stream.synchronize();
  count = m;
}

void Share::set(const std::vector<std::int32_t>& mine, std::size_t n, SumOverProcesses over, const Stream& stream) {
  std::vector<int> flags(n, 0);
  for (const std::int32_t i : mine) {
    if (i < 0 || static_cast<std::size_t>(i) >= n || flags[static_cast<std::size_t>(i)]++ != 0) {
      fail(ErrorCode::InvalidArgument, "the atoms of a share must be different atoms of the context");
    }
  }
  own.upload_async(flags.data(), n);
  atoms.upload_async(mine.data(), mine.size());
  stream.synchronize();
  sum = std::move(over);
}

bool prefer_pencils(std::size_t n, bool atm) {
#ifdef CUDART_VERSION
  const std::size_t least = atm ? 512 : 2048;
#else
  const std::size_t least = ~std::size_t{0};  // measured on CUDA only
#endif
  unsigned long long list = 0;
  return env::count("TM_D3_LIST", list, "0 or 1") ? list == 0 : n >= least;
}

// Whether the terms of pairs without a list and those of triangles are in single precision: as TM_D3_FP32 says, else by the context's option.
bool pairs_in_single(const ContextOptions& options) {
  unsigned long long single = 0;
  return env::count("TM_D3_FP32", single, "0 or 1") ? single != 0 : options.single_pairs;
}

void run_atm(const NeighborGraph& graph, std::size_t n_atoms, long long items_per_launch, bool optimized, bool single,
             const GeometryView& g, const ModelView& mv, const GraphView& gv, const double* w,
             const double* dw, const ContractedView& cv, bool split_atoms, const AccumView& accum,
             DeviceBuffer<double>& partials, DeviceBuffer<unsigned long long>& counters,
             PinnedBuffer<unsigned long long>& host_counters, const Stream& stream, EvalInfo& info,
             bool collect_counts) {
  const long long items = graph.atm_items();
  if (items == 0) return;
  cudaStream_t s = stream.get();
  // Bound the candidate triangles per launch (about 2^30) so a single
  // launch stays short even on display GPUs with a watchdog.
  const double mean_row = static_cast<double>(graph.edges(kViewAtm)) /
                          static_cast<double>(std::max<std::size_t>(1, n_atoms));
  const double work_per_item = optimized ? static_cast<double>(kAtmCanonicalWidth) * kAtmPiece
                                         : 0.5 * kAtmItemWidth * std::max(1.0, mean_row);
  const long long per_launch = std::clamp<long long>(
      static_cast<long long>(1073741824.0 / work_per_item), 1024, 1 << 20);
  const long long chunk = std::min(items, items_per_launch > 0 ? items_per_launch : per_launch);
  // All the work on a small cell adds to the same few atoms and would wait for itself there, so it takes turns with copies
  // of their sums, which lie behind the partial sums of the items.
  const std::size_t n = g.n, width = (dw != nullptr ? 4 : 0) + (split_atoms ? 1 : 0);
  const int copies = optimized && width != 0 && n < kAtmCopied
                         ? static_cast<int>(std::min<long long>(items, (kAtmCopied + n - 1) / n)) : 1;
  const std::size_t own = static_cast<std::size_t>(7 * chunk), copied = copies > 1 ? copies * n : 0;
  partials.resize(own + width * copied);
  AccumView parts = accum;
  if (copies > 1) {
    double* at = partials.data() + own;
    VF_CUDA_CHECK(cudaMemsetAsync(at, 0, width * copied * sizeof(double), s));
    if (dw != nullptr) parts.grad = at, parts.g = at + 3 * copied;
    if (split_atoms) parts.atm_split = at + (width - 1) * copied;
  }
  counters.resize(3);
  counters.zero_async();
  for (long long begin = 0; begin < items; begin += chunk) {
    const long long count = std::min(chunk, items - begin);
    if (optimized) {
      launch_atm_canonical(g, mv, gv, graph.atm_item_prefix(), begin, count, w, dw, cv, accum, parts, copies,
                           partials.data(), counters.data(), split_atoms, single, s);
    } else {
      launch_atm(g, mv, gv, graph.atm_item_prefix(), begin, count, w, dw, accum, partials.data(),
                 counters.data(), s);
    }
  }
  if (copies > 1) launch_atm_copies(parts, copies, accum, dw != nullptr, split_atoms, s);
  if (collect_counts) {
    host_counters.reserve(3);
    counters.download_async(host_counters.data(), 3);
    stream.synchronize();
    info.atm_candidates = host_counters.data()[0];
    info.atm_accepted = host_counters.data()[1];
    info.atm_c6_skipped = host_counters.data()[2];
  }
}

}  // namespace vanderfast::cuda

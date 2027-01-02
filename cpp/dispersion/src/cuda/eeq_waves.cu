// The solver of eeq_waves.cuh: conjugate gradients in single precision, corrected in double precision.
#include "eeq_waves.cuh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "../common/env.hpp"
#include "cub_primitives.cuh"
#include "cuda_check.cuh"

namespace vanderfast::cuda {

namespace {

constexpr double kReach = 5.8, kWaveReach = 6.0;  // of the full split: erfc(5.8) and exp(-36) are 2e-16
constexpr double kWidthReach = 5.5;               // of the widest charges: erfc(5.5) / 30 bohr is 2e-16
constexpr double kShortReach = 3.5;               // of the short one: about 1e-6, and single precision is no better
constexpr double kTarget = 3.552713678800501e-15;  // 2^-48, as MINRES
constexpr double kInnerTolerance = 1e-6;
constexpr int kCorrections = 10;
constexpr int kCoarse = 32, kCoarseMost = 160;  // longest waves in the preconditioner, and one for 50 atoms between
constexpr int kRound = 1000;  // iterations between two corrections
constexpr int kBatch = 8;  // iterations between two looks at the state
// The images that upstream leaves out are in the split. Their sum, in 1 / bohr, is at most 4e-12 for a cell whose longest side is
// 1.5 times the shortest, 5e-12 for 1.85 times and 2e-10 for twice, and that only between atoms in opposite corners of the cell.
constexpr double kTail = 5e-11;

double largest(const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); }

// Cutoff of the short split at which near pairs and waves take about equally long.
double short_cutoff(double volume, int n, double width, double radius) {
  const double balanced = 1.2 * std::cbrt(volume / std::sqrt(static_cast<double>(n)));
  return std::min(radius, std::max(balanced, kShortReach * std::sqrt(2.0) * width));
}

}  // namespace

bool prefer_waves(std::size_t n) {
#ifdef CUDART_VERSION
  const std::size_t least = 6000;
#else
  const std::size_t least = ~std::size_t{0};  // measured on CUDA only
#endif
  unsigned long long matrix = 0;
  return env::count("TM_D4_MATRIX", matrix, "0 or 1") ? matrix == 0 : n >= least;
}

template <class Real>
void WaveCharges::make(Waves<Real>& w, AllocationCounters* counters) {
  auto set = [&](auto& buffer) {
    using Buffer = std::decay_t<decltype(buffer)>;
    buffer = Buffer(pool_, stream_, counters);
  };
  set(w.pair);
  set(w.job);
  set(w.weight);
  set(w.partial);
  set(w.field);
  set(w.tables);
  set(w.diagonal);
}

WaveCharges::WaveCharges(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters) : pool_(pool), stream_(stream) {
  make(full_, counters);
  make(short_, counters);
  make(coarse_, counters);
  coarse_index_ = DeviceBuffer<int2>(pool, stream, counters);
  for (DeviceBuffer<float>* buffer : {&coarse_lower_, &coarse_inverse_, &coarse_values_, &short_sums_}) {
    *buffer = DeviceBuffer<float>(pool, stream, counters);
  }
  for (DeviceBuffer<double>* buffer : {&stress_, &sums_, &fields_, &near_partial_, &vectors_}) {
    *buffer = DeviceBuffer<double>(pool, stream, counters);
  }
  single_ = DeviceBuffer<float>(pool, stream, counters);
  near_value_ = DeviceBuffer<float>(pool, stream, counters);
  near_column_ = DeviceBuffer<int>(pool, stream, counters);
  near_count_ = DeviceBuffer<long long>(pool, stream, counters);
  near_row_ = DeviceBuffer<long long>(pool, stream, counters);
  scan_ = DeviceBuffer<unsigned char>(pool, stream, counters);
  state_ = DeviceBuffer<ChargeState>(pool, stream, counters);
  extent_ = DeviceBuffer<double>(pool, stream, counters);
}

double WaveCharges::cutoff(const EwaldSetup& setup, const std::array<double, 9>& cell, const std::vector<double>& widths,
                           double radius, double vacuum) {
  const double least = kWidthReach * std::sqrt(2.0) * largest(widths);
  if (!(vacuum >= least && radius >= least)) return 0.0;
  if (setup.mode == EwaldMode::Upstream && !(upstream_tail(cell, setup.alpha) <= kTail)) return 0.0;
  // In steps, because every cutoff has its own waves.
  while (radius > vacuum) radius *= 0.95;
  return std::max(radius, least);
}

double WaveCharges::vacuum(const GeometryView& g, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc) {
  const std::array<double, 9> inverse = mctc_inverse(cell);
  double axis[3][3];
  for (std::size_t k = 0; k < 9; ++k) axis[k % 3][k / 3] = inverse[k];
  extent_.resize(6 * kVectorBlocks);
  host_extent_.reserve(6 * kVectorBlocks);
  launch_extent(g, axis, extent_.data(), stream_);
  copy_to_host_async(extent_.data(), host_extent_.data(), 6 * kVectorBlocks, stream_);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  double gap = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < 3; ++k) {
    if (pbc[k]) continue;
    const double* most = host_extent_.data() + 2 * k * kVectorBlocks;
    const double extent = *std::max_element(most, most + kVectorBlocks) + *std::max_element(most + kVectorBlocks, most + 2 * kVectorBlocks);
    gap = std::min(gap, (1.0 - extent) / std::sqrt(axis[k][0] * axis[k][0] + axis[k][1] * axis[k][1] + axis[k][2] * axis[k][2]));
  }
  return gap;
}

// True if the split changed.
template <class Real>
bool WaveCharges::build(Waves<Real>& w, const EwaldSetup& setup, const std::array<double, 9>& cell, double cutoff, double reach,
                        double wave_reach, const std::vector<double>& diagonal) {
  if (w.cell == cell && w.cutoff == cutoff && w.alpha == setup.alpha) return false;
  w.cell = cell;
  w.cutoff = cutoff;
  w.alpha = setup.alpha;
  w.split = split_ewald(setup, cell, cutoff, reach, wave_reach);
  const EwaldSplit& split = w.split;
  const int n = g_.n;
  WaveView<Real>& view = w.view;
  view.n = n;
  view.pairs = static_cast<int>(split.pairs.size());
  view.jobs = static_cast<int>(split.jobs.size());
  view.slots = static_cast<int>(split.slots());
  // Enough blocks for the sums over atoms of a large device; the same on every device.
  view.parts = std::max(1, std::min({1024 / view.jobs, 64, (n + 255) / 256}));
  view.part_atoms = ((n + view.parts - 1) / view.parts + 31) / 32 * 32;
  w.pair.upload_async(split.pairs.data(), split.pairs.size());
  w.job.upload_async(split.jobs.data(), split.jobs.size());
  w.host_weight.assign(split.weight.begin(), split.weight.end());
  w.weight.upload_async(w.host_weight.data(), w.host_weight.size());
  w.host_diagonal.resize(diagonal.size());
  for (std::size_t s = 0; s < diagonal.size(); ++s) w.host_diagonal[s] = diagonal[s] - split.weight_sum - split.constant;
  w.diagonal.upload_async(w.host_diagonal.data(), w.host_diagonal.size());
  w.partial.resize(4 * split.slots() * static_cast<std::size_t>(view.parts));
  w.field.resize(4 * split.slots());
  std::size_t size = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    w.offset[k] = static_cast<long long>(size);
    size += static_cast<std::size_t>(split.steps[k] + 1) * static_cast<std::size_t>(n);
  }
  w.tables.resize(size);
  view.pair = w.pair.data();
  view.job = w.job.data();
  view.weight = w.weight.data();
  for (std::size_t k = 0; k < 3; ++k) view.table[k] = w.tables.data() + w.offset[k];
  return true;
}

template <class Real>
void WaveCharges::tables(Waves<Real>& w) {
  double axis[3][3];
  typename WaveType<Real>::Pair* to[3];
  for (std::size_t k = 0; k < 3; ++k) {
    std::copy(w.split.axis[k].begin(), w.split.axis[k].end(), axis[k]);
    to[k] = w.tables.data() + w.offset[k];
  }
  launch_wave_tables<Real>(wrapped_, axis, w.split.steps.data(), w.view, to, stream_);
}

void WaveCharges::prepare(const GeometryView& g, const GeometryView& wrapped, const D4View& d, const EwaldView& e,
                          const EwaldSetup& setup, const std::array<double, 9>& cell, const std::vector<double>& widths,
                          const std::vector<double>& diagonal, const std::vector<int>& species, const GraphView& graph,
                          const long long* prefix, long long items, double radius) {
  g_ = g;
  wrapped_ = wrapped;
  d_ = d;
  e_ = e;
  graph_ = graph;
  prefix_ = prefix;
  items_ = items;
  const auto n = static_cast<std::size_t>(g.n);
  const double near = short_cutoff(setup.volume, g.n, largest(widths), radius);
  bool changed = build(full_, setup, cell, radius, kReach, kWaveReach, diagonal);
  changed = build(short_, setup, cell, near, kShortReach, kShortReach, diagonal) || changed;
  // The preconditioner needs the sums over atoms of waves twice as long as its own.
  const double coarse = std::min<double>(std::clamp(g.n / 50, kCoarse, kCoarseMost), static_cast<double>(short_.split.waves) / 9.0);
  const double longest = std::cbrt(coarse * 12.0 * 3.141592653589793 * 3.141592653589793 / setup.volume);  // V G^3 / 12 pi^2 waves
  changed = build(coarse_, setup, cell, near, kShortReach, longest / (2.0 * kShortReach / near), diagonal) || changed;
  if (changed || minv_.size() != n) {
    stress_.upload_async(full_.split.stress.data(), full_.split.stress.size());
    sums_.resize(8 * full_.split.slots());
    fields_.resize(8 * full_.split.slots());
    minv_.resize(n);
    vectors_.resize(7 * n + 5 * kVectorBlocks + 1);
    single_.resize(n);
    state_.resize(1);
    host_state_.reserve(1);
    v_.n = g.n;
    minv_sum_ = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      minv_[i] = 1.0 / diagonal[static_cast<std::size_t>(species[i])];
      minv_sum_ += minv_[i];
    }
    double* base = vectors_.data();
    v_.minv = base;
    v_.d = base + n;
    v_.r = base + 2 * n;
    v_.p = base + 3 * n;
    v_.y = base + 4 * n;
    v_.z = base + 5 * n;
    v_.unit = base + 6 * n;
    v_.partial = base + 7 * n;
    v_.unit_sum = v_.partial + 5 * kVectorBlocks;
    v_.single = single_.data();
    v_.state = state_.data();
    VF_CUDA_CHECK(cudaMemcpyAsync(v_.minv, minv_.data(), n * sizeof(double), cudaMemcpyHostToDevice, stream_));
    VF_CUDA_CHECK(cudaStreamSynchronize(stream_));  // the host arrays may change from now on
    dmax_ = largest(diagonal);
  }
  near_partial_.resize(static_cast<std::size_t>(std::max<long long>(1, items)) * 9);
  tables(full_);
  tables(short_);
  tables(coarse_);
  // Near pairs of the short split.
  near_count_.resize(n + 1);
  near_row_.resize(n + 1);
  launch_near_count(g, graph, near, near_count_.data(), stream_);
  std::size_t bytes = 0;
  VF_CUDA_CHECK(exclusive_sum(nullptr, bytes, near_count_.data(), near_row_.data(), static_cast<long long>(n + 1), stream_));
  scan_.resize(bytes);
  VF_CUDA_CHECK(exclusive_sum(scan_.data(), bytes, near_count_.data(), near_row_.data(), static_cast<long long>(n + 1), stream_));
  const std::size_t sums = 4 * short_.split.slots();
  short_sums_.resize(sums);
  host_sums_.reserve(sums);
  launch_wave_sums(short_.view, static_cast<const double*>(v_.minv), short_.partial.data(), nullptr, stream_);
  launch_wave_weights(short_.view, static_cast<const float*>(short_.partial.data()), short_sums_.data(), short_.field.data(),
                      nullptr, stream_);
  copy_to_host_async(short_sums_.data(), host_sums_.data(), sums, stream_);
  host_count_.reserve(1);
  copy_to_host_async(near_row_.data() + n, host_count_.data(), 1, stream_);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  const auto count = static_cast<std::size_t>(host_count_.data()[0]);
  near_column_.resize(std::max<std::size_t>(1, count));
  near_value_.resize(std::max<std::size_t>(1, count));
  near_bytes = count * (sizeof(int) + sizeof(float));
  launch_near_fill(g, d, graph, short_.split.beta, near, near_row_.data(), near_column_.data(), near_value_.data(), stream_);
  host_coarse_ = factor_coarse(coarse_.split, short_.split, host_sums_.data(), minv_sum_);
  const auto size = static_cast<std::size_t>(host_coarse_.size);
  coarse_index_.upload_async(reinterpret_cast<const int2*>(host_coarse_.index.data()), coarse_.split.slots());
  coarse_lower_.upload_async(host_coarse_.lower.data(), size * size);
  coarse_inverse_.resize(size * size);
  coarse_values_.resize(size);
  c_ = {host_coarse_.size, coarse_index_.data(), coarse_inverse_.data(), coarse_values_.data()};
  launch_coarse_inverse(c_.size, coarse_lower_.data(), coarse_inverse_.data(), stream_);
  launch_charge_unit(v_, false, stream_);
  launch_coarse(coarse_.view, c_, v_, coarse_.partial.data(), coarse_.field.data(), nullptr, stream_);
  launch_charge_unit(v_, true, stream_);
}

// v.y = A x with the full split; keeps the sums and the field of x.
void WaveCharges::apply(int slot, const double* x) {
  const std::size_t size = 4 * full_.split.slots() * static_cast<std::size_t>(slot);
  launch_near_full(g_, d_, graph_, prefix_, items_, full_.split.beta, full_.split.cutoff, full_.diagonal.data(), x,
                   near_partial_.data(), v_.y, stream_);
  launch_wave_sums(full_.view, x, full_.partial.data(), nullptr, stream_);
  launch_wave_weights(full_.view, static_cast<const double*>(full_.partial.data()), sums_.data() + size, fields_.data() + size,
                      nullptr, stream_);
  launch_wave_values(full_.view, static_cast<const double*>(fields_.data() + size), v_.y, nullptr, stream_);
}

const ChargeState& WaveCharges::state() {
  copy_to_host_async(state_.data(), host_state_.data(), 1, stream_);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return host_state_.data()[0];
}

bool WaveCharges::solve(int slot, const double* b, double total, double* x, bool warm, double tolerance, int max_iterations) {
  const auto n = static_cast<std::size_t>(g_.n);
  const NearView near{near_row_.data(), near_column_.data(), near_value_.data()};
  const auto s = static_cast<std::size_t>(slot);
  int& done = iterations[s];
  done = 0;
  corrections[s] = 0;
  if (!warm) VF_CUDA_CHECK(cudaMemsetAsync(x, 0, n * sizeof(double), stream_));
  launch_charge_total(v_, x, total, false, stream_);
  double previous = std::numeric_limits<double>::infinity();
  double mean = 0.0;
  bool good = false;
  for (int round = 0;; ++round) {
    apply(slot, x);
    launch_charge_residual(v_, b, x, mean, stream_);
    launch_coarse(coarse_.view, c_, v_, coarse_.partial.data(), coarse_.field.data(), nullptr, stream_);
    launch_charge_state(v_, mean, stream_);
    const ChargeState start = state();
    const double scale = dmax_ * start.xmax + start.bmax;
    const double eta = start.rmax > 0.0 ? start.rmax / scale : 0.0;
    error[s] = eta;
    mean = start.mean;
    if (!std::isfinite(eta) || start.phase[0] == 3) return false;
    good = eta <= tolerance;
    if (eta <= kTarget || (round > 0 && eta > 0.25 * previous) || round == kCorrections || done >= max_iterations) break;
    previous = eta;
    // No further than the target needs.
    const double inner = std::max(kInnerTolerance, 0.05 * kTarget / eta);
    int phase = 1;
    for (int k = 0; phase == 1 && k < kRound;) {
      for (const int stop = k + kBatch; k < stop; ++k) {
        const int* going = v_.state->phase + k % 2;
        launch_near_apply(g_, near, short_.diagonal.data(), v_, k, stream_);
        launch_wave_sums(short_.view, static_cast<const float*>(v_.single), short_.partial.data(), going, stream_);
        launch_wave_weights(short_.view, static_cast<const float*>(short_.partial.data()), static_cast<float*>(nullptr),
                            short_.field.data(), going, stream_);
        launch_wave_values(short_.view, static_cast<const float*>(short_.field.data()), v_.y, going, stream_);
        launch_charge_step(v_, k, stream_);
        launch_coarse(coarse_.view, c_, v_, coarse_.partial.data(), coarse_.field.data(), going, stream_);
        launch_charge_direction(v_, k, inner, stream_);
      }
      const ChargeState& now = state();
      phase = now.phase[k % 2];
      if (phase != 1 || k >= kRound) done += now.iterations;
    }
    if (phase == 3) return false;
    corrections[s] += 1;
    launch_charge_total(v_, x, total, true, stream_);
  }
  // The multiplier of the bordered system, whose matrix holds the constant.
  host_state_.data()[0].mean = mean - full_.split.constant * total;
  VF_CUDA_CHECK(cudaMemcpyAsync(x + n, &host_state_.data()[0].mean, sizeof(double), cudaMemcpyHostToDevice, stream_));
  return good;
}

void WaveCharges::reverse(const double* q, const double* nu, const AccumView& acc) {
  const std::size_t size = 4 * full_.split.slots();
  launch_waves_reverse(g_, d_, graph_, prefix_, items_, e_, full_.split, full_.view, stress_.data(), sums_.data(), fields_.data(),
                       sums_.data() + size, fields_.data() + size, q, nu, near_partial_.data(), acc, stream_);
}

}  // namespace vanderfast::cuda

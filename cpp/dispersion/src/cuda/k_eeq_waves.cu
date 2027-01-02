// Kernels of the EEQ charge equations without a stored matrix (eeq_waves.cuh).
//
// The sums over waves are products of two small matrices, phases of the columns and of the steps along them, for blocks of 32
// atoms. Parts of the atoms have fixed bounds and are added up in a fixed order, so every result is reproducible.
#include <algorithm>
#include <cfloat>

#include "cuda_check.cuh"
#include "device_util.cuh"
#include "eeq_device.cuh"
#include "eeq_waves.cuh"
#include "row_items.cuh"

namespace vanderfast::cuda {

namespace {

using namespace eeq;  // NOLINT(google-build-using-namespace)

constexpr int kWaveThreads = kWaveJobUnits;  // one unit of a job each
static_assert(kWaveJobPairs <= kWaveUnits, "shared memory of wave_sums_kernel");
constexpr int kVectorThreads = 256;
constexpr int kVectorWarps = kVectorThreads / kWarpSize;
constexpr double kErfcZero = 6.5;  // erfc(x) < 4e-20 beyond
constexpr double kExpZero = 6.8;   // exp(-x^2) < 1e-20 beyond

// Every thread of a launch reads the same: a launch only writes the phase of the next iteration.
__device__ __forceinline__ bool idle(const int* phase) { return phase != nullptr && *phase != 1; }

template <class Real>
__device__ __forceinline__ typename WaveType<Real>::Pair make_pair(double x, double y) {
  typename WaveType<Real>::Pair out;
  out.x = static_cast<Real>(x);
  out.y = static_cast<Real>(y);
  return out;
}

// (a.x + i a.y) (b.x + i b.y)
template <class P>
__device__ __forceinline__ P turn(P a, P b) {
  P out;
  out.x = a.x * b.x - a.y * b.y;
  out.y = a.x * b.y + a.y * b.x;
  return out;
}

// cos and sin of the phase of a column at an atom.
template <class Real>
__device__ __forceinline__ typename WaveType<Real>::Pair column_phase(const WaveView<Real>& w, const WavePair& pair, int column,
                                                                     int atom) {
  using P = typename WaveType<Real>::Pair;
  const int n2 = pair.n2[column], n3 = pair.centre[column];
  P two = w.table[1][static_cast<long long>(n2 < 0 ? -n2 : n2) * w.n + atom];
  if (n2 < 0) two.y = -two.y;
  P out = turn(w.table[0][static_cast<long long>(pair.n1[column]) * w.n + atom], two);
  if (n3 != 0) {
    P three = w.table[2][static_cast<long long>(n3 < 0 ? -n3 : n3) * w.n + atom];
    if (n3 < 0) three.y = -three.y;
    out = turn(out, three);
  }
  return out;
}

template <class Real>
__global__ void wave_table_kernel(GeometryView g, math::Vec3 axis, int steps, typename WaveType<Real>::Pair* __restrict__ table) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<long long>(steps + 1) * g.n) return;
  const int step = static_cast<int>(index / g.n);
  const double4_32a x = g.pos[index % g.n];
  const double f = x.x * axis.x + x.y * axis.y + x.z * axis.z;
  // step * f modulo 1, exactly for the rounded f.
  const double high = step * f;
  const double low = fma(static_cast<double>(step), f, -high);
  double s;
  double c;
  sincospi(2.0 * ((high - rint(high)) + low), &s, &c);
  table[index] = make_pair<Real>(c, s);
}

template <class Real, class Value>
__global__ void __launch_bounds__(kWaveThreads)
    wave_sums_kernel(WaveView<Real> w, const Value* __restrict__ x, Real* __restrict__ partial,
                     const int* __restrict__ phase) {
  using P = typename WaveType<Real>::Pair;
  // 2 units steps, then 2 pairs columns, of 32 atoms each (units * pairs <= kWaveJobUnits).
  __shared__ P steps[2 * (kWaveUnits + kWaveJobUnits / kWaveUnits) * kWarpSize];
  if (idle(phase)) return;
  const int tid = static_cast<int>(threadIdx.x);
  const WaveJob job = w.job[blockIdx.x % w.jobs];
  const int part = static_cast<int>(blockIdx.x) / w.jobs;
  const int units = w.pair[job.pair].units;
  const int first = part * w.part_atoms;
  const int last = min(first + w.part_atoms, w.n);
  const int mine = tid / units, unit = tid % units;
  const bool active = mine < job.pairs;
  P* columns = steps + 2 * units * kWarpSize;
  const WavePair pair = w.pair[job.pair + (active ? mine : 0)];
  const P* p = columns + 2 * (active ? mine : 0) * kWarpSize;
  const P* t = steps + 2 * unit * kWarpSize;
  Real sum[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) sum[k] = Real(0);
  for (int start = first; start < last; start += kWarpSize) {
    for (int e = tid; e < 2 * units * kWarpSize; e += kWaveThreads) {
      const int atom = start + e % kWarpSize;
      steps[e] = atom < last ? w.table[2][static_cast<long long>(pair.first + e / kWarpSize) * w.n + atom] : make_pair<Real>(0.0, 0.0);
    }
    for (int e = tid; e < 2 * job.pairs * kWarpSize; e += kWaveThreads) {
      const int atom = start + e % kWarpSize;
      const int column = e / kWarpSize;
      P value = make_pair<Real>(0.0, 0.0);
      if (atom < last) {
        value = column_phase(w, w.pair[job.pair + column / 2], column % 2, atom);
        const Real xi = static_cast<Real>(x[atom]);
        value.x *= xi;
        value.y *= xi;
      }
      columns[e] = value;
    }
    __syncthreads();
    if (active) {
      for (int a = 0; a < kWarpSize; ++a) {
        const P t0 = t[a], t1 = t[kWarpSize + a];
        const P p0 = p[a], p1 = p[kWarpSize + a];
        sum[0] = fma(p0.x, t0.x, sum[0]);
        sum[1] = fma(p0.x, t0.y, sum[1]);
        sum[2] = fma(p0.y, t0.x, sum[2]);
        sum[3] = fma(p0.y, t0.y, sum[3]);
        sum[4] = fma(p1.x, t0.x, sum[4]);
        sum[5] = fma(p1.x, t0.y, sum[5]);
        sum[6] = fma(p1.y, t0.x, sum[6]);
        sum[7] = fma(p1.y, t0.y, sum[7]);
        sum[8] = fma(p0.x, t1.x, sum[8]);
        sum[9] = fma(p0.x, t1.y, sum[9]);
        sum[10] = fma(p0.y, t1.x, sum[10]);
        sum[11] = fma(p0.y, t1.y, sum[11]);
        sum[12] = fma(p1.x, t1.x, sum[12]);
        sum[13] = fma(p1.x, t1.y, sum[13]);
        sum[14] = fma(p1.y, t1.x, sum[14]);
        sum[15] = fma(p1.y, t1.y, sum[15]);
      }
    }
    __syncthreads();
  }
  if (!active) return;
  Real* out = partial + 4 * (static_cast<long long>(part) * w.slots + pair.base + 4 * unit);
#pragma unroll
  for (int k = 0; k < 16; ++k) out[k] = sum[k];
}

// With A = sum q cos f cos m t, B = sum q cos f sin m t, C = sum q sin f cos m t and D = sum q sin f sin m t, the vectors
// centre +- m have the structure factors (A -+ D) + i (C +- B). Multiplied by their weights, the field at an atom is
// A' cos f cos m t + B' cos f sin m t + C' sin f cos m t + D' sin f sin m t.
template <class Real>
__global__ void wave_weights_kernel(WaveView<Real> w, const Real* __restrict__ partial, Real* __restrict__ sums,
                                    Real* __restrict__ field, const int* __restrict__ phase) {
  if (idle(phase)) return;
  const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (slot >= w.slots) return;
  Real v[4] = {Real(0), Real(0), Real(0), Real(0)};
  for (int part = 0; part < w.parts; ++part) {
    const Real* from = partial + 4 * (static_cast<long long>(part) * w.slots + slot);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] += from[k];
  }
  const Real both = w.weight[2 * slot], skew = w.weight[2 * slot + 1];
  Real* to = field + 4 * static_cast<long long>(slot);
  to[0] = both * v[0] - skew * v[3];
  to[1] = both * v[1] + skew * v[2];
  to[2] = both * v[2] + skew * v[1];
  to[3] = both * v[3] - skew * v[0];
  if (sums != nullptr) {
#pragma unroll
    for (int k = 0; k < 4; ++k) sums[4 * static_cast<long long>(slot) + k] = v[k];
  }
}

template <class Real>
__global__ void __launch_bounds__(kWarpBlock)
    wave_values_kernel(WaveView<Real> w, const Real* __restrict__ field, double* __restrict__ y,
                       const int* __restrict__ phase) {
  using P = typename WaveType<Real>::Pair;
  __shared__ double shared[kWarpBlock];
  if (idle(phase)) return;
  const int lane = lane_id();
  const int atom = static_cast<int>(blockIdx.x) * kWarpSize + lane;
  const bool live = atom < w.n;
  const int at = live ? atom : 0;
  Real total = Real(0);
  for (int index = static_cast<int>(threadIdx.x) / kWarpSize; index < w.pairs; index += kWarpsPerBlock) {
    const WavePair pair = w.pair[index];
    const P* from = reinterpret_cast<const P*>(field) + 2 * static_cast<long long>(pair.base);
    const P* step = w.table[2] + static_cast<long long>(pair.first) * w.n + at;
    Real c0 = Real(0), s0 = Real(0), c1 = Real(0), s1 = Real(0);  // of cos f and sin f of both columns
    for (int m = 0; m < 2 * pair.units; ++m) {
      const P t = *step;
      step += w.n;
      const P a0 = from[4 * m], b0 = from[4 * m + 1], a1 = from[4 * m + 2], b1 = from[4 * m + 3];
      c0 = fma(a0.y, t.y, fma(a0.x, t.x, c0));
      s0 = fma(b0.y, t.y, fma(b0.x, t.x, s0));
      c1 = fma(a1.y, t.y, fma(a1.x, t.x, c1));
      s1 = fma(b1.y, t.y, fma(b1.x, t.x, s1));
    }
    const P f0 = column_phase(w, pair, 0, at), f1 = column_phase(w, pair, 1, at);
    total += f0.x * c0 + f0.y * s0 + (f1.x * c1 + f1.y * s1);
  }
  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  shared[warp * kWarpSize + lane] = static_cast<double>(total);
  __syncthreads();
  if (warp != 0 || !live) return;
  double sum = 0.0;
  for (int k = 0; k < kWarpsPerBlock; ++k) sum += shared[k * kWarpSize + lane];
  y[atom] += sum;
}

// ------------------------------------------------------------- near pairs

// [erfc(beta r) - erfc(gamma r)] / r
__device__ __forceinline__ double near_value(double beta, double gamma, double r, double inverse) {
  const double b = beta * r, g = gamma * r;
  const double fb = b > kErfcZero ? 0.0 : erfc(b);
  const double fg = g > kErfcZero ? 0.0 : erfc(g);
  return (fb - fg) * inverse;
}

__device__ __forceinline__ double pair_gamma(const D4View& d, int si, int sj) {
  return rsqrt(d.rad[si] * d.rad[si] + d.rad[sj] * d.rad[sj]);
}

__global__ void near_full_kernel(GeometryView g, D4View d, GraphView graph, const long long* __restrict__ prefix, long long items,
                                 double beta, double cutoff2, const double* __restrict__ x, double* __restrict__ partial) {
  const long long item = global_warp();
  if (item >= items) return;
  const ItemRange r = item_range(prefix, g.n, item, graph.row_ptr, graph.len_cn);
  const math::Vec3 xi = position(g, r.i);
  const int si = species(g, r.i);
  double sum = 0.0;
  for (long long e = r.begin + lane_id(); e < r.end; e += kWarpSize) {
    const int4 edge = edge_site(graph, e);
    if (edge.x == r.i) continue;  // images of the atom itself are in the diagonal
    const double r2 = math::norm2(edge_displacement(g, xi, edge));
    if (r2 > cutoff2) continue;
    const double inverse = rsqrt(r2);
    sum += near_value(beta, pair_gamma(d, si, species(g, edge.x)), r2 * inverse, inverse) * x[edge.x];
  }
  sum = warp_sum(sum);
  if (lane_id() == 0) partial[item] = sum;
}

__global__ void near_full_reduce(GeometryView g, const long long* __restrict__ prefix, const double* __restrict__ partial,
                                 const double* __restrict__ diagonal, const double* __restrict__ x, double* __restrict__ y) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= g.n) return;
  double sum = diagonal[species(g, i)] * x[i];
  for (long long item = prefix[i]; item < prefix[i + 1]; ++item) sum += partial[item];
  y[i] = sum;
}

__global__ void near_count_kernel(GeometryView g, GraphView graph, double cutoff2, long long* __restrict__ count) {
  const int i = global_warp();
  if (i > g.n) return;
  const int lane = lane_id();
  int found = 0;
  if (i < g.n) {
    const math::Vec3 xi = position(g, i);
    const long long begin = graph.row_ptr[i], end = begin + graph.len_cn[i];
    for (long long e = begin + lane; e < end; e += kWarpSize) {
      const int4 edge = edge_site(graph, e);
      if (edge.x != i && math::norm2(edge_displacement(g, xi, edge)) <= cutoff2) found += 1;
    }
  }
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) found += __shfl_down_sync(kAllLanes, found, offset);
  if (lane == 0) count[i] = found;
}

__global__ void near_fill_kernel(GeometryView g, D4View d, GraphView graph, double beta, double cutoff2,
                                 const long long* __restrict__ row, int* __restrict__ column, float* __restrict__ value) {
  const int i = global_warp();
  if (i >= g.n) return;
  const int lane = lane_id();
  const math::Vec3 xi = position(g, i);
  const int si = species(g, i);
  const long long begin = graph.row_ptr[i], end = begin + graph.len_cn[i];
  long long at = row[i];
  for (long long start = begin; start < end; start += kWarpSize) {
    const long long e = start + lane;
    int j = -1;
    float a = 0.0f;
    if (e < end) {
      const int4 edge = edge_site(graph, e);
      const double r2 = math::norm2(edge_displacement(g, xi, edge));
      if (edge.x != i && r2 <= cutoff2) {
        const double inverse = rsqrt(r2);
        j = edge.x;
        a = static_cast<float>(near_value(beta, pair_gamma(d, si, species(g, j)), r2 * inverse, inverse));
      }
    }
    const unsigned kept = __ballot_sync(kAllLanes, j >= 0);
    if (j >= 0) {
      const long long to = at + __popc(kept & ((1u << lane) - 1u));
      column[to] = j;
      value[to] = a;
    }
    at += __popc(kept);
  }
}

__global__ void near_apply_kernel(GeometryView g, NearView near, const double* __restrict__ diagonal, ChargeVectors v, int parity) {
  if (idle(v.state->phase + parity)) return;
  const int i = global_warp();
  if (i >= v.n) return;
  const int lane = lane_id();
  const long long end = near.row[i + 1];
  float sum = 0.0f;
  for (long long e = near.row[i] + lane; e < end; e += kWarpSize) sum = fmaf(near.value[e], v.single[near.column[e]], sum);
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) sum += __shfl_down_sync(kAllLanes, sum, offset);
  if (lane == 0) v.y[i] = diagonal[species(g, i)] * v.p[i] + static_cast<double>(sum);
}

// ---------------------------------------------------------------- vectors

struct Range {
  int begin, end;
};

// Atoms of a block of the vector kernels: kVectorBlocks parts of equal length.
__device__ __forceinline__ Range block_range(int n) {
  const int length = (n + kVectorBlocks - 1) / kVectorBlocks;
  const int begin = min(static_cast<int>(blockIdx.x) * length, n);
  return {begin, min(begin + length, n)};
}

// Sum or maximum over the block, in every thread.
__device__ double over_block(double value, double* shared, bool maximum) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    const double other = __shfl_down_sync(kAllLanes, value, offset);
    value = maximum ? fmax(value, other) : value + other;
  }
  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  if (lane_id() == 0) shared[warp] = value;
  __syncthreads();
  double total = shared[0];
  for (int k = 1; k < kVectorWarps; ++k) total = maximum ? fmax(total, shared[k]) : total + shared[k];
  __syncthreads();
  return total;
}

// The value of a slot over all blocks of the last launch that wrote it.
__device__ double over_blocks(const double* partial, int slot, double* shared, bool maximum) {
  const int tid = static_cast<int>(threadIdx.x);
  return over_block(tid < kVectorBlocks ? partial[slot * kVectorBlocks + tid] : 0.0, shared, maximum);
}

__device__ __forceinline__ void publish(double* partial, int slot, double value) {
  if (threadIdx.x == 0) partial[slot * kVectorBlocks + blockIdx.x] = value;
}

__global__ void charge_add_kernel(ChargeVectors v, double* __restrict__ x, bool add) {
  __shared__ double shared[kVectorWarps];
  const Range range = block_range(v.n);
  double sum = 0.0;
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    if (add) x[i] += v.d[i];
    sum += x[i];
  }
  publish(v.partial, 0, over_block(sum, shared, false));
}

__global__ void charge_total_kernel(ChargeVectors v, double* __restrict__ x, double total) {
  __shared__ double shared[kVectorWarps];
  const double rest = (total - over_blocks(v.partial, 0, shared, false)) / *v.unit_sum;
  const Range range = block_range(v.n);
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) x[i] += rest * v.unit[i];
}

__global__ void charge_difference_kernel(ChargeVectors v, const double* __restrict__ b, double shift) {
  __shared__ double shared[kVectorWarps];
  const Range range = block_range(v.n);
  double sum = 0.0;
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    const double r = (b[i] - v.y[i]) - shift;
    v.r[i] = r;
    sum += r * v.unit[i];
  }
  publish(v.partial, 0, over_block(sum, shared, false));
}

__global__ void charge_start_kernel(ChargeVectors v, const double* __restrict__ b, const double* __restrict__ x) {
  __shared__ double shared[kVectorWarps];
  const double mean = over_blocks(v.partial, 0, shared, false) / *v.unit_sum;
  const Range range = block_range(v.n);
  double rmax = 0.0, xmax = 0.0, bmax = 0.0;
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    const double r = v.r[i] - mean;
    v.r[i] = r;
    v.d[i] = 0.0;
    v.z[i] = r;
    v.single[i] = static_cast<float>(r * v.minv[i]);
    rmax = r == r ? fmax(rmax, fabs(r)) : DBL_MAX;
    xmax = fmax(xmax, fabs(x[i]));
    bmax = fmax(bmax, fabs(b[i]));
  }
  publish(v.partial, 2, over_block(rmax, shared, true));
  publish(v.partial, 3, over_block(xmax, shared, true));
  publish(v.partial, 4, over_block(bmax, shared, true));
}

__global__ void charge_state_kernel(ChargeVectors v, double shift) {
  __shared__ double shared[kVectorWarps];
  const double mean = shift + over_blocks(v.partial, 0, shared, false) / *v.unit_sum;
  const double rho = over_blocks(v.partial, 1, shared, false);
  const double rmax = over_blocks(v.partial, 2, shared, true);
  const double xmax = over_blocks(v.partial, 3, shared, true);
  const double bmax = over_blocks(v.partial, 4, shared, true);
  if (threadIdx.x != 0) return;
  ChargeState state{};
  state.rho[0] = rho;
  state.first = rho;
  state.rmax = rmax;
  state.xmax = xmax;
  state.bmax = bmax;
  state.mean = mean;
  state.phase[0] = rho > 0.0 && rho <= DBL_MAX ? 1 : rho == 0.0 ? 2 : 3;
  *v.state = state;
}

__global__ void charge_dots_kernel(ChargeVectors v, int parity) {
  __shared__ double shared[kVectorWarps];
  if (idle(v.state->phase + parity)) return;
  const Range range = block_range(v.n);
  double curvature = 0.0, drift = 0.0, rest = 0.0;
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    curvature += v.p[i] * v.y[i];
    drift += v.unit[i] * v.y[i];
    rest += v.unit[i] * v.r[i];  // rounding
  }
  publish(v.partial, 0, over_block(curvature, shared, false));
  publish(v.partial, 1, over_block(drift, shared, false));
  publish(v.partial, 2, over_block(rest, shared, false));
}

__global__ void charge_step_kernel(ChargeVectors v, int parity) {
  __shared__ double shared[kVectorWarps];
  if (idle(v.state->phase + parity)) return;
  const double curvature = over_blocks(v.partial, 0, shared, false);
  // Without a positive curvature every value becomes NaN, which ends the iterations (charge_direction_kernel).
  const double alpha = curvature > 0.0 ? v.state->rho[parity] / curvature : nan("");
  const double drift = over_blocks(v.partial, 1, shared, false);
  const double mean = (over_blocks(v.partial, 2, shared, false) - alpha * drift) / *v.unit_sum;
  const Range range = block_range(v.n);
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    v.d[i] += alpha * v.p[i];
    const double r = v.r[i] - alpha * v.y[i] - mean;
    v.r[i] = r;
    v.z[i] = r;
    v.single[i] = static_cast<float>(r * v.minv[i]);
  }
}

// z = P r from z = r - B S^-1 B^T (r / A_ii), and r.z. The first direction of the conjugate gradients is z.
__global__ void charge_rho_kernel(ChargeVectors v, int slot, bool first, const int* __restrict__ phase) {
  __shared__ double shared[kVectorWarps];
  if (idle(phase)) return;
  const Range range = block_range(v.n);
  double rho = 0.0;
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    const double z = v.z[i] * v.minv[i];
    v.z[i] = z;
    rho += v.r[i] * z;
    if (first) {
      v.p[i] = z;
      v.single[i] = static_cast<float>(z);
    }
  }
  publish(v.partial, slot, over_block(rho, shared, false));
}

__global__ void charge_direction_kernel(ChargeVectors v, int parity, double tolerance2) {
  __shared__ double shared[kVectorWarps];
  if (idle(v.state->phase + parity)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) v.state->phase[1 - parity] = v.state->phase[parity];
    return;
  }
  const double rho = over_blocks(v.partial, 3, shared, false);
  const double beta = rho / v.state->rho[parity];
  const double first = v.state->first;
  const Range range = block_range(v.n);
  for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
    const double p = v.z[i] + beta * v.p[i];
    v.p[i] = p;
    v.single[i] = static_cast<float>(p);
  }
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  v.state->rho[1 - parity] = rho;
  v.state->iterations += 1;
  v.state->phase[1 - parity] = !(rho >= 0.0 && rho <= DBL_MAX) ? 3 : rho <= tolerance2 * first ? 2 : 1;
}

__global__ void extent_kernel(GeometryView g, math::Vec3 a0, math::Vec3 a1, math::Vec3 a2, double* __restrict__ partial) {
  __shared__ double shared[kVectorWarps];
  const Range range = block_range(g.n);
  const math::Vec3 axis[3] = {a0, a1, a2};
  for (int k = 0; k < 3; ++k) {
    double most = -DBL_MAX, least = -DBL_MAX;  // of the coordinate and of its negative
    for (int i = range.begin + static_cast<int>(threadIdx.x); i < range.end; i += kVectorThreads) {
      const double4_32a x = g.pos[i];
      const double f = x.x * axis[k].x + x.y * axis[k].y + x.z * axis[k].z;
      most = fmax(most, f);
      least = fmax(least, -f);
    }
    publish(partial, 2 * k, over_block(most, shared, true));
    publish(partial, 2 * k + 1, over_block(least, shared, true));
  }
}

// unit = P 1: first z = 1, then the sum of what the preconditioner makes of it.
__global__ void charge_unit_kernel(ChargeVectors v) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= v.n) return;
  v.z[i] = 1.0;
  v.single[i] = static_cast<float>(v.minv[i]);
}

__global__ void charge_unit_sum_kernel(ChargeVectors v) {
  __shared__ double shared[kVectorWarps];
  double sum = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < v.n; i += kVectorThreads) {
    const double u = v.z[i] * v.minv[i];
    v.unit[i] = u;
    sum += u;
  }
  sum = over_block(sum, shared, false);
  if (threadIdx.x == 0) *v.unit_sum = sum;
}

// ---------------------------------------------------------- longest waves

// -S^-1 = -L^T L from the rows of L, the inverse of the lower Cholesky factor.
__global__ void coarse_inverse_kernel(int size, const float* __restrict__ lower, float* __restrict__ inverse) {
  const int row = global_warp();
  if (row >= size) return;
  for (int column = lane_id(); column < size; column += kWarpSize) {
    double sum = 0.0;
    for (int k = max(row, column); k < size; ++k) {
      sum += static_cast<double>(lower[static_cast<long long>(k) * size + row]) * lower[static_cast<long long>(k) * size + column];
    }
    inverse[static_cast<long long>(row) * size + column] = static_cast<float>(-sum);
  }
}

// Cosine and sine sums of each wave from those of the slots.
__global__ void coarse_collect_kernel(WaveView<float> w, CoarseView c, const float* __restrict__ partial,
                                      const int* __restrict__ phase) {
  if (idle(phase)) return;
  const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (slot >= w.slots) return;
  const int2 wave = c.index[slot];
  if (wave.x < 0 && wave.y < 0) return;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int part = 0; part < w.parts; ++part) {
    const float* from = partial + 4 * (static_cast<long long>(part) * w.slots + slot);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] += from[k];
  }
  if (wave.x >= 0) {
    c.values[2 * wave.x] = v[0] - v[3];
    c.values[2 * wave.x + 1] = v[2] + v[1];
  }
  if (wave.y >= 0) {
    c.values[2 * wave.y] = v[0] + v[3];
    c.values[2 * wave.y + 1] = v[2] - v[1];
  }
}

// The field of -S^-1 times these sums.
__global__ void coarse_solve_kernel(WaveView<float> w, CoarseView c, float* __restrict__ field, const int* __restrict__ phase) {
  if (idle(phase)) return;
  const int slot = global_warp();
  if (slot >= w.slots) return;
  const int2 wave = c.index[slot];
  const int lane = lane_id();
  float t[4];  // cos and sin of centre + m, then of centre - m
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int index = k < 2 ? wave.x : wave.y;
    float sum = 0.0f;
    if (index >= 0) {
      const float* row = c.inverse + static_cast<long long>(2 * index + k % 2) * c.size;
      for (int j = lane; j < c.size; j += kWarpSize) sum = fmaf(row[j], c.values[j], sum);
    }
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) sum += __shfl_down_sync(kAllLanes, sum, offset);
    t[k] = sum;
  }
  if (lane != 0) return;
  float* to = field + 4 * static_cast<long long>(slot);
  to[0] = t[0] + t[2];
  to[1] = t[1] - t[3];
  to[2] = t[1] + t[3];
  to[3] = t[2] - t[0];
}

// --------------------------------------------------------------- reverse

constexpr int kNearPartials = 9;  // gradient[3], virial[6]

__global__ void near_reverse_kernel(GeometryView g, D4View d, GraphView graph, const long long* __restrict__ prefix, long long items,
                                    double beta, double cutoff2, const double* __restrict__ q, const double* __restrict__ nu,
                                    double* __restrict__ partial) {
  const long long item = global_warp();
  if (item >= items) return;
  const ItemRange r = item_range(prefix, g.n, item, graph.row_ptr, graph.len_cn);
  const int i = r.i, lane = lane_id();
  const math::Vec3 xi = position(g, i);
  const int si = species(g, i);
  const double qi = q[i], ni = nu[i];
  math::Vec3 grad{0.0, 0.0, 0.0};
  Sym6 vir;
  for (long long e = r.begin + lane; e < r.end; e += kWarpSize) {
    const int4 edge = edge_site(graph, e);
    const int j = edge.x;
    if (j == i) continue;
    const math::Vec3 dv = edge_displacement(g, xi, edge);
    const double r2 = math::norm2(dv);
    if (r2 > cutoff2) continue;
    const double inverse = rsqrt(r2), rr = r2 * inverse;
    const double gamma = pair_gamma(d, si, species(g, j));
    const double gb = beta * rr > kExpZero ? 0.0 : 2.0 * beta * exp(-beta * beta * r2);
    const double gg = gamma * rr > kExpZero ? 0.0 : 2.0 * gamma * exp(-gamma * gamma * r2);
    // (1 / r) da/dr of a = [erfc(beta r) - erfc(gamma r)] / r
    const double slope = ((gg - gb) / kSqrtPi - near_value(beta, gamma, rr, inverse)) * inverse * inverse;
    const double scale = (ni * q[j] + nu[j] * qi) * slope;
    grad.x += scale * dv.x;
    grad.y += scale * dv.y;
    grad.z += scale * dv.z;
    vir.add_outer(dv, {-0.5 * scale * dv.x, -0.5 * scale * dv.y, -0.5 * scale * dv.z});
  }
  const double totals[kNearPartials] = {grad.x, grad.y, grad.z, vir.v[0], vir.v[1], vir.v[2], vir.v[3], vir.v[4], vir.v[5]};
#pragma unroll
  for (int c = 0; c < kNearPartials; ++c) {
    const double total = warp_sum(totals[c]);
    if (lane == 0) partial[kNearPartials * item + c] = total;
  }
}

// Near pairs and the images of the atom itself: d(A_ii)/dstrain less that of the waves and of the constant.
__global__ void near_reverse_reduce(GeometryView g, const long long* __restrict__ prefix, const double* __restrict__ partial,
                                    const double* __restrict__ self_vir, math::Vec3 normal, math::Vec3 shear,
                                    const double* __restrict__ q, const double* __restrict__ nu, AccumView acc) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= g.n) return;
  double sums[kNearPartials] = {};
  for (long long item = prefix[i]; item < prefix[i + 1]; ++item) {
#pragma unroll
    for (int c = 0; c < kNearPartials; ++c) sums[c] += partial[kNearPartials * item + c];
  }
#pragma unroll
  for (int c = 0; c < 3; ++c) acc.grad[3 * i + c] += sums[c];
  const double weight = nu[i] * q[i];
  const double waves[6] = {normal.x, normal.y, normal.z, shear.x, shear.y, shear.z};
  const double* self = self_vir + 6 * species(g, i);
#pragma unroll
  for (int c = 0; c < 6; ++c) acc.vir[c * g.n + i] += sums[3 + c] - weight * (self[c] - waves[c]);
}

// Gradient of the waves: nu_i times the derivative of q's field at the atom, and the reverse.
__global__ void __launch_bounds__(kWarpBlock)
    wave_gradient_kernel(WaveView<double> w, math::Vec3 a0, math::Vec3 a1, math::Vec3 a2, const double* __restrict__ field_q,
                         const double* __restrict__ field_nu, const double* __restrict__ q, const double* __restrict__ nu,
                         AccumView acc) {
  __shared__ double shared[3][kWarpBlock];
  const int lane = lane_id(), warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int atom = static_cast<int>(blockIdx.x) * kWarpSize + lane;
  const bool live = atom < w.n;
  const int at = live ? atom : 0;
  const double qi = q[at], ni = nu[at];
  double slope[3] = {0.0, 0.0, 0.0};  // by the phases along the axes
  for (int index = warp; index < w.pairs; index += kWarpsPerBlock) {
    const WavePair pair = w.pair[index];
#pragma unroll
    for (int column = 0; column < 2; ++column) {
      const double2* fq = reinterpret_cast<const double2*>(field_q) + 2 * static_cast<long long>(pair.base + column);
      const double2* fn = reinterpret_cast<const double2*>(field_nu) + 2 * static_cast<long long>(pair.base + column);
      const double2* step = w.table[2] + static_cast<long long>(pair.first) * w.n + at;
      double c = 0.0, s = 0.0, dc = 0.0, ds = 0.0;  // of cos f and sin f, and their derivatives by t
      for (int m = 0; m < 2 * pair.units; ++m) {
        const double2 t = *step;
        step += w.n;
        const double2 aq = fq[4 * m], bq = fq[4 * m + 1], an = fn[4 * m], bn = fn[4 * m + 1];
        const double a = ni * aq.x + qi * an.x, b = ni * aq.y + qi * an.y;
        const double e = ni * bq.x + qi * bn.x, f = ni * bq.y + qi * bn.y;
        const double order = pair.first + m;
        c = fma(b, t.y, fma(a, t.x, c));
        s = fma(f, t.y, fma(e, t.x, s));
        dc = fma(order, b * t.x - a * t.y, dc);
        ds = fma(order, f * t.x - e * t.y, ds);
      }
      const double2 phase = column_phase(w, pair, column, at);
      const double turned = phase.x * s - phase.y * c;
      slope[0] += pair.n1[column] * turned;
      slope[1] += pair.n2[column] * turned;
      slope[2] += pair.centre[column] * turned + (phase.x * dc + phase.y * ds);
    }
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) shared[k][warp * kWarpSize + lane] = slope[k];
  __syncthreads();
  if (warp != 0 || !live) return;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    slope[k] = 0.0;
    for (int other = 0; other < kWarpsPerBlock; ++other) slope[k] += shared[k][other * kWarpSize + lane];
    slope[k] *= 2.0 * kPi;
  }
  acc.grad[3 * atom] -= slope[0] * a0.x + slope[1] * a1.x + slope[2] * a2.x;
  acc.grad[3 * atom + 1] -= slope[0] * a0.y + slope[1] * a1.y + slope[2] * a2.y;
  acc.grad[3 * atom + 2] -= slope[0] * a0.z + slope[1] * a1.z + slope[2] * a2.z;
}

// Virial of the waves, one share per atom slot from the first ones on.
__global__ void wave_virial_kernel(WaveView<double> w, int blocks, math::Vec3 a0, math::Vec3 a1, math::Vec3 a2,
                                   const double* __restrict__ stress, const double* __restrict__ sums_q,
                                   const double* __restrict__ sums_nu, AccumView acc) {
  __shared__ double shared[kVectorWarps];
  double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int index = static_cast<int>(blockIdx.x); index < w.pairs; index += blocks) {
    const WavePair pair = w.pair[index];
    for (int local = static_cast<int>(threadIdx.x); local < 4 * pair.units; local += kVectorThreads) {
      const int column = local % 2, m = pair.first + local / 2;
      const int slot = pair.base + local;
      const double* p = sums_q + 4 * static_cast<long long>(slot);
      const double* r = sums_nu + 4 * static_cast<long long>(slot);
      const double weight[2] = {0.5 * (w.weight[2 * slot] + w.weight[2 * slot + 1]),
                                0.5 * (w.weight[2 * slot] - w.weight[2 * slot + 1])};
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const double sign = side == 0 ? 1.0 : -1.0;
        // Re(conj S_nu S_q) of the vector centre +- m
        const double product = (p[0] - sign * p[3]) * (r[0] - sign * r[3]) + (p[2] + sign * p[1]) * (r[2] + sign * r[1]);
        const double n3 = pair.centre[column] + sign * m;
        const double gx = 2.0 * kPi * (pair.n1[column] * a0.x + pair.n2[column] * a1.x + n3 * a2.x);
        const double gy = 2.0 * kPi * (pair.n1[column] * a0.y + pair.n2[column] * a1.y + n3 * a2.y);
        const double gz = 2.0 * kPi * (pair.n1[column] * a0.z + pair.n2[column] * a1.z + n3 * a2.z);
        const double f = product * stress[2 * slot + side], trace = product * weight[side];
        vir[0] -= f * gx * gx - trace;
        vir[1] -= f * gy * gy - trace;
        vir[2] -= f * gz * gz - trace;
        vir[3] -= f * gy * gz;
        vir[4] -= f * gx * gz;
        vir[5] -= f * gx * gy;
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 6; ++c) {
    const double total = over_block(vir[c], shared, false);
    if (threadIdx.x == 0) acc.vir[c * w.n + blockIdx.x] += total;
  }
}

unsigned blocks_of(long long count, int threads) { return static_cast<unsigned>((count + threads - 1) / threads); }

}  // namespace

template <class Real>
void launch_wave_tables(const GeometryView& g, const double (*axis)[3], const int* steps, const WaveView<Real>&,
                        typename WaveType<Real>::Pair* const* tables, cudaStream_t stream) {
  for (int k = 0; k < 3; ++k) {
    const math::Vec3 a{axis[k][0], axis[k][1], axis[k][2]};
    const unsigned blocks = blocks_of(static_cast<long long>(steps[k] + 1) * g.n, 256);
    wave_table_kernel<Real><<<blocks, 256, 0, stream>>>(g, a, steps[k], tables[k]);
    VF_LAUNCH_CHECK(stream);
  }
}

template <class Real, class Value>
void launch_wave_sums(const WaveView<Real>& w, const Value* x, Real* partial, const int* phase, cudaStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(w.jobs * w.parts);
  wave_sums_kernel<Real, Value><<<blocks, kWaveThreads, 0, stream>>>(w, x, partial, phase);
  VF_LAUNCH_CHECK(stream);
}

template <class Real>
void launch_wave_weights(const WaveView<Real>& w, const Real* partial, Real* sums, Real* field, const int* phase,
                         cudaStream_t stream) {
  wave_weights_kernel<Real><<<blocks_of(w.slots, 256), 256, 0, stream>>>(w, partial, sums, field, phase);
  VF_LAUNCH_CHECK(stream);
}

template <class Real>
void launch_wave_values(const WaveView<Real>& w, const Real* field, double* y, const int* phase, cudaStream_t stream) {
  wave_values_kernel<Real><<<blocks_of(w.n, kWarpSize), kWarpBlock, 0, stream>>>(w, field, y, phase);
  VF_LAUNCH_CHECK(stream);
}

template void launch_wave_tables<double>(const GeometryView&, const double (*)[3], const int*, const WaveView<double>&,
                                         double2* const*, cudaStream_t);
template void launch_wave_tables<float>(const GeometryView&, const double (*)[3], const int*, const WaveView<float>&,
                                        float2* const*, cudaStream_t);
template void launch_wave_sums<double, double>(const WaveView<double>&, const double*, double*, const int*, cudaStream_t);
template void launch_wave_sums<float, double>(const WaveView<float>&, const double*, float*, const int*, cudaStream_t);
template void launch_wave_sums<float, float>(const WaveView<float>&, const float*, float*, const int*, cudaStream_t);
template void launch_wave_weights<double>(const WaveView<double>&, const double*, double*, double*, const int*, cudaStream_t);
template void launch_wave_weights<float>(const WaveView<float>&, const float*, float*, float*, const int*, cudaStream_t);
template void launch_wave_values<double>(const WaveView<double>&, const double*, double*, const int*, cudaStream_t);
template void launch_wave_values<float>(const WaveView<float>&, const float*, double*, const int*, cudaStream_t);

void launch_near_full(const GeometryView& g, const D4View& d, const GraphView& graph, const long long* prefix, long long items,
                      double beta, double cutoff, const double* diagonal, const double* x, double* partial, double* y,
                      cudaStream_t stream) {
  if (items > 0) {
    near_full_kernel<<<item_blocks(items), kWarpBlock, 0, stream>>>(g, d, graph, prefix, items, beta, cutoff * cutoff, x, partial);
    VF_LAUNCH_CHECK(stream);
  }
  near_full_reduce<<<blocks_of(g.n, 256), 256, 0, stream>>>(g, prefix, partial, diagonal, x, y);
  VF_LAUNCH_CHECK(stream);
}

void launch_near_count(const GeometryView& g, const GraphView& graph, double cutoff, long long* count, cudaStream_t stream) {
  near_count_kernel<<<warp_grid(g.n + 1), kWarpBlock, 0, stream>>>(g, graph, cutoff * cutoff, count);
  VF_LAUNCH_CHECK(stream);
}

void launch_near_fill(const GeometryView& g, const D4View& d, const GraphView& graph, double beta, double cutoff,
                      const long long* row, int* column, float* value, cudaStream_t stream) {
  near_fill_kernel<<<warp_grid(g.n), kWarpBlock, 0, stream>>>(g, d, graph, beta, cutoff * cutoff, row, column, value);
  VF_LAUNCH_CHECK(stream);
}

void launch_near_apply(const GeometryView& g, const NearView& near, const double* diagonal, const ChargeVectors& v, int k,
                       cudaStream_t stream) {
  near_apply_kernel<<<warp_grid(g.n), kWarpBlock, 0, stream>>>(g, near, diagonal, v, k % 2);
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_total(const ChargeVectors& v, double* x, double total, bool add, cudaStream_t stream) {
  charge_add_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, x, add);
  VF_LAUNCH_CHECK(stream);
  charge_total_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, x, total);
  VF_LAUNCH_CHECK(stream);
}

void launch_coarse_inverse(int size, const float* lower, float* inverse, cudaStream_t stream) {
  if (size == 0) return;
  coarse_inverse_kernel<<<warp_grid(size), kWarpBlock, 0, stream>>>(size, lower, inverse);
  VF_LAUNCH_CHECK(stream);
}

void launch_coarse(const WaveView<float>& w, const CoarseView& c, const ChargeVectors& v, float* partial, float* field,
                   const int* phase, cudaStream_t stream) {
  if (c.size == 0) return;
  launch_wave_sums(w, static_cast<const float*>(v.single), partial, phase, stream);
  coarse_collect_kernel<<<blocks_of(w.slots, 256), 256, 0, stream>>>(w, c, partial, phase);
  VF_LAUNCH_CHECK(stream);
  coarse_solve_kernel<<<warp_grid(w.slots), kWarpBlock, 0, stream>>>(w, c, field, phase);
  VF_LAUNCH_CHECK(stream);
  launch_wave_values(w, static_cast<const float*>(field), v.z, phase, stream);
}

void launch_extent(const GeometryView& g, const double (*axis)[3], double* partial, cudaStream_t stream) {
  const math::Vec3 a0{axis[0][0], axis[0][1], axis[0][2]}, a1{axis[1][0], axis[1][1], axis[1][2]}, a2{axis[2][0], axis[2][1], axis[2][2]};
  extent_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(g, a0, a1, a2, partial);
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_unit(const ChargeVectors& v, bool sum, cudaStream_t stream) {
  if (sum) {
    charge_unit_sum_kernel<<<1, kVectorThreads, 0, stream>>>(v);
  } else {
    charge_unit_kernel<<<blocks_of(v.n, 256), 256, 0, stream>>>(v);
  }
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_residual(const ChargeVectors& v, const double* b, const double* x, double shift, cudaStream_t stream) {
  charge_difference_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, b, shift);
  VF_LAUNCH_CHECK(stream);
  charge_start_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, b, x);
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_state(const ChargeVectors& v, double shift, cudaStream_t stream) {
  charge_rho_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, 1, true, nullptr);
  VF_LAUNCH_CHECK(stream);
  charge_state_kernel<<<1, kVectorThreads, 0, stream>>>(v, shift);
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_step(const ChargeVectors& v, int k, cudaStream_t stream) {
  charge_dots_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, k % 2);
  VF_LAUNCH_CHECK(stream);
  charge_step_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, k % 2);
  VF_LAUNCH_CHECK(stream);
}

void launch_charge_direction(const ChargeVectors& v, int k, double tolerance, cudaStream_t stream) {
  charge_rho_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, 3, false, v.state->phase + k % 2);
  VF_LAUNCH_CHECK(stream);
  charge_direction_kernel<<<kVectorBlocks, kVectorThreads, 0, stream>>>(v, k % 2, tolerance * tolerance);
  VF_LAUNCH_CHECK(stream);
}

void launch_waves_reverse(const GeometryView& g, const D4View& d, const GraphView& graph, const long long* prefix, long long items,
                          const EwaldView& e, const EwaldSplit& split, const WaveView<double>& w, const double* stress,
                          const double* sums_q, const double* field_q, const double* sums_nu, const double* field_nu,
                          const double* q, const double* nu, double* partial, const AccumView& acc, cudaStream_t stream) {
  if (items > 0) {
    near_reverse_kernel<<<item_blocks(items), kWarpBlock, 0, stream>>>(g, d, graph, prefix, items, split.beta,
                                                                      split.cutoff * split.cutoff, q, nu, partial);
    VF_LAUNCH_CHECK(stream);
  }
  // The constant is one over the volume, so its derivative by a strain is -c0 along the diagonal.
  const math::Vec3 normal{split.strain_sum[0] - split.constant, split.strain_sum[1] - split.constant,
                          split.strain_sum[2] - split.constant};
  const math::Vec3 shear{split.strain_sum[3], split.strain_sum[4], split.strain_sum[5]};
  near_reverse_reduce<<<blocks_of(g.n, 256), 256, 0, stream>>>(g, prefix, partial, e.self_vir, normal, shear, q, nu, acc);
  VF_LAUNCH_CHECK(stream);
  math::Vec3 a[3];
  for (std::size_t k = 0; k < 3; ++k) a[k] = {split.axis[k][0], split.axis[k][1], split.axis[k][2]};
  wave_gradient_kernel<<<blocks_of(g.n, kWarpSize), kWarpBlock, 0, stream>>>(w, a[0], a[1], a[2], field_q, field_nu, q, nu, acc);
  VF_LAUNCH_CHECK(stream);
  const int blocks = std::min({64, g.n, w.pairs});
  wave_virial_kernel<<<static_cast<unsigned>(blocks), kVectorThreads, 0, stream>>>(w, blocks, a[0], a[1], a[2], stress, sums_q,
                                                                                 sums_nu, acc);
  VF_LAUNCH_CHECK(stream);
}

}  // namespace vanderfast::cuda

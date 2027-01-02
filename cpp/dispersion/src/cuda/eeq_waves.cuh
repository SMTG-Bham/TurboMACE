// The EEQ charge equations without a stored matrix (see core/ewald_split.hpp).
//
// A q is a sum over near pairs, from the list of the coordination numbers, and over waves. Conjugate gradients on
// sum q = Q run with near pairs and waves in single precision, a short split that is good to about 1e-6, and corrections
// with the residual of the full split in double precision bring the solution to rounding.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "../core/ewald_split.hpp"
#include "d4_kernels.cuh"
#include "resources.cuh"

namespace vanderfast::cuda {

template <class Real>
struct WaveType;
template <>
struct WaveType<double> {
  using Pair = double2;
};
template <>
struct WaveType<float> {
  using Pair = float2;
};

// The waves of one split on the device.
template <class Real>
struct WaveView {
  int n;       // atoms
  int pairs, jobs, slots;
  int parts;   // of the atoms, for the sums over atoms
  int part_atoms;
  const WavePair* pair;
  const WaveJob* job;
  const typename WaveType<Real>::Pair* table[3];  // [steps + 1][n] cos and sin of step * phase, per axis
  const Real* weight;                             // [2 * slots]
};

constexpr int kVectorBlocks = 128;  // fixed, so that sums do not depend on the device

// State of the conjugate gradients, and of the last residual.
struct ChargeState {
  double rho[2];  // r.M^-1 r before and after an iteration, by its parity
  double first;   // at the start
  double rmax, xmax, bmax;
  double mean;    // the multiplier of the constraint
  int phase[2];   // 1 iterating, 2 converged, 3 not positive definite; of even and odd iterations
  int iterations;
};

// Vectors of the conjugate gradients. The preconditioner P is the inverse of A's diagonal and its longest waves.
struct ChargeVectors {
  int n;
  double* minv;             // [n] 1 / A_ii
  double* unit;             // [n] P 1
  double* unit_sum;         // [1] its sum
  double *d, *r, *z, *p, *y;  // [n] correction, residual, P r, direction, product
  float* single;            // [n] what the next sums over waves and near pairs take: p, or r / A_ii
  double* partial;          // [5 * kVectorBlocks]
  ChargeState* state;
};

// The longest waves in the preconditioner (CoarseWaves).
struct CoarseView {
  int size;
  const int2* index;      // [slots] the waves of centre + m and centre - m, or -1
  const float* inverse;   // [size * size] -S^-1
  float* values;          // [size]
};

// Rows of the near pairs of the short split.
struct NearView {
  const long long* row;  // [n + 1]
  const int* column;
  const float* value;
};

// Launches with a ``phase`` do nothing unless it is 1.
template <class Real>
void launch_wave_tables(const GeometryView& g, const double (*axis)[3], const int* steps, const WaveView<Real>& w,
                        typename WaveType<Real>::Pair* const* tables, cudaStream_t stream);
// partial[part][slot][4]: sums over the atoms of a part of x (cos f, sin f) x (cos m t, sin m t).
template <class Real, class Value>
void launch_wave_sums(const WaveView<Real>& w, const Value* x, Real* partial, const int* phase, cudaStream_t stream);
// The sums over all parts (``sums``, may be null) and their products with the weights (``field``).
template <class Real>
void launch_wave_weights(const WaveView<Real>& w, const Real* partial, Real* sums, Real* field, const int* phase,
                         cudaStream_t stream);
// y += field at the atoms.
template <class Real>
void launch_wave_values(const WaveView<Real>& w, const Real* field, double* y, const int* phase, cudaStream_t stream);

// Near pairs of the full split, evaluated each time: y_i = D_i x_i + sum_j a(r_ij) x_j.
void launch_near_full(const GeometryView& g, const D4View& d, const GraphView& graph, const long long* prefix, long long items,
                      double beta, double cutoff, const double* diagonal, const double* x, double* partial, double* y,
                      cudaStream_t stream);
// Those of the short split: rows are counted, then filled.
void launch_near_count(const GeometryView& g, const GraphView& graph, double cutoff, long long* count, cudaStream_t stream);
void launch_near_fill(const GeometryView& g, const D4View& d, const GraphView& graph, double beta, double cutoff,
                      const long long* row, int* column, float* value, cudaStream_t stream);
void launch_near_apply(const GeometryView& g, const NearView& near, const double* diagonal, const ChargeVectors& v, int k,
                       cudaStream_t stream);

// The longest waves of the preconditioner: z += field of -S^-1 B^T single.
void launch_coarse_inverse(int size, const float* lower, float* inverse, cudaStream_t stream);
void launch_coarse(const WaveView<float>& w, const CoarseView& c, const ChargeVectors& v, float* partial, float* field,
                   const int* phase, cudaStream_t stream);
// unit = P 1: z and single before launch_coarse, unit and its sum (``sum``) after it.
void launch_charge_unit(const ChargeVectors& v, bool sum, cudaStream_t stream);

// The largest and the largest negative coordinate along three axes in each of kVectorBlocks parts of the atoms, [6][blocks].
void launch_extent(const GeometryView& g, const double (*axis)[3], double* partial, cudaStream_t stream);

// x += P 1 (total - sum x) / sum P 1, after x += d with ``add``.
void launch_charge_total(const ChargeVectors& v, double* x, double total, bool add, cudaStream_t stream);
// r = b - v.y, without its mean, which is near ``shift``; the largest |r|, |x| and |b|; d = 0. Then launch_coarse, and the first
// direction and the state.
void launch_charge_residual(const ChargeVectors& v, const double* b, const double* x, double shift, cudaStream_t stream);
void launch_charge_state(const ChargeVectors& v, double shift, cudaStream_t stream);
// Iteration ``k`` after v.y = A p (launch_near_apply and the waves): d and r. Then launch_coarse, and the next direction.
void launch_charge_step(const ChargeVectors& v, int k, cudaStream_t stream);
void launch_charge_direction(const ChargeVectors& v, int k, double tolerance, cudaStream_t stream);

// Gradient and virial of -nu^T A q.
void launch_waves_reverse(const GeometryView& g, const D4View& d, const GraphView& graph, const long long* prefix, long long items,
                          const EwaldView& e, const EwaldSplit& split, const WaveView<double>& w, const double* stress,
                          const double* sums_q, const double* field_q, const double* sums_nu, const double* field_nu,
                          const double* q, const double* nu, double* partial, const AccumView& acc, cudaStream_t stream);

// Whether the charge equations of ``n`` atoms are solved without a stored matrix: from 6,000 atoms, or as TM_D4_MATRIX says
// (0 never stores one where the waves give the same numbers, 1 always does).
bool prefer_waves(std::size_t n);

// Solves the charge equations of one context.
class WaveCharges {
 public:
  WaveCharges() = default;
  WaveCharges(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters);

  // Distance up to which near pairs and waves together give the matrix of ``setup`` in this cell, at most ``radius``, and less
  // than ``vacuum``, as the graph holds no images along directions without periodicity. 0 if there is none.
  static double cutoff(const EwaldSetup& setup, const std::array<double, 9>& cell, const std::vector<double>& widths, double radius,
                       double vacuum = std::numeric_limits<double>::infinity());

  // Smallest distance between the atoms and their images along the directions without periodicity. Waits for the device.
  double vacuum(const GeometryView& g, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc);

  // Tables and near pairs of a geometry; ``g`` belongs to the graph and ``wrapped`` lies in the cell.
  void prepare(const GeometryView& g, const GeometryView& wrapped, const D4View& d, const EwaldView& e, const EwaldSetup& setup,
               const std::array<double, 9>& cell, const std::vector<double>& widths, const std::vector<double>& diagonal,
               const std::vector<int>& species, const GraphView& graph, const long long* prefix, long long items, double radius);

  // A x + lambda = b, sum x = total; x holds lambda behind the n values. False if it did not converge. ``slot`` is 0 for the
  // charges and 1 for the adjoint.
  bool solve(int slot, const double* b, double total, double* x, bool warm, double tolerance, int max_iterations);

  // Gradient and virial of -nu^T A q from the two solutions.
  void reverse(const double* q, const double* nu, const AccumView& acc);

  int iterations[2] = {0, 0};
  int corrections[2] = {0, 0};
  double error[2] = {0.0, 0.0};
  std::size_t near_bytes = 0;

 private:
  template <class Real>
  struct Waves {
    EwaldSplit split;
    std::array<double, 9> cell{};
    double cutoff = 0.0, alpha = 0.0;
    std::array<long long, 3> offset{};  // of the tables
    WaveView<Real> view{};
    DeviceBuffer<WavePair> pair;
    DeviceBuffer<WaveJob> job;
    DeviceBuffer<Real> weight, partial, field;
    DeviceBuffer<typename WaveType<Real>::Pair> tables;
    DeviceBuffer<double> diagonal;  // [species]
    std::vector<Real> host_weight;
    std::vector<double> host_diagonal;
  };
  template <class Real>
  void make(Waves<Real>& w, AllocationCounters* counters);
  template <class Real>
  bool build(Waves<Real>& w, const EwaldSetup& setup, const std::array<double, 9>& cell, double cutoff, double reach,
             double wave_reach, const std::vector<double>& diagonal);
  template <class Real>
  void tables(Waves<Real>& w);
  void apply(int slot, const double* x);
  const ChargeState& state();

  cudaMemPool_t pool_ = nullptr;
  cudaStream_t stream_ = nullptr;
  GeometryView g_{}, wrapped_{};
  D4View d_{};
  EwaldView e_{};
  GraphView graph_{};
  const long long* prefix_ = nullptr;
  long long items_ = 0;
  double dmax_ = 0.0;

  Waves<double> full_;
  Waves<float> short_, coarse_;
  DeviceBuffer<double> stress_, sums_, fields_, near_partial_, vectors_;
  std::vector<double> minv_;
  double minv_sum_ = 0.0;
  CoarseWaves host_coarse_;
  CoarseView c_{};
  DeviceBuffer<int2> coarse_index_;
  DeviceBuffer<float> coarse_lower_, coarse_inverse_, coarse_values_, short_sums_;
  PinnedBuffer<float> host_sums_;
  DeviceBuffer<float> single_;
  DeviceBuffer<long long> near_count_, near_row_;
  DeviceBuffer<int> near_column_;
  DeviceBuffer<float> near_value_;
  DeviceBuffer<unsigned char> scan_;
  DeviceBuffer<ChargeState> state_;
  PinnedBuffer<ChargeState> host_state_;
  PinnedBuffer<long long> host_count_;
  DeviceBuffer<double> extent_;
  PinnedBuffer<double> host_extent_;
  ChargeVectors v_{};
};

}  // namespace vanderfast::cuda

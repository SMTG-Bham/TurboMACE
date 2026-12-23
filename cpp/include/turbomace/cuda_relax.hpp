#pragma once
// One step of a fixed-cell L-BFGS relaxation batch as one kernel (plain C++ interface; implementation in
// cpp/src/cuda/cuda_relax.cu). Used by turbomace.relax (relax/_fused.py, TM_RELAX_FUSED) on small systems, where the
// ~100 tiny torch kernels of a step and the copies around their CUDA graph cost more than the model. All pointers are
// device pointers of contiguous arrays, ``stream`` is a cudaStream_t.
#include <cstdint>

namespace turbomace {

constexpr int64_t kRelaxMaxPairs = 32;  // the longest history cuda_relax_lbfgs takes

struct RelaxLbfgsArgs {
  int64_t n_atoms;    // atoms, sorted by system
  int64_t n_systems;
  int64_t pairs;      // stored pairs m
  int64_t max_steps;
  double fmax, h0, maxstep, curvature_eps;
  uintptr_t offsets;          // int64[S + 1], first atom of each system
  uintptr_t energy, forces;   // of this evaluation: double[S], double[N, 3]
  // the batch, written in place: double x[N, 3], energy[S], forces[N, 3]; int64 steps[S]; bool done, converged, failed[S]
  uintptr_t x, last_energy, last_forces, steps, done, converged, failed;
  // the optimiser's state (LBFGS.compact_tags): s, y [m, N, 3]; sy, gamma [m, S]; valid bool[m, S]; rinv, yy [m, S, m];
  // head int64[S]; prev_x, prev_g [N, 3]; has_prev bool[S]
  uintptr_t s, y, sy, gamma, valid, rinv, yy, head, prev_x, prev_g, has_prev;
  uintptr_t anchor;           // reference positions of the neighbour list, double[N, 3]
  uintptr_t work;             // double[N, 3]
  uintptr_t status;           // double[2]: 2 max |x - anchor| after the step, and the atoms of systems still relaxing
  uintptr_t scratch;          // double[2 S]
  uintptr_t ticket;           // uint32[1], zero between launches
};

void cuda_relax_lbfgs(const RelaxLbfgsArgs& a, uintptr_t stream);

}  // namespace turbomace

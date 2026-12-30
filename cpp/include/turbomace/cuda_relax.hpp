#pragma once
// One step of an L-BFGS relaxation batch as one kernel (plain C++ interface; implementation in
// cpp/src/cuda/cuda_relax.cu). Used by turbomace.relax (relax/_fused.py, TM_RELAX_FUSED) on small systems, where the
// ~100 tiny torch kernels of a step and the copies around their CUDA graph cost more than the model. The cell is fixed
// or moves through its log strain (turbomace.relax.ExpCell). All pointers are device pointers of contiguous arrays,
// ``stream`` is a cudaStream_t.
#include <cstdint>

namespace turbomace {

constexpr int64_t kRelaxMaxPairs = 32;  // the longest history cuda_relax_lbfgs takes

// The variable cell of turbomace.relax.ExpCell. Off (on = 0) the cell is fixed and nothing here is read.
struct RelaxCellArgs {
  int64_t on = 0;
  int64_t hydrostatic = 0, constant_volume = 0;
  double pressure = 0, max_log_strain = 0, volume_low = 0, volume_high = 0;
  double list_cutoff = 0;       // the strain's factor in the skin bound
  uintptr_t virial = 0;         // dE/dstrain of this evaluation, double[S, 3, 3]
  uintptr_t ref_cell = 0;       // the cells at the start, double[S, 3, 3]
  uintptr_t mask = 0;           // the strain components that relax, double[3, 3], or 0 (all)
  // the row scale c, the factor of the cell forces in the convergence test and the weight of the cell rows in the step
  // limit, double[S] each
  uintptr_t scale = 0, conv_scale = 0, step_scale = 0;
  uintptr_t x_cell = 0, stress = 0;             // written in place: c L and the stress, double[S, 3, 3]
  uintptr_t f_def = 0, cell = 0, pos = 0;       // written in place: F = exp(L), the cells, and the positions F x
  uintptr_t rows = 0;                           // work: the forces of the optimiser's rows, double[N + 3 S, 3]
  uintptr_t frac = 0, list_cinv = 0, list_cell = 0;  // skin_reference: double[N, 3], double[S, 3, 3]; 0: always rebuild
};

struct RelaxLbfgsArgs {
  int64_t n_atoms;    // atoms, sorted by system
  int64_t n_systems;
  int64_t n_rows;     // R: the optimiser's rows, the atoms and with a variable cell three per system after them
  int64_t pairs;      // stored pairs m
  int64_t max_steps;
  double fmax, h0, maxstep, curvature_eps;
  uintptr_t offsets;          // int64[S + 1], first atom of each system
  uintptr_t energy, forces;   // of this evaluation: double[S], double[N, 3]
  // the batch, written in place: double x[N, 3] (a variable cell: in the frame of the starting cell), energy[S],
  // forces[N, 3]; int64 steps[S]; bool done, converged, failed[S]
  uintptr_t x, last_energy, last_forces, steps, done, converged, failed;
  // the optimiser's state (LBFGS.compact_tags): s, y [m, R, 3]; sy, gamma [m, S]; valid bool[m, S]; rinv, yy [m, S, m];
  // head int64[S]; prev_x, prev_g [R, 3]; has_prev bool[S]
  uintptr_t s, y, sy, gamma, valid, rinv, yy, head, prev_x, prev_g, has_prev;
  uintptr_t anchor;           // fixed cell: reference positions of the neighbour list, double[N, 3]
  uintptr_t work;             // double[R, 3]
  uintptr_t status;           // double[2]: the skin bound after the step, and the atoms of systems still relaxing
  uintptr_t scratch;          // double[3 S]
  uintptr_t ticket;           // uint32[1], zero between launches
  RelaxCellArgs cell;
};

void cuda_relax_lbfgs(const RelaxLbfgsArgs& a, uintptr_t stream);

}  // namespace turbomace

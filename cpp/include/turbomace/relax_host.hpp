#pragma once
#include <cstdint>

// The per-step arithmetic of a CPU relaxation (turbomace.relax): serial loops over float64 arrays. One PyTorch operation
// costs a few microseconds whatever its size, and a step of L-BFGS with a variable cell takes several hundred of them,
// several times the model's own time for a small structure. Each function gives the bits of the PyTorch
// operations it stands for: relax_host.cpp is compiled without contraction (-ffp-contract=off), and std::fma is written
// where PyTorch's kernel fuses (the row norms).
//
// Rows are the optimiser's: the atoms, then three cell rows per system. system[r] in [0, n_systems) is the system of
// row r. Sums per system run in row order.
namespace turbomace::relax_host {

// Exponential preconditioner on three-component atom rows. Off-diagonal entries accumulate in edge order.
// Returns false for an edge outside [0, n).
bool laplacian(int64_t n, int64_t edges, const int64_t* snd, const int64_t* rcv, const double* off,
               const double* diag, const double* u, double* out);

struct Rows {
  int64_t n = 0;                   // rows
  int64_t n_systems = 0;
  const int64_t* system = nullptr;  // [n]
  const double* step_scale = nullptr;  // [n] weights of the rows in step limits, or null (all one)
};

// Pairs of L-BFGS as one ring per system: slot head[s] is the oldest, head[s] - 1 (mod m) the newest.
struct Ring {
  int64_t m = 0;
  double* s = nullptr;      // [m, n, 3]
  double* y = nullptr;      // [m, n, 3]
  double* rho = nullptr;    // [m, n_systems] 1 / s.y
  double* gamma = nullptr;  // [m, n_systems] s.y / y.y
  bool* valid = nullptr;    // [m, n_systems]
  int64_t* head = nullptr;  // [n_systems]
};

// r = H g by the two-loop recursion (Nocedal and Wright, Algorithm 7.4). The initial inverse Hessian is gamma I of each
// system's newest valid pair, h0 I without one.
void two_loop(const Rows& rows, const Ring& ring, const double* g, double h0, double* r);

// One step of turbomace.relax.LBFGS: stores the pair of the last step, writes the displacement dr of every row (zero
// where a system is not live) and updates the state in place.
void lbfgs(const Rows& rows, Ring& ring, const double* x, const double* f, const bool* live, double* prev_x,
           double* prev_g, bool* has_prev, double h0, double maxstep, double curvature_eps, double* dr);

struct FireParams {
  double maxstep, dtmax, finc, fdec, astart, fa;
  int64_t n_min;
};
// One step of turbomace.relax.FIRE: the displacement dr, with the velocities v and the state per system in place.
void fire(const Rows& rows, const double* f, const bool* live, double* v, double* dt, double* a, int64_t* n_up,
          bool* fresh, const FireParams& p, double* dr);

// out[b] = exp(a[b]) for n x n matrices, n <= 6, by turbomace.relax.cell.expm's fixed scaling and squaring.
void expm(int64_t batch, int64_t n, const double* a, double* out);

// turbomace.relax.cell.cell_gradient with the 3 x 3 algebra around it, per system: the deformation f_def = expm(x / c),
// the volume of the cell and out = -dH/dL / c for H = E + pressure V.
void exp_cell_forces(int64_t n_systems, double pressure, const double* x_cell, const double* c,
                     const double* dE_dstrain, const double* cell, double* out, double* f_def, double* volume);

// pos_i = sum_j s_j F_ij (transpose false) or sum_j s_j F_ji (true), F that of the row's system.
void deform_rows(const Rows& rows, const double* s, const double* f_def, bool transpose, double* pos);

// The convergence bookkeeping of a step (turbomace.relax.driver._advance_once) for the systems of the atom rows.
struct Progress {  // per system, but forces (the atoms'); read and replaced
  bool *done = nullptr, *converged = nullptr, *failed = nullptr;
  double *energy = nullptr, *forces = nullptr;
};
// energy and forces: the evaluation's; cell_force: the largest cell force per system (null: a fixed cell);
// relax_positions: whether the atoms' forces count. A system that was not done takes the evaluation's energy and forces,
// and is done when converged, not finite or after max_steps steps. The systems left are live and take a step.
void bookkeep(const Rows& atoms, const double* energy, const double* forces, const double* cell_force,
              bool relax_positions, double fmax, const int64_t* steps, int64_t max_steps, Progress& p, bool* live);

// turbomace.relax.ExpCell.advance without strain constraints: x_cell + dx with every component clamped to
// max_log_strain c, or x_cell where the volume of a live system would leave [low, high] of its start (runaway).
void exp_cell_advance(int64_t n_systems, const double* x_cell, const double* dx, const double* c, const bool* live,
                      double max_log_strain, double low, double high, double* out, bool* runaway);

// Whether all n values are finite.
bool all_finite(int64_t n, const double* a);

}  // namespace turbomace::relax_host

#pragma once
// Fused integrator halves of a velocity-Verlet MD step on the GPU (plain C++ interface; implementation in
// cpp/src/cuda/cuda_md.cu). Used by the step graphs of turbomace.md (md/_stepgraph.py, TM_MD_FUSED): the ~35
// tiny torch kernels of the two halves of a step become one launch each. Every operation is rounded like the
// torch kernel it replaces (explicit FMAs where torch contracts, separate roundings elsewhere), and both take the
// centre-of-mass sums from cuda_md_com, so trajectories are bit-identical to the unfused graphs. All pointers are device pointers, ``stream`` is a cudaStream_t.
#include <cstdint>
#include <cstddef>

namespace turbomace {

void cuda_cv_rotation(int64_t batches, uintptr_t covariance, uintptr_t output, uintptr_t stream);
void cuda_cv_images(int64_t batches, int64_t pairs, uintptr_t displacements, uintptr_t cells,
                    uintptr_t ranks, uintptr_t output, uintptr_t stream);

struct MdPreArgs {
  int64_t n_atoms;     // atoms, sorted by system
  int64_t n_systems;
  int64_t blob_numel;  // elements of one state snapshot (9 N + S [+ 9 S])
  int32_t has_w;       // the snapshot holds the virial (S, 3, 3) after the energies
  int32_t langevin;    // MID: v <- c1 v + sigma xi (noise already drawn); else one drift of dt
  int32_t fix_com;     // remove each system's centre-of-mass velocity after the noise
  int32_t pad;
  double half;         // half a time step (half kick, half drift)
  double dt;           // drift of the unsplit step
  double c1;
  uintptr_t offsets;   // int64[S + 1], first atom of each system
  uintptr_t pos, vel, forces, energy, virial;  // the state (views of the snapshot blob)
  uintptr_t ring, slot;  // snapshot ring (K, blob_numel) and its int64 write slot (incremented here)
  uintptr_t inv_mass, mass, total_mass, sigma, noise;
  uintptr_t anchor, extra;  // skin reference (N, 3) and the strain term (0-d)
  uintptr_t chk;            // (K, 2): skin bound and probe of the evaluation before this step
  uintptr_t scratch;        // double[2 S]; cuda_md_pre_split: 2 per block, with Langevin noise 5
  uintptr_t ticket;         // uint32[1], zero between launches
};

// One system over several blocks. With Langevin noise a block takes 256 atoms (two launches, the bits of cuda_md_pre).
void cuda_md_pre_split(const MdPreArgs& a, int num_blocks, uintptr_t stream);
void cuda_md_pre(const MdPreArgs& a, uintptr_t stream);
// Subtract each system's centre-of-mass velocity, to the bit as cuda_md_pre does after the noise.
void cuda_md_com(int64_t n_systems, uintptr_t offsets, uintptr_t mass, uintptr_t total_mass, uintptr_t vel,
                 uintptr_t stream);
// The same bits for one system, with a block per 256 atoms (sums: double[3] per block).
void cuda_md_com_split(int64_t n_atoms, uintptr_t mass, uintptr_t total_mass, uintptr_t vel, uintptr_t sums,
                       uintptr_t stream);
// v += half f / m on every atom (inv_mass 0: half f) and the step counter (int64[1], or 0 for none) += 1
void cuda_md_post(int64_t n_atoms, double half, uintptr_t vel, uintptr_t forces, uintptr_t inv_mass,
                  uintptr_t nstep, uintptr_t stream);

// Single-system float64 checks and NVE log. flags writes a bool for each
// requested test (energy/force first, then speed). status appends vmax
// to count double checks. twice_ke writes n terms, log writes 7 doubles.
void cuda_md_flags(int n, uintptr_t energy, uintptr_t force, uintptr_t vel, double dt, double limit,
                   uintptr_t flags, uintptr_t stream);
void cuda_md_status(int n, uintptr_t vel, int count, uintptr_t checks, uintptr_t result, uintptr_t stream);
bool cuda_md_sum(uintptr_t values, uintptr_t offsets, uintptr_t total, uintptr_t work, std::size_t bytes, uintptr_t stream);
// Per-system bounds on closing distance, one double per system. For fixed
// cells pass zero for all three cell pointers. Positions and anchors are
// contiguous (N,3) doubles. System indices are packed int64.
void cuda_md_stretch(int n, int systems, double radius, uintptr_t pos, uintptr_t anchor, uintptr_t system,
                     uintptr_t inv, uintptr_t ref, uintptr_t cell, uintptr_t result, uintptr_t stream);
// Standard normals double[n, 3] of the counter-based generator in python/turbomace/_hashrng.py, for int64 keys. With
// steps they are those at a step: add is its fold_step, or step points to it (int64). offset: the stream's.
void cuda_hash_normals(int64_t n, uintptr_t keys, bool steps, int64_t add, uintptr_t step, int64_t offset, uintptr_t out,
                       uintptr_t stream);
// Half steps of the Nose-Hoover chains (turbomace/md_chain.hpp) of n_systems systems with m thermostats each. d holds
// the n sub-step lengths (host memory). scale receives a double per system.
void cuda_md_chain(int64_t n_systems, int m, uintptr_t xi, uintptr_t p, uintptr_t q, uintptr_t ke2, uintptr_t ndof,
                   uintptr_t kt, int steps, int n, const double* d, uintptr_t scale, uintptr_t stream);
// A 3x3 matrix function (turbomace/md_cell.hpp, Op) of every system: a and, for kUnrotate, b hold 9 doubles per
// system, out 9 (kDet: 1).
void cuda_md_cell(int64_t n_systems, int op, uintptr_t a, uintptr_t b, uintptr_t out, uintptr_t stream);
void cuda_md_begin(uintptr_t slot, uintptr_t nstep, int64_t step, uintptr_t stream);
void cuda_md_twice_ke(int n, uintptr_t vel, uintptr_t mass, uintptr_t terms, uintptr_t stream);
void cuda_md_log(uintptr_t twice_ke, uintptr_t energy, uintptr_t virial, uintptr_t volume, double dof,
                 double kb, double gpa, double kt, uintptr_t row, uintptr_t stream);

}  // namespace turbomace

#pragma once
// The averages over a structure's space-group operations that turbomace.constraints.FixSymmetry takes in every step, in one
// loop on the CPU (symmetry_mean_host) and one kernel on CUDA (symmetry_mean_cuda). Operation g maps atom j onto atom i with
// the rotation Q_g, rows times Q_g being Q_g^T times columns, so a field u has the average
//     <u>_i = 1/|G| sum_g u_j(g, i) Q_g .
// All addresses are in the memory of the device that reads them.
#include <cstdint>

#include "turbomace/math/hd.hpp"

namespace turbomace {

struct SymmetryArgs {
  int64_t n_atoms = 0;     // of the structures with symmetry
  int64_t n_systems = 0;   // whose cells keep the symmetry
  uintptr_t atom = 0;      // int64[n_atoms], the row of each atom in the batch
  uintptr_t first = 0;     // int64[n_atoms + 1], the first of each atom's images, one per operation
  uintptr_t image = 0;     // int64[...], the rows of the atoms that the operations map onto it
  uintptr_t op = 0;        // int64[n_atoms], the first operation of its structure
  uintptr_t rotation = 0;  // double[operations, 3, 3]
  uintptr_t moves = 0;     // int64[n_atoms], whether its positions keep the symmetry
  uintptr_t weight = 0;    // double[atoms of the batch], the inverse masses in MD
  uintptr_t system = 0;    // int64[n_systems], the row of each system in the batch
  uintptr_t ops = 0;       // int64[n_systems, 2], its first operation and the end
};

// What u holds.
enum class SymmetryField : int32_t {
  displacements = 0,  // or velocities: u = <u>
  forces = 1,         // u = <w u> / w
  positions = 2,      // moved from x: u = x + <u - x>
};

// Average u over the operations in place. mean is working memory of n_atoms x 3.
void symmetry_mean_host(const SymmetryArgs& a, SymmetryField field, uintptr_t x, uintptr_t u, uintptr_t mean);
void symmetry_mean_cuda(const SymmetryArgs& a, SymmetryField field, uintptr_t x, uintptr_t u, uintptr_t mean,
                        uintptr_t stream);
// Average the 3x3 matrices g of the systems, Q^T g Q, in place.
void symmetry_cells_host(const SymmetryArgs& a, uintptr_t g);
void symmetry_cells_cuda(const SymmetryArgs& a, uintptr_t g, uintptr_t stream);

namespace symmetry {

template <class T>
TM_HD inline const T* in(uintptr_t p) {
  return reinterpret_cast<const T*>(p);
}

// out += v Q
TM_HD inline void add_turned(const double* v, const double* q, double* out) {
  for (int c = 0; c < 3; ++c) out[c] += v[0] * q[c] + v[1] * q[3 + c] + v[2] * q[6 + c];
}

TM_HD inline void mean_of_atom(const SymmetryArgs& a, SymmetryField field, int64_t k, const double* x, const double* u,
                               double* mean) {
  const int64_t begin = in<int64_t>(a.first)[k], end = in<int64_t>(a.first)[k + 1];
  const int64_t* image = in<int64_t>(a.image);
  const double* q = in<double>(a.rotation) + 9 * in<int64_t>(a.op)[k];
  double sum[3] = {0.0, 0.0, 0.0};
  for (int64_t e = begin; e < end; ++e, q += 9) {
    const int64_t j = image[e];
    double v[3] = {u[3 * j], u[3 * j + 1], u[3 * j + 2]};
    if (field == SymmetryField::positions)
      for (int c = 0; c < 3; ++c) v[c] -= x[3 * j + c];
    if (field == SymmetryField::forces)
      for (int c = 0; c < 3; ++c) v[c] *= in<double>(a.weight)[j];
    add_turned(v, q, sum);
  }
  double scale = end > begin ? 1.0 / double(end - begin) : 0.0;
  if (field == SymmetryField::forces) scale /= in<double>(a.weight)[in<int64_t>(a.atom)[k]];
  for (int c = 0; c < 3; ++c) mean[3 * k + c] = sum[c] * scale;
}

TM_HD inline void store_atom(const SymmetryArgs& a, SymmetryField field, int64_t k, const double* x, double* u,
                             const double* mean) {
  const int64_t i = in<int64_t>(a.atom)[k];
  if (field == SymmetryField::positions) {
    if (!in<int64_t>(a.moves)[k]) return;
    for (int c = 0; c < 3; ++c) u[3 * i + c] = x[3 * i + c] + mean[3 * k + c];
  } else {
    for (int c = 0; c < 3; ++c) u[3 * i + c] = mean[3 * k + c];
  }
}

TM_HD inline void mean_of_cell(const SymmetryArgs& a, int64_t k, double* all) {
  const int64_t begin = in<int64_t>(a.ops)[2 * k], end = in<int64_t>(a.ops)[2 * k + 1];
  double* g = all + 9 * in<int64_t>(a.system)[k];
  double sum[9] = {};
  for (int64_t o = begin; o < end; ++o) {
    const double* q = in<double>(a.rotation) + 9 * o;
    double t[9] = {};  // g Q
    for (int r = 0; r < 3; ++r) add_turned(g + 3 * r, q, t + 3 * r);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) sum[3 * r + c] += q[r] * t[c] + q[3 + r] * t[3 + c] + q[6 + r] * t[6 + c];
  }
  for (int e = 0; e < 9; ++e) g[e] = end > begin ? sum[e] / double(end - begin) : 0.0;
}

}  // namespace symmetry
}  // namespace turbomace

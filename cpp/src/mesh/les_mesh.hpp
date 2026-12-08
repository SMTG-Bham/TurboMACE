#pragma once
// Opt-in particle-mesh path of the MACELES k-space sum (lr_les, #544), host part. Built into the turbomace_mesh library
// (CMakeLists.txt) with the shared FFT; the CPU engine (cpu/polar.cpp, LesOp) runs whole systems on it, the CUDA engine
// (cuda/cuda_les_mesh.cu) uses the option parsing, mesh sizes and spline moduli.
//
// The direct op sums over the inclusive sphere 0 < |k| <= kc = 2 pi / dl of a periodic cell
//   E_k = (1 / 2V) sum_k 4 pi C g(k) |S(k)|^2,  g(k) = exp(-sigma^2 k^2 / 2) / k^2,  S(k) = sum_i q_i e^{i k.r_i}.
// The mesh path keeps that sphere and that kernel and estimates |S(k)|^2 by smooth particle-mesh Ewald: the charges
// are spread with cardinal B-splines M_p of order p onto a mesh of K_a points per cell vector,
//   Q(g) = sum_i q_i prod_a M_p(u_ia - g_a),  u_ia = K_a (fractional coordinate a of atom i),
// F = rFFT(Q), and |S(k_m)|^2 ~ B(m) |F(m)|^2 with the Euler spline moduli B (Essmann et al. 1995). The mesh index m
// has the signed frequencies h (fftfreq) and k_m = h_1 b_1 + h_2 b_2 + h_3 b_3, the same expression and sphere test as
// polar::kvectors, so the mesh sums over exactly the direct sum's k-vectors. With T(m) = 4 pi C g(k_m) B(m) / V,
//   E_k ~ (1/2) sum_m T(m) |F(m)|^2,  Psi = c2r(T F) (unnormalised),  phi_i = sum_g M(u_i - g) Psi(g),
// phi_i = dE_k/dq_i (the direct op's smooth potential), dE_k/dr_i = q_i grad_r_i sum_g M(u_i - g) Psi(g), and the
// strain derivative at fixed fractional coordinates sum_m [-k (x) dE_m/dk - delta E_m], dE_m/dk = E_m (-sigma^2 -
// 2 / k^2) k, the direct op's formula with |S|^2 -> B |F|^2. Each of these is the exact derivative of the mesh energy;
// against the direct sum they carry the mesh error, which falls geometrically with the spline order and the
// oversampling (the mesh points per cell vector over 2 ext + 1, ext the sphere's extent): docs/guide/maceles.md.
// Mesh forces do not sum exactly to zero (translation invariance holds to the mesh tolerance).

#include <array>
#include <cstdint>
#include <vector>

#include "fft.hpp"

namespace turbomace::lesmesh {

constexpr int kMinOrder = 4;
constexpr int kMaxOrder = 12;  // fd3_math.hpp: fd3::kMaxOrder (the spline weights' local arrays)

struct Options {
  int64_t min_atoms = 0;    // 0: off (the direct sum, default); n >= 1: periodic systems of at least n atoms
  int order = 10;           // B-spline order (even, kMinOrder..kMaxOrder)
  double oversample = 2.0;  // mesh points per cell vector over 2 ext + 1 (>= 1)
  // TM_LES_MESH (min_atoms), TM_LES_MESH_ORDER, TM_LES_MESH_OVERSAMPLE; invalid values throw
  static Options from_env();
  bool use(int64_t atoms) const { return min_atoms > 0 && atoms >= min_atoms; }
};

// the smallest n' >= n with no prime factor above 5
int good_size(int n);
// mesh points per cell vector of a cell (rows a_i) with reciprocal rows rc, for the sphere |k| <= kc
std::array<int, 3> mesh_dims(const double* cell, const double* rc, double kc, double oversample);
// B(m) per axis: 1 / |sum_{j=0}^{p-2} M_p(j + 1) e^{2 pi i h j / K}|^2, h = fftfreq(m, K)
std::vector<double> euler_moduli(int K, int order);

// One periodic system on the host (float64, OpenMP; deterministic: fixed-order sums, independent of the thread
// count). Positions are the system's atoms in its order (n x 3), charges q [n].
class HostSystem {
 public:
  // phi [n]: the smooth potential (dE_k/dq, no self term); W [9]: the strain derivative of E_k at fixed charges.
  // Keeps the mesh potential and the spline weights for backward.
  void forward(int64_t n, const double* pos, const double* q, const double* cell, int64_t system, double sigma,
               double C, double kc, const Options& o, double* phi, double* W);
  // g [n x 3] (+)= dE_k/dr at fixed charges, for the positions and charges of the last forward
  void backward(int64_t n, const double* q, double* g) const;
  std::array<int, 3> dims() const { return mesh_; }
  std::size_t bytes() const;
  void release();

 private:
  std::array<int, 3> mesh_{0, 0, 0};
  int order_ = 0;
  fft::Fft3d fft_;
  std::array<std::vector<double>, 3> bmod_;
  // T(m) on the half spectrum, for table_cell_ (and sigma, C, kc); 0 outside the sphere
  double table_key_[12] = {};
  bool table_ok_ = false;
  std::vector<double> table_;
  std::vector<double> grid_;  // Q, then Psi
  std::vector<fft::cplx> spec_;
  double inv_[9] = {};
  std::vector<int64_t> base_;  // [n][3]
  std::vector<double> sw_, sdw_;  // [n][3][order]
  std::vector<int> order_atoms_, block_start_;
};

}  // namespace turbomace::lesmesh

#pragma once
// Pieces of the long-range (polar) ops shared by the CPU (cpu/polar.cpp) and CUDA (cuda/cuda_polar.cu)
// backends: the GTO Fourier bases and their k-derivatives, graph_longrange's smoothed real-space Coulomb kernel,
// the displaced point charges of l = 1 multipoles, the per-system periodic handling and the k-vectors.
// Everything is float64. Functions callable from device code are TM_POLAR_HD.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_POLAR_HD __host__ __device__ __forceinline__
#else
#define TM_POLAR_HD inline
#endif

namespace turbomace {
namespace polar {

constexpr int kMaxW = 8;                 // field-feature widths
constexpr int kMaxF = kMaxW * 4;         // feature components per spin channel (widths x (l_max + 1)^2)
constexpr double kPi = 3.14159265358979323846;
constexpr double kY0 = 0.28209479177387814;  // 1 / sqrt(4 pi)
constexpr double kY1 = 0.48860251190291992;  // sqrt(3 / (4 pi))

// e3nn order (y, z, x) of the l = 1 components: component m is Cartesian axis perm(m)
TM_POLAR_HD int perm(int m) { return m == 0 ? 1 : (m == 1 ? 2 : 0); }

// pbc_handling codes (lowering: auto 0, realspace 1, pbc 2, slab 3, mixed_periodic 4, molecule_in_box 5; plus the
// flag H_OPEN_BOX below) and
// per-system modes (S_KMOL: k-space in mace-torch's box around an open system plus graph_longrange's molecule-in-box
// corrections; the CPU and CUDA engines)
// H_LES: the latent Ewald op of MACELES (lr_les): a fully periodic system in k-space, a fully open one in real
// space, anything else refused (mace-torch's MACELES would treat a slab as periodic in all three directions).
enum Handling { H_AUTO = 0, H_REALSPACE = 1, H_PBC = 2, H_SLAB = 3, H_MIXED = 4, H_MOL = 5, H_LES = 6 };
enum SysMode { S_REAL = 0, S_K = 1, S_KSLAB = 2, S_KMOL = 3 };
constexpr double kCubicMadelung = 2.837297;  // graph_longrange.utils.CUBIC_MADELUNG (checked at export)
// lr_les: relative tolerance of the k-space sphere |k|^2 <= (2 pi / dl)^2 (1 + tol), as the reference executor's
constexpr double kLesSphereTol = 1e-12;

// A GTO basis of widths sigma_w and l <= l_max: f_{w,l}(k) = pref[w][l] k^l exp(-sigma_w^2 k^2 / 2), times
// Y_lm(k) (integral normalisation) and the phase (-i)^l; pref includes graph_longrange's cl_scale.
struct GtoBasis {
  int lmax = 0, nw = 0;
  double sigma2[kMaxW] = {};
  double pref[kMaxW][2] = {};
  TM_POLAR_HD int nlm() const { return (lmax + 1) * (lmax + 1); }
  TM_POLAR_HD int size() const { return nw * nlm(); }
};

// values in the order (l, width, m): l = 0 real, l = 1 imaginary
TM_POLAR_HD void basis_eval(const GtoBasis& B, const double* kv, double k2, double* re, double* im) {
  const int nw = B.nw;
  for (int w = 0; w < nw; ++w) {
    const double g = exp(-0.5 * B.sigma2[w] * k2);
    re[w] = B.pref[w][0] * g * kY0;
    im[w] = 0;
    if (B.lmax >= 1)
      for (int m = 0; m < 3; ++m) {
        re[nw + 3 * w + m] = 0;
        im[nw + 3 * w + m] = -B.pref[w][1] * g * kY1 * kv[perm(m)];
      }
  }
}
// d/dk_b of the basis (same order)
TM_POLAR_HD void basis_grad(const GtoBasis& B, const double* kv, double k2, int b, double* re, double* im) {
  const int nw = B.nw;
  for (int w = 0; w < nw; ++w) {
    const double s2 = B.sigma2[w], g = exp(-0.5 * s2 * k2);
    re[w] = -s2 * kv[b] * B.pref[w][0] * g * kY0;
    im[w] = 0;
    if (B.lmax >= 1)
      for (int m = 0; m < 3; ++m) {
        const double v = -B.pref[w][1] * g * kY1;
        re[nw + 3 * w + m] = 0;
        im[nw + 3 * w + m] = v * (-s2 * kv[b] * kv[perm(m)] + (perm(m) == b ? 1.0 : 0.0));
      }
  }
}

// erf(d / (2 tau)) / (d + 1e-6) x c4 and its derivative in d
TM_POLAR_HD void rs_kernel(double d, double tau, double c4, double& f, double& df) {
  const double x = 0.5 / tau, e = erf(x * d), den = 1.0 / (d + 1e-6);
  f = c4 * e * den;
  df = c4 * (2.0 * x / sqrt(kPi) * exp(-x * x * d * d) * den - e * den * den);
}
// displaced point charges of one atom's multipoles q ([q, p_y, p_z, p_x] for ld = 1) at r, r + delta x, y, z
TM_POLAR_HD int rs_charges(int ld, const double* q, double delta, double* Q) {
  if (ld == 0) {
    Q[0] = q[0];
    return 1;
  }
  Q[1] = q[3] / delta;
  Q[2] = q[1] / delta;
  Q[3] = q[2] / delta;
  Q[0] = q[0] - (Q[1] + Q[2] + Q[3]);
  return 4;
}
TM_POLAR_HD void rs_charges_bwd(int ld, const double* dQ, double delta, double* dq) {
  dq[0] += dQ[0];
  if (ld == 0) return;
  dq[3] += (dQ[1] - dQ[0]) / delta;
  dq[1] += (dQ[2] - dQ[0]) / delta;
  dq[2] += (dQ[3] - dQ[0]) / delta;
}
TM_POLAR_HD void sub_pos(const double* r, int sub, double delta, double* out) {
  out[0] = r[0];
  out[1] = r[1];
  out[2] = r[2];
  if (sub > 0) out[sub - 1] += delta;
}
// (r, i) = (ar + i ai) (br + i bi)
TM_POLAR_HD void cmul(double ar, double ai, double br, double bi, double& r, double& i) {
  r = ar * br - ai * bi;
  i = ar * bi + ai * br;
}
// e^{i k.r} = cs + i sn of k = n1 b1 + n2 b2 + n3 b3 from the power-table entries (c_a, s_a) = z_a^{n_a}:
// (z1 z2) z3 (the caller conjugates the entries of negative n_a)
TM_POLAR_HD void pow_phase(double c1, double s1, double c2, double s2, double c3, double s3, double& cs, double& sn) {
  double xr, xi;
  cmul(c1, s1, c2, s2, xr, xi);
  cmul(xr, xi, c3, s3, cs, sn);
}

// ------------------------------------------------------------------------------------------- host only
// Flag of a handling code (LrParams::mode; the .tmace reader sets it from the lr ops' "open_cell" attribute, which
// load(..., polar_open_cell=) sets): an open system (no periodic flag) under 'pbc' or 'slab' runs in k-space in
// mace-torch's box around its atoms, as mace-torch's calculator does (the default). Without it
// (polar_open_cell='given') it runs in the cell given with it, as TurboMACE did before.
constexpr int H_OPEN_BOX = 8;

// The per-system mode of handling code `handling` for periodic flags p. *box (if given) is set when the system's
// k-space sum takes mace-torch's box around its atoms instead of its cell (S_KMOL, and an open system under 'pbc' or
// 'slab' with H_OPEN_BOX). box_ok: the backend builds that box (the CPU engine); the others refuse those systems.
inline int system_mode(int handling, const bool* p, bool box_ok = false, bool* box = nullptr) {
  const bool any = p[0] || p[1] || p[2], slab = p[0] && p[1] && !p[2];
  if (box) *box = false;
  const auto in_box = [box_ok, box](int m) {
    if (!box_ok) {
      if (m == S_KMOL)
        throw std::invalid_argument("polar: molecule-in-box electrostatics (an open system under pbc_handling "
                                    "'mixed_periodic' or 'molecule_in_box') run on the CPU engine only");
      throw std::invalid_argument(
          "polar: an open system (no periodic direction) under pbc_handling 'pbc' or 'slab' runs in mace-torch's box "
          "around its atoms by default, which only the CPU engine builds; load the model with "
          "polar_open_cell='given' to use the cell given with the structure instead (TurboMACE's behaviour before)");
    }
    if (box) *box = true;
    return m;
  };
  const bool open_box = !any && (handling & H_OPEN_BOX) != 0;
  switch (handling & ~H_OPEN_BOX) {
    case H_REALSPACE: return S_REAL;
    case H_PBC: return open_box ? in_box(S_K) : int(S_K);
    case H_SLAB: return open_box ? in_box(S_KSLAB) : int(S_KSLAB);
    case H_MIXED:
      if (!any) return in_box(S_KMOL);
      return slab ? S_KSLAB : S_K;
    case H_MOL:
      if (any)
        throw std::invalid_argument("polar: pbc_handling 'molecule_in_box' takes open systems only (no periodic "
                                    "direction), as mace-torch's calculator");
      return in_box(S_KMOL);
    case H_LES:
      if (any && !(p[0] && p[1] && p[2]))
        throw std::invalid_argument("MACELES: slabs and other partially periodic systems are not supported (fully "
                                    "periodic or fully open structures only)");
      return any ? int(S_K) : int(S_REAL);
    default: return !any ? S_REAL : (slab ? S_KSLAB : S_K);
  }
}

// graph_longrange's corrections of a molecule in a periodic box (MonopoleDipoleCorrectionBlock for the energy,
// CorrectivePotentialBlock for the features): from the system's charge Qt, dipole D = sum (q r + p) and isotropic
// quadrupole T = sum (q |r|^2 + 2 p.r), the potential and field at r of
//   dE/dq = a Qt + b (4 pi D.r - 2 pi T - 2 pi Qt |r|^2),  dE/dp = 4 pi b (D - Qt r),
// a = Madelung C' / V^e, b = C' / (3 V), C' = field constant / (4 pi). graph_longrange takes the box length as
// V^0.3333 for the energy and V^0.333333 for the features (e); E = sum (q dE/dq + p.dE/dp) / 2.
struct MolMoments {
  double Qt = 0, D[3] = {0, 0, 0}, T = 0;
};
// moments of n atoms' multipoles q (row i at q + i * stride: [q, p_y, p_z, p_x] for ld = 1) at positions r(i)
template <class R>
MolMoments mol_moments(int64_t n, int ld, const double* q, int64_t stride, R&& r) {
  MolMoments M;
  for (int64_t i = 0; i < n; ++i) {
    const double* x = r(i);
    const double* qi = q + i * stride;
    const double p[3] = {ld ? qi[3] : 0.0, ld ? qi[1] : 0.0, ld ? qi[2] : 0.0};
    M.Qt += qi[0];
    for (int k = 0; k < 3; ++k) M.D[k] += qi[0] * x[k] + p[k];
    M.T += qi[0] * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) + 2 * (p[0] * x[0] + p[1] * x[1] + p[2] * x[2]);
  }
  return M;
}
// the coefficients a, b of a box of volume vol
inline void mol_coeffs(double C, double vol, double e, double& a, double& b) {
  const double Cp = C / (4 * kPi);
  a = kCubicMadelung * Cp / std::pow(vol, e);
  b = Cp / (3 * vol);
}
// potential V and Cartesian field (dE/dp) at r: out = [V, x, y, z]
inline void mol_field(const MolMoments& M, double a, double b, const double* r, double* out) {
  const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
  const double Dr = M.D[0] * r[0] + M.D[1] * r[1] + M.D[2] * r[2];
  out[0] = a * M.Qt + b * (4 * kPi * Dr - 2 * kPi * M.T - 2 * kPi * M.Qt * r2);
  for (int k = 0; k < 3; ++k) out[1 + k] = 4 * kPi * b * (M.D[k] - M.Qt * r[k]);
}

// What kvectors found for one cell. Every k-vector is k = n1 b1 + n2 b2 + n3 b3, so e^{i k.r} is the product of
// the powers z_a^{n_a} of z_a = e^{i b_a.r}: power tables of |m| < nmax[a] per atom give every phase (n1 >= 0;
// negative powers are complex conjugates).
struct KCell {
  double vol = 0;            // |det|
  double rc[9] = {};         // reciprocal rows b_a = 2 pi inv(cell)^T rows
  int32_t nmax[3] = {0, 0, 0};  // 1 + the largest |n_a| of the cell's k-vectors (0 without k-vectors)
};

// The error of a cell of zero volume. A system periodic in some directions only (pbc p) is told what to do: the
// k-space sum takes images along all three cell vectors, so each non-periodic direction needs a cell vector with
// vacuum (ASE's slab cell [a, b, 0] has none). There is no 2D Ewald sum: the energy depends on that vacuum length.
// The text keeps "has a singular cell", which the MD driver's failure path matches (_CELL_ERRORS).
inline std::string singular_cell_error(int64_t system, const bool* p) {
  std::string msg = "polar: system " + std::to_string(system) + " has a singular cell";
  if (!p || !(p[0] || p[1] || p[2]) || (p[0] && p[1] && p[2])) return msg;
  static const char* const kAxis[3] = {"x", "y", "z"};
  std::string per, open, axes;
  int n_open = 0;
  for (int i = 0; i < 3; ++i) {
    std::string& s = p[i] ? per : open;
    s += std::string(s.empty() ? "" : ", ") + kAxis[i];
    if (!p[i]) {
      axes += std::string(axes.empty() ? "" : ", ") + std::to_string(i);
      ++n_open;
    }
  }
  if (n_open > 1) axes = "(" + axes + ")";
  return msg + " (periodic along " + per + " only; the cell spans no volume along " + open +
         "): the k-space sum of a polar model needs a cell of non-zero volume, so give each non-periodic direction "
         "a cell vector with vacuum beyond the atoms, e.g. in ASE atoms.center(vacuum=10.0, axis=" + axes +
         "); the energy depends on that vacuum length (no 2D Ewald sum)";
}

// The block layout an lr op reads and writes: nchan spin channels of l = 0..lmax, every block mul copies of its
// l (lr_feat: the multipoles in, 1 copy, and the features out, one copy per GTO width; lr_energy: the total
// multipoles, one channel). The ops index the blocks by (channel, l) and the rows by node * (2l + 1) * mul, so a
// program with another layout would read and write out of bounds: refuse it when the op is added (CPU and CUDA).
template <class IR>  // turbomace::Irreps (engine.hpp); a template so that this header needs no engine header
inline void check_lr_irreps(const char* op, const char* attr, const IR& ir, int nchan, int lmax, int mul) {
  if (lmax < 0 || lmax > 1)
    throw std::runtime_error(std::string(op) + ": multipoles and field features up to l = 1 are supported, got l = " +
                             std::to_string(lmax));
  bool ok = ir.b.size() == size_t(nchan * (lmax + 1));
  for (size_t i = 0; ok && i < ir.b.size(); ++i) ok = ir.b[i].l == int(i) % (lmax + 1) && ir.b[i].mul == mul;
  if (ok) return;
  auto block = [](int m, int l, int p) { return std::to_string(m) + "x" + std::to_string(l) + (p < 0 ? "o" : "e"); };
  std::string want, got;
  for (int c = 0; c < nchan; ++c)
    for (int l = 0; l <= lmax; ++l) want += (want.empty() ? "" : "+") + block(mul, l, l % 2 ? -1 : 1);
  for (const auto& B : ir.b) got += (got.empty() ? "" : "+") + block(B.mul, B.l, B.p);
  throw std::runtime_error(std::string(op) + ": " + attr + " is " + (got.empty() ? "empty" : got) + " (" +
                           std::to_string(ir.b.size()) + (ir.b.size() == 1 ? " block" : " blocks") + "); expected " + want + " (" + std::to_string(nchan) +
                           " spin channel" + (nchan > 1 ? "s" : "") + " of l = 0.." + std::to_string(lmax) + ", " +
                           std::to_string(mul) + " cop" + (mul > 1 ? "ies" : "y") + " per block)");
}

// k-vectors of one cell (rows a_i) in the half space (n1 > 0, or n1 = 0 and n2 > 0, or n1 = n2 = 0 and n3 > 0)
// with |k| <= kc, appended to k [.,3], k2 and their integer triplets n [.,3]. k = 0 carries no Coulomb energy.
// p: the system's periodic flags (for the error of a singular cell), or null.
// rel >= 0 (lr_les): the inclusive sphere |k|^2 <= kc^2 (1 + rel) with |n_a| <= floor(kc |a_a| / 2 pi), so a
// k-vector on the sphere is kept whatever the rounding of its length (the reference executor's rule). The default
// (rel < 0) is the polar ops' rule, unchanged.
// The reciprocal rows rc (b_a = 2 pi inv(cell)^T rows) of a cell (rows a_i) and its determinant; refuses nonfinite and
// singular cells. Shared by kvectors and the MACELES mesh path, so both see the same k-vectors.
inline double reciprocal_rows(const double* cell, double* rc, int64_t system, const bool* p = nullptr) {
  for (int i = 0; i < 9; ++i)
    if (!std::isfinite(cell[i])) throw std::runtime_error("polar: nonfinite cell of system " + std::to_string(system));
  const double* a = cell;
  const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                     a[2] * (a[3] * a[7] - a[4] * a[6]);
  if (!(std::abs(det) > 1e-12) || !std::isfinite(det)) throw std::runtime_error(singular_cell_error(system, p));
  double inv[9];
  const double d = 1.0 / det;
  inv[0] = (a[4] * a[8] - a[5] * a[7]) * d;
  inv[1] = (a[2] * a[7] - a[1] * a[8]) * d;
  inv[2] = (a[1] * a[5] - a[2] * a[4]) * d;
  inv[3] = (a[5] * a[6] - a[3] * a[8]) * d;
  inv[4] = (a[0] * a[8] - a[2] * a[6]) * d;
  inv[5] = (a[2] * a[3] - a[0] * a[5]) * d;
  inv[6] = (a[3] * a[7] - a[4] * a[6]) * d;
  inv[7] = (a[1] * a[6] - a[0] * a[7]) * d;
  inv[8] = (a[0] * a[4] - a[1] * a[3]) * d;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) rc[3 * i + j] = 2 * kPi * inv[3 * j + i];
  return det;
}

// kc over the spacing of the reciprocal lattice planes along cell vector i: the k-vectors |k| <= kc have
// |n_i| <= floor(sphere_extent)
inline double sphere_extent(const double* a, const double* rc, int i, double kc) {
  const double len = std::sqrt(a[3 * i] * a[3 * i] + a[3 * i + 1] * a[3 * i + 1] + a[3 * i + 2] * a[3 * i + 2]);
  const double dot = (rc[3 * i] * a[3 * i] + rc[3 * i + 1] * a[3 * i + 1] + rc[3 * i + 2] * a[3 * i + 2]) / len;
  return kc / dot;
}

inline KCell kvectors(const double* cell, double kc, std::vector<double>& k, std::vector<double>& k2,
                      std::vector<int32_t>& n, int64_t system, const bool* p = nullptr, double rel = -1.0) {
  const double* a = cell;
  KCell out;
  double* rc = out.rc;
  const double det = reciprocal_rows(cell, rc, system, p);
  int64_t nmax[3];
  for (int i = 0; i < 3; ++i) {
    const double x = sphere_extent(a, rc, i, kc);
    nmax[i] = rel >= 0 && x < double(int64_t(1) << 30) ? int64_t(std::floor(x)) + 1 : int64_t(std::ceil(x));
    if (!(nmax[i] < (int64_t(1) << 30)))
      throw std::runtime_error("polar: system " + std::to_string(system) + " needs too many k-vectors");
  }
  // the loop below visits nmax0 x 2 nmax1 x 2 nmax2 integer triplets, an upper bound of the k-vectors it
  // appends (44 bytes each here, more per system and atom downstream). A thin or skewed cell can make that huge
  // although each direction is in range: admitted up to 2^31 - 1 before anything is appended (a product of
  // factors below 2^31 in double: exact below 2^53, so the comparison is too).
  const double triplets = double(nmax[0]) * double(2 * nmax[1]) * double(2 * nmax[2]);
  if (triplets > 2147483647.0) {
    char text[256];
    std::snprintf(text, sizeof text,
                  "polar: system %lld needs too many k-vectors: its k-space cutoff spans %.3g integer triplets "
                  "(%lld x %lld x %lld), more than 2^31 - 1",
                  (long long)system, triplets, (long long)nmax[0], (long long)(2 * nmax[1]),
                  (long long)(2 * nmax[2]));
    throw std::runtime_error(text);
  }
  const double k2max = rel >= 0 ? kc * kc * (1.0 + rel) : kc * kc;
  for (int64_t n1 = 0; n1 < nmax[0]; ++n1)
    for (int64_t n2 = (n1 > 0 ? -nmax[1] : 0); n2 < nmax[1]; ++n2)
      for (int64_t n3 = (n1 > 0 || n2 > 0 ? -nmax[2] : 1); n3 < nmax[2]; ++n3) {
        double kv[3];
        for (int c = 0; c < 3; ++c) kv[c] = double(n1) * rc[c] + double(n2) * rc[3 + c] + double(n3) * rc[6 + c];
        const double q2 = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
        if (q2 > k2max) continue;
        k.insert(k.end(), kv, kv + 3);
        k2.push_back(q2);
        const int64_t t[3] = {n1, n2, n3};
        for (int c = 0; c < 3; ++c) {
          n.push_back(int32_t(t[c]));
          out.nmax[c] = std::max(out.nmax[c], int32_t(std::abs(t[c]) + 1));
        }
      }
  out.vol = std::abs(det);
  return out;
}

// ------------------------------------------------------------------------- parameters of lr_feat / lr_energy
// Host only. Both backends parse the op parameters here (P: the engine's Params); the CPU keeps them, CUDA packs
// them into its by-value kernel constants (LrK). The width limit is the backend's: the CPU's arrays take kMaxW
// widths, CUDA's per-thread arrays 4; too_many is the backend's error message.

// GTO basis <pre>_sigma2 [nw], <pre>_pref [nw, 2]
template <class P>
GtoBasis read_gto_basis(const P& p, const std::string& pre, int lmax, int max_widths, const char* too_many) {
  GtoBasis B;
  B.lmax = lmax;
  const auto& s2 = p.reals(pre + "_sigma2");
  const auto& pf = p.reals(pre + "_pref");  // [nw, 2]
  if (s2.size() > size_t(max_widths)) throw std::runtime_error(too_many);
  B.nw = int(s2.size());
  for (int w = 0; w < B.nw; ++w) {
    B.sigma2[w] = s2[size_t(w)];
    B.pref[w][0] = pf[size_t(2 * w)];
    B.pref[w][1] = pf[size_t(2 * w + 1)];
  }
  return B;
}

struct LrParams {
  int ld = 0, lf = 0, mode = 0;  // multipole and field l_max; pbc_handling (Handling, with the flag H_OPEN_BOX)
  double kc = 0, C = 0, sigma_d = 0;
  GtoBasis dens, feat;
  bool field_si = false, energy_si = true;
  std::vector<double> si_feat, si_energy;  // [l][w], [l]
  double rs_off_f = 0.1, rs_off_e = 0.02;
  std::vector<double> rs_l0, rs_l1, rs_tau;  // [w]
  std::vector<double> ext;    // [F, 4] (columns V, E_z, E_x, E_y as graph_longrange orders them)
  std::vector<double> norms;  // [F]
};

// every parameter, read in this order (a missing one throws Params' error)
template <class P>
LrParams read_lr_params(const P& p, int max_widths, const char* too_many) {
  LrParams q;
  q.ld = int(p.i("multipoles_l"));
  q.lf = int(p.i("field_l"));
  for (int l : {q.ld, q.lf})  // before any array is sized by l (the CUDA constants hold l <= 1)
    if (l < 0 || l > 1)
      throw std::runtime_error("polar: multipoles and field features up to l = 1 are supported, got multipoles_l = " +
                               std::to_string(q.ld) + ", field_l = " + std::to_string(q.lf));
  q.mode = int(p.i("mode"));
  q.kc = p.f("kspace_cutoff");
  q.C = p.f("field_constant");
  q.sigma_d = p.f("density_width");
  q.dens = read_gto_basis(p, "dens", q.ld, max_widths, too_many);
  q.feat = read_gto_basis(p, "feat", q.lf, max_widths, too_many);
  q.field_si = p.i("field_si") != 0;
  q.energy_si = p.i("energy_si") != 0;
  q.si_feat = p.reals("si_feat");
  q.si_energy = p.reals("si_energy");
  q.rs_off_f = p.f("rs_feat_offset");
  q.rs_off_e = p.f("rs_energy_offset");
  q.rs_l0 = p.reals("rs_l0");
  q.rs_l1 = p.reals("rs_l1");
  q.rs_tau = p.reals("rs_tau");
  q.ext = p.reals("ext_matrix");
  q.norms = p.reals("norms");
  // the ops index these by (l, width) and feature column without bounds (CPU std::vector, CUDA fixed arrays): refuse
  // a program whose arrays do not have the sizes the exporter writes
  const size_t nw = size_t(q.feat.nw), F = nw * size_t((q.lf + 1) * (q.lf + 1));
  auto need = [](const char* name, const std::vector<double>& v, size_t n, const char* shape) {
    if (v.size() != n)
      throw std::runtime_error(std::string("polar: ") + name + " has " + std::to_string(v.size()) + " values; expected " +
                               std::to_string(n) + " (" + shape + ")");
  };
  need("si_feat", q.si_feat, size_t(std::min(q.ld, q.lf) + 1) * nw, "one per l = 0..min(multipoles_l, field_l) and width");
  need("si_energy", q.si_energy, size_t(q.ld + 1), "one per l = 0..multipoles_l");
  need("rs_l0", q.rs_l0, nw, "one per width");
  need("rs_l1", q.rs_l1, nw, "one per width");
  need("rs_tau", q.rs_tau, nw, "one per width");
  need("ext_matrix", q.ext, 4 * F, "4 per field feature column");
  need("norms", q.norms, F, "one per field feature column");
  return q;
}

}  // namespace polar
}  // namespace turbomace

#undef TM_POLAR_HD

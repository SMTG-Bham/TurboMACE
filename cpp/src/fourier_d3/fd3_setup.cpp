// FourierD3: reference tables, the low-rank C6 decomposition, mesh selection and option checks.

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "turbomace/dispersion_host.hpp"
#include "turbomace/fourier_d3.hpp"

namespace turbomace {

namespace {

// Cyclic Jacobi eigensolver of a symmetric n x n matrix (row major): eigenvalues w, eigenvectors as columns of vec.
void jacobi_eigh(int n, std::vector<double> a, std::vector<double>& w, std::vector<double>& vec) {
  vec.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) vec[i * n + i] = 1.0;
  double norm = 0.0;
  for (double x : a) norm += x * x;
  norm = std::sqrt(norm);
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) off += a[p * n + q] * a[p * n + q];
    if (std::sqrt(off) <= 1e-17 * norm || off == 0.0) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[p * n + q];
        if (apq == 0.0) continue;
        const double app = a[p * n + p], aqq = a[q * n + q];
        const double theta = (aqq - app) / (2.0 * apq);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; ++k) {  // A <- A J (columns p, q)
          const double akp = a[k * n + p], akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {  // A <- J^T A (rows p, q)
          const double apk = a[p * n + k], aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        a[p * n + q] = a[q * n + p] = 0.0;
        for (int k = 0; k < n; ++k) {
          const double vkp = vec[k * n + p], vkq = vec[k * n + q];
          vec[k * n + p] = c * vkp - s * vkq;
          vec[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  w.resize(n);
  for (int i = 0; i < n; ++i) w[i] = a[i * n + i];
}

}  // namespace

FourierD3Setup fourier_d3_setup(const std::vector<std::int32_t>& elements, double rank_tol, int max_rank) {
  if (elements.empty()) throw std::invalid_argument("FourierD3 needs at least one element");
  if (static_cast<int>(elements.size()) > 32)
    throw std::invalid_argument("FourierD3 supports at most 32 elements in one system");
  for (std::size_t i = 1; i < elements.size(); ++i)
    if (elements[i] <= elements[i - 1]) throw std::invalid_argument("FourierD3 elements must be ascending and unique");
  const auto t = host_d3_reference_tables(elements);
  FourierD3Setup out;
  out.elements = elements;
  const int s = static_cast<int>(elements.size());
  out.species = s;
  out.nref = t.nref;
  out.ref_cn = t.ref_cn;
  out.rcov = t.rcov;
  out.r4r2 = t.r4r2;
  std::vector<std::pair<int, int>> rows;
  for (int x = 0; x < s; ++x)
    for (int p = 0; p < t.nref[x]; ++p) rows.emplace_back(x, p);
  const int n = static_cast<int>(rows.size());
  std::vector<double> m(static_cast<std::size_t>(n) * n);
  double largest = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const auto [x, p] = rows[i];
      const auto [y, q] = rows[j];
      m[i * n + j] = t.c6[((static_cast<std::size_t>(x) * s + y) * 7 + p) * 7 + q];
      largest = std::max(largest, std::fabs(m[i * n + j]));
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (std::fabs(m[i * n + j] - m[j * n + i]) > 1e-12 * std::max(1.0, largest))
        throw std::runtime_error("the C6 reference tensor is not symmetric");
  std::vector<double> w, vec;
  jacobi_eigh(n, m, w, vec);
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return std::fabs(w[a]) > std::fabs(w[b]); });
  const int limit = max_rank <= 0 ? n : std::min(max_rank, n);
  int rank = limit;
  double error = 0.0;
  std::vector<double> approx(static_cast<std::size_t>(n) * n, 0.0);
  for (int r = 1; r <= limit; ++r) {
    const int e = order[r - 1];
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) approx[i * n + j] += vec[i * n + e] * w[e] * vec[j * n + e];
    error = 0.0;
    for (int i = 0; i < n * n; ++i)
      if (m[i] != 0.0) error = std::max(error, std::fabs(1.0 - approx[i] / m[i]));
    rank = r;
    if (error <= rank_tol) break;
  }
  out.rank = rank;
  out.rank_error = error;
  out.lam.resize(rank);
  out.v.assign(static_cast<std::size_t>(s) * 7 * rank, 0.0);
  for (int l = 0; l < rank; ++l) {
    const int e = order[l];
    out.lam[l] = w[e];
    for (int i = 0; i < n; ++i) {
      const auto [x, p] = rows[i];
      out.v[(static_cast<std::size_t>(x) * 7 + p) * rank + l] = vec[i * n + e];
    }
  }
  return out;
}

void fourier_d3_check_options(const FourierD3Options& o) {
  for (double v : {o.s6, o.s8, o.a1, o.a2})
    if (!std::isfinite(v)) throw std::invalid_argument("FourierD3 parameters must be finite");
  if (!(std::isfinite(o.cn_cutoff) && o.cn_cutoff > 0))
    throw std::invalid_argument("cn_cutoff must be finite and positive");
  const bool explicit_mesh = o.mesh[0] || o.mesh[1] || o.mesh[2];
  if (explicit_mesh && std::min({o.mesh[0], o.mesh[1], o.mesh[2]}) < 4)
    throw std::invalid_argument("mesh needs three dimensions of at least four points");
  if (o.mesh_spacing != 0.0) {
    if (explicit_mesh) throw std::invalid_argument("mesh_spacing is mutually exclusive with an explicit mesh");
    if (!(std::isfinite(o.mesh_spacing) && o.mesh_spacing > 0))
      throw std::invalid_argument("mesh_spacing must be finite and positive");
  }
  if (o.order < 4 || o.order > 12 || o.order % 2)
    throw std::invalid_argument("order must be an even integer from 4 to 12");
  if (!(std::isfinite(o.rank_tol) && o.rank_tol >= 0))
    throw std::invalid_argument("rank_tol must be finite and nonnegative");
}

namespace {

// The smallest even size of at least n with no prime factor above 5.
int fft_size(int n) {
  for (n += n % 2;; n += 2) {
    int rest = n;
    for (int p : {2, 3, 5})
      while (rest % p == 0) rest /= p;
    if (rest == 1) return n;
  }
}

double length(const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

constexpr double kSpacing = 0.8;     // Angstrom, of the default mesh (_MESH_SPACING in fourier_d3.py)
constexpr double kRunSpacing = 1.0;  // Angstrom: a run keeps its default mesh up to this spacing

}  // namespace

void FourierD3StartCell::set(const double* cell) {
  set_ = cell != nullptr;
  if (set_) std::copy(cell, cell + 9, cell_.begin());
}

std::array<int, 3> fourier_d3_mesh(const FourierD3Options& o, std::size_t n_atoms, const double* cell,
                                   const double* start_cell) {
  if (o.mesh[0] || o.mesh[1] || o.mesh[2]) return o.mesh;
  if (start_cell && !(o.mesh_spacing > 0)) {
    fourier_d3_mesh(o, n_atoms, cell);  // rejects a cell that is too long
    auto mesh = fourier_d3_mesh(o, n_atoms, start_cell);
    // From the two cells only, so the earlier evaluations of a run do not matter
    for (int a = 0; a < 3; ++a)
      while (length(cell + 3 * a) > kRunSpacing * mesh[a]) mesh[a] = fft_size(mesh[a] + mesh[a] / 4);
    return mesh;
  }
  // The paper's Table 1 is by atom count, for compact cells. A longer axis gets more points.
  const int table = n_atoms <= 200 ? 16 : n_atoms <= 2000 ? 32 : n_atoms <= 20000 ? 64 : 128;
  const double spacing = o.mesh_spacing > 0 ? o.mesh_spacing : kSpacing;
  std::array<int, 3> out{};
  for (int a = 0; a < 3; ++a) {
    const double points = std::ceil(length(cell + 3 * a) / spacing);
    if (!(points < 1 << 20)) throw std::invalid_argument("the FourierD3 mesh needs more than 2^20 points on an axis");
    out[a] = o.mesh_spacing > 0 ? std::max(4, static_cast<int>(points))
                                : fft_size(std::max(table, static_cast<int>(points)));
  }
  return out;
}

}  // namespace turbomace

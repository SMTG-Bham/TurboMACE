// Host (OpenMP, float64) FourierD3. The steps and the analytic derivatives:
//
//   theta_i = sum_j f(r_ij)                         coordination numbers (cell list, no stored edges)
//   C_li = sum_p softmax_p(-4 (theta_i - cn_p)^2) v_l,Z(p)          rank factors, dC/dtheta
//   g_X^l(m) = sum_{i: Z_i = X} C_li M(u_i - m)       B-spline spreading onto the mesh, channel X*R + l
//   F = FFT(g)                                       real-to-complex
//   E_rec = -1/(2 Omega) sum_m w_m sum_l lam_l sum_XY Kbar_XY(m) Re(F_X F_Y*)      Kbar = B phi^ (symmetrised in m)
//   pot = dE/dg = -1/Omega IFFT(lam Kbar F)          complex-to-real
//   dE/dC_li = sum_sites M pot + lam_l C_li phi0_Z,  dE/du_i from the spline derivatives
//   dE/dtheta_i = sum_l dC_li/dtheta dE/dC_li,       then the coordination pass in reverse
//   W = -E_rec I + 1/(2 Omega) sum_m w_m S(m) B phi^'(|k|) k k^T / |k| + sum_edges dE/dd d^T
//
// Positions are in Angstrom; the k-space part works in bohr and hartree, as the torch reference.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "fd3_fft.hpp"
#include "fd3_host_impl.hpp"
#include "fd3_math.hpp"
#include "turbomace/fourier_d3.hpp"

namespace turbomace {

using fd3::cplx;
using fd3::kBohr;
using fd3::kHartree;

namespace fd3 {

// ---------------------------------------------------------------------------------------------- shared setup
SystemTables make_tables(const std::vector<std::int32_t>& numbers, const FourierD3Options& o) {
  SystemTables t;
  std::vector<std::int32_t> unique(numbers.begin(), numbers.end());
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  for (auto z : unique)
    if (z < 1 || z > 118) throw std::invalid_argument("atomic numbers must be in [1, 118]");
  if (unique.empty()) unique.push_back(1);  // an empty system: tables of hydrogen, never used
  t.setup = fourier_d3_setup(unique, o.rank_tol, o.max_rank);
  t.species.resize(numbers.size());
  for (std::size_t i = 0; i < numbers.size(); ++i)
    t.species[i] = static_cast<int>(std::lower_bound(unique.begin(), unique.end(), numbers[i]) - unique.begin());
  const int s = t.setup.species;
  t.pairs.resize(static_cast<std::size_t>(s) * s);
  t.phi0.resize(s);
  double largest = 0.0;
  for (int x = 0; x < s; ++x) largest = std::max(largest, t.setup.rcov[x]);
  t.min_cutoff = 2.0 * largest * kBohr;
  for (int x = 0; x < s; ++x)
    for (int y = 0; y < s; ++y) {
      const double kappa = 3.0 * t.setup.r4r2[x] * t.setup.r4r2[y];
      const double radius = o.a1 * std::sqrt(kappa) + o.a2;
      if (!(radius > 0.0))  // the transform holds for positive radii only
        throw std::invalid_argument("FourierD3 needs positive damping radii, but a1 * sqrt(3 Q_X Q_Y) + a2 is " +
                                    std::to_string(radius) + " bohr for elements " + std::to_string(unique[x]) +
                                    " and " + std::to_string(unique[y]));
      PairConst& p = t.pairs[x * s + y];
      p.radius = radius;
      p.r6pow = std::pow(radius, -4.0);
      p.r8pow = std::pow(radius, -6.0);
      p.s6 = o.s6;
      p.s8k = o.s8 * kappa;
      if (x == y) t.phi0[x] = o.s6 / std::pow(radius, 6.0) + o.s8 * kappa / std::pow(radius, 8.0);
    }
  return t;
}

void set_decomposition(SystemTables& t, const std::vector<double>& lam, const std::vector<double>& v) {
  const std::size_t rank = lam.size();
  if (rank == 0 || v.size() != static_cast<std::size_t>(t.setup.species) * 7 * rank)
    throw std::invalid_argument("decomposition must have lam [rank] and v [species, 7, rank]");
  t.setup.lam = lam;
  t.setup.v = v;
  t.setup.rank = static_cast<int>(rank);
}

void check_cell(const double* cell, const bool* pbc, double* inv, double* det_out) {
  if (!(pbc[0] && pbc[1] && pbc[2]))
    throw std::invalid_argument("FourierD3 requires a fully periodic structure with a nonsingular cell "
                                "(it never falls back to real-space D3)");
  const double* c = cell;
  const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                     c[2] * (c[3] * c[7] - c[4] * c[6]);
  if (!(std::fabs(det) >= 1e-10) || !std::isfinite(det))
    throw std::invalid_argument("FourierD3 requires a fully periodic structure with a nonsingular cell "
                                "(it never falls back to real-space D3)");
  inv[0] = (c[4] * c[8] - c[5] * c[7]) / det;
  inv[1] = (c[2] * c[7] - c[1] * c[8]) / det;
  inv[2] = (c[1] * c[5] - c[2] * c[4]) / det;
  inv[3] = (c[5] * c[6] - c[3] * c[8]) / det;
  inv[4] = (c[0] * c[8] - c[2] * c[6]) / det;
  inv[5] = (c[2] * c[3] - c[0] * c[5]) / det;
  inv[6] = (c[3] * c[7] - c[4] * c[6]) / det;
  inv[7] = (c[1] * c[6] - c[0] * c[7]) / det;
  inv[8] = (c[0] * c[4] - c[1] * c[3]) / det;
  *det_out = det;
}

void check_cutoff(const SystemTables& t, double cn_cutoff) {
  if (cn_cutoff <= t.min_cutoff) {
    std::ostringstream msg;
    msg.precision(16);
    msg << "cn_cutoff=" << cn_cutoff << " Å must exceed the largest D3-scaled pair radius (" << t.min_cutoff
        << " Å) for smooth coordination numbers";
    throw std::invalid_argument(msg.str());
  }
}

BinLayout bin_layout(const double* inv, double cutoff, std::size_t n_atoms) {
  BinLayout b;
  double width[3];
  for (int a = 0; a < 3; ++a) {
    const double norm = std::sqrt(inv[a] * inv[a] + inv[3 + a] * inv[3 + a] + inv[6 + a] * inv[6 + a]);
    width[a] = 1.0 / norm;  // distance between the lattice planes normal to axis a
    b.nb[a] = std::max(1, static_cast<int>(std::floor(width[a] / cutoff)));
  }
  // at most about 4 atoms' worth of bins (sparse cells): coarser bins, larger search ranges
  const double cap = 4.0 * static_cast<double>(n_atoms) + 27.0;
  double total = double(b.nb[0]) * b.nb[1] * b.nb[2];
  if (total > cap) {
    const double f = std::cbrt(cap / total);
    for (int a = 0; a < 3; ++a) b.nb[a] = std::max(1, static_cast<int>(std::floor(b.nb[a] * f)));
  }
  for (int a = 0; a < 3; ++a)
    b.range[a] = std::max(1, static_cast<int>(std::ceil(cutoff * b.nb[a] / width[a])));
  return b;
}

std::array<std::vector<double>, 3> euler_moduli(const std::array<int, 3>& mesh, int order) {
  double at[kMaxOrder], dummy[kMaxOrder];
  spline_weights(0.0, order, at, dummy);  // M(k), k = 0..order-1
  std::array<std::vector<double>, 3> out;
  for (int a = 0; a < 3; ++a) {
    const int k = mesh[a];
    out[a].resize(k);
    for (int m = 0; m < k; ++m) {
      const double h = fftfreq(m, k);
      double re = 0.0, im = 0.0;
      for (int j = 0; j < order - 1; ++j) {
        const double angle = 2.0 * kPi * ((h / k) * j);
        re += std::cos(angle) * at[j + 1];
        im += std::sin(angle) * at[j + 1];
      }
      const double modulus = std::sqrt(re * re + im * im);
      out[a][m] = 1.0 / (modulus * modulus);
    }
  }
  return out;
}

}  // namespace fd3

// ================================================================================================ host context
struct HostFourierD3Context::Impl {
  FourierD3Options opt;
  std::vector<std::int32_t> numbers, indices;
  std::size_t n = 0;
  fd3::SystemTables tab;
  // mesh state
  std::array<int, 3> mesh{0, 0, 0};
  fd3::Fft3d fft;
  std::vector<double> grid;
  std::vector<cplx> spec;
  std::array<std::vector<double>, 3> bmod;
  // k-space tables of the current cell: Kbar [pair][point], and D1 for the virial
  double table_cell[9] = {};
  bool table_ok = false, dtable_ok = false;
  std::vector<double> kbar, dtab;
  // per atom
  std::vector<double> pos, frac_w, theta, coef, dcoef, eself, pmesh, dpos, gtheta, wvir;
  std::vector<long long> base;
  std::vector<double> sw, sdw;  // [n][3][order]
  std::vector<int> bin_of, bin_start, bin_list, image;
  std::vector<int> spread_order, block_start;
  FourierD3StartCell start_cell;
  // diagnostics
  std::map<std::string, double> info;
  int table_builds = 0;
};

HostFourierD3Context::HostFourierD3Context(std::vector<std::int32_t> numbers, FourierD3Options options,
                                           std::vector<std::int32_t> indices)
    : impl_(std::make_unique<Impl>()) {
  fourier_d3_check_options(options);
  auto& s = *impl_;
  s.opt = options;
  s.n = numbers.size();
  if (!indices.empty() && indices.size() != numbers.size())
    throw std::invalid_argument("indices must have one entry per atom");
  for (auto v : indices)
    if (v < 0) throw std::invalid_argument("indices must be nonnegative");
  s.tab = fd3::make_tables(numbers, options);
  s.numbers = std::move(numbers);
  s.indices = std::move(indices);
}

HostFourierD3Context::~HostFourierD3Context() = default;

std::size_t HostFourierD3Context::size() const noexcept { return impl_->n; }

std::int64_t HostFourierD3Context::max_index() const noexcept {
  if (impl_->n == 0) return -1;
  if (impl_->indices.empty()) return static_cast<std::int64_t>(impl_->n) - 1;
  return *std::max_element(impl_->indices.begin(), impl_->indices.end());
}

void HostFourierD3Context::set_decomposition(const std::vector<double>& lam, const std::vector<double>& v) {
  fd3::set_decomposition(impl_->tab, lam, v);
}

void HostFourierD3Context::set_start_cell(const double* cell) { impl_->start_cell.set(cell); }

std::map<std::string, double> HostFourierD3Context::info() const { return impl_->info; }

namespace {

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Ordered sums of per-item values in fixed chunks: the result does not depend on the thread count.
template <class F>
void chunked_sums(long long count, int width, F&& value, double* out) {
  constexpr long long kChunk = 4096;
  const long long chunks = (count + kChunk - 1) / kChunk;
  std::vector<double> partial(static_cast<std::size_t>(chunks) * width, 0.0);
#pragma omp parallel for schedule(static)
  for (long long c = 0; c < chunks; ++c) {
    double* p = partial.data() + c * width;
    for (long long i = c * kChunk; i < std::min(count, (c + 1) * kChunk); ++i) value(i, p);
  }
  for (int w = 0; w < width; ++w) out[w] = 0.0;
  for (long long c = 0; c < chunks; ++c)
    for (int w = 0; w < width; ++w) out[w] += partial[c * width + w];
}

}  // namespace

void HostFourierD3Context::compute(const double* positions, const double* cell, const bool* pbc, double* energy,
                                   double* forces, double* virial, double* node_energy, bool accumulate) {
  auto& s = *impl_;
  const auto t0 = Clock::now();
  double inv[9], det;
  fd3::check_cell(cell, pbc, inv, &det);
  fd3::check_cutoff(s.tab, s.opt.cn_cutoff);
  const long long n = static_cast<long long>(s.n);
  const int S = s.tab.setup.species, R = s.tab.setup.rank, order = s.opt.order;
  const double* lam = s.tab.setup.lam.data();
  const auto at = [&](long long i) -> long long { return s.indices.empty() ? i : s.indices[i]; };

  // ------------------------------------------------------------------------------------------- mesh
  const auto mesh = fourier_d3_mesh(s.opt, s.n, cell, s.start_cell.get());
  const int K0 = mesh[0], K1 = mesh[1], K2 = mesh[2], H = K2 / 2 + 1;
  const std::size_t M = std::size_t(K0) * K1 * K2, Mh = std::size_t(K0) * K1 * H;
  const int channels = S * R;
  if (mesh != s.mesh) {
    s.mesh = mesh;
    s.fft = fd3::Fft3d(K0, K1, K2);
    s.bmod = fd3::euler_moduli(mesh, order);
    s.table_ok = s.dtable_ok = false;
  }
  if (std::memcmp(s.table_cell, cell, sizeof(s.table_cell)) != 0) {
    std::memcpy(s.table_cell, cell, sizeof(s.table_cell));
    s.table_ok = s.dtable_ok = false;
  }
  s.grid.assign(M * channels, 0.0);
  s.spec.resize(Mh * channels);

  // ------------------------------------------------------------------------------------------- positions, bins
  s.pos.resize(3 * n);
  for (long long i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c) s.pos[3 * i + c] = positions[3 * at(i) + c];
  const double rcut_A = s.opt.cn_cutoff;
  const auto layout = fd3::bin_layout(inv, rcut_A, s.n);
  const int nb0 = layout.nb[0], nb1 = layout.nb[1], nb2 = layout.nb[2];
  const int nbins = nb0 * nb1 * nb2;
  s.bin_of.resize(n);
  s.image.resize(3 * n);
  s.frac_w.resize(3 * n);
  for (long long i = 0; i < n; ++i) {
    int b[3];
    for (int a = 0; a < 3; ++a) {
      const double* p = s.pos.data() + 3 * i;
      const double f = p[0] * inv[a] + p[1] * inv[3 + a] + p[2] * inv[6 + a];
      const double fl = std::floor(f);
      double w = f - fl;
      int img = static_cast<int>(fl);
      if (w >= 1.0) w = 0.0, ++img;
      s.image[3 * i + a] = img;
      s.frac_w[3 * i + a] = f;
      b[a] = std::min(layout.nb[a] - 1, static_cast<int>(w * layout.nb[a]));
    }
    s.bin_of[i] = (b[0] * nb1 + b[1]) * nb2 + b[2];
  }
  s.bin_start.assign(nbins + 1, 0);
  for (long long i = 0; i < n; ++i) ++s.bin_start[s.bin_of[i] + 1];
  for (int b = 0; b < nbins; ++b) s.bin_start[b + 1] += s.bin_start[b];
  s.bin_list.resize(n);
  {
    std::vector<int> fill(s.bin_start.begin(), s.bin_start.end() - 1);
    for (long long i = 0; i < n; ++i) s.bin_list[fill[s.bin_of[i]]++] = static_cast<int>(i);
  }
  const double rcut_b = rcut_A / kBohr, rc2 = rcut_A * rcut_A;
  const double* rcov = s.tab.setup.rcov.data();
  const int* species = s.tab.species.data();
  // visit every image j + T of atom i within the cutoff: f(j, d[3], r_A)
  auto neighbors = [&](long long i, auto&& f) {
    const int bi = s.bin_of[i];
    const int b0 = bi / (nb1 * nb2), b1 = (bi / nb2) % nb1, b2 = bi % nb2;
    const int* ni = s.image.data() + 3 * i;
    const double* pi = s.pos.data() + 3 * i;
    for (int o0 = -layout.range[0]; o0 <= layout.range[0]; ++o0) {
      const int q0 = b0 + o0, s0 = static_cast<int>(std::floor(double(q0) / nb0)), c0 = q0 - s0 * nb0;
      for (int o1 = -layout.range[1]; o1 <= layout.range[1]; ++o1) {
        const int q1 = b1 + o1, s1 = static_cast<int>(std::floor(double(q1) / nb1)), c1 = q1 - s1 * nb1;
        for (int o2 = -layout.range[2]; o2 <= layout.range[2]; ++o2) {
          const int q2 = b2 + o2, s2 = static_cast<int>(std::floor(double(q2) / nb2)), c2 = q2 - s2 * nb2;
          const int bin = (c0 * nb1 + c1) * nb2 + c2;
          for (int k = s.bin_start[bin]; k < s.bin_start[bin + 1]; ++k) {
            const int j = s.bin_list[k];
            const int* nj = s.image.data() + 3 * j;
            const int T0 = s0 - nj[0] + ni[0], T1 = s1 - nj[1] + ni[1], T2 = s2 - nj[2] + ni[2];
            if (j == i && T0 == 0 && T1 == 0 && T2 == 0) continue;
            const double* pj = s.pos.data() + 3 * j;
            double d[3];
            for (int c = 0; c < 3; ++c)
              d[c] = (pj[c] - pi[c]) + (T0 * cell[c] + T1 * cell[3 + c] + T2 * cell[6 + c]);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 < rc2 && r2 > 0.0) f(j, d, std::sqrt(r2));
          }
        }
      }
    }
  };

  // ------------------------------------------------------------------------------------------- coordination
  const auto t_cn0 = Clock::now();
  s.theta.assign(n, 0.0);
  long long edges = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : edges)
  for (long long i = 0; i < n; ++i) {
    double theta = 0.0;
    const int x = species[i];
    neighbors(i, [&](int j, const double*, double r) {
      double f, df;
      fd3::counting(r / kBohr, rcov[x] + rcov[species[j]], rcut_b, &f, &df);
      theta += f;
      ++edges;
    });
    s.theta[i] = theta;
  }
  const auto t_cn1 = Clock::now();

  // ------------------------------------------------------------------------------------------- rank factors
  s.coef.resize(n * R);
  s.dcoef.resize(n * R);
  s.eself.resize(n);
  {
    const double* cnref = s.tab.setup.ref_cn.data();
    const double* v = s.tab.setup.v.data();
    const std::int32_t* nref = s.tab.setup.nref.data();
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
      const int x = species[i];
      double logit[7], w[7], dl[7];
      double top = -std::numeric_limits<double>::infinity();
      for (int p = 0; p < nref[x]; ++p) {
        const double d = s.theta[i] - cnref[x * 7 + p];
        logit[p] = -4.0 * d * d;
        dl[p] = -8.0 * d;
        top = std::max(top, logit[p]);
      }
      double total = 0.0, mean = 0.0;
      for (int p = 0; p < nref[x]; ++p) total += (w[p] = std::exp(logit[p] - top));
      for (int p = 0; p < nref[x]; ++p) {
        w[p] /= total;
        mean += w[p] * dl[p];
      }
      double self = 0.0;
      for (int l = 0; l < R; ++l) {
        double c = 0.0, dc = 0.0;
        for (int p = 0; p < nref[x]; ++p) {
          const double vp = v[(x * 7 + p) * R + l];
          c += w[p] * vp;
          dc += w[p] * (dl[p] - mean) * vp;
        }
        s.coef[i * R + l] = c;
        s.dcoef[i * R + l] = dc;
        self += c * c * lam[l];
      }
      s.eself[i] = 0.5 * (self * s.tab.phi0[x]);
    }
  }

  // ------------------------------------------------------------------------------------------- spreading
  const auto t_sp0 = Clock::now();
  s.base.resize(3 * n);
  s.sw.resize(3 * n * order);
  s.sdw.resize(3 * n * order);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < n; ++i)
    for (int a = 0; a < 3; ++a) {
      const double u = s.frac_w[3 * i + a] * mesh[a];
      const double fl = std::floor(u);
      s.base[3 * i + a] = static_cast<long long>(fl);
      fd3::spline_weights(u - fl, order, s.sw.data() + (3 * i + a) * order, s.sdw.data() + (3 * i + a) * order);
    }
  // atoms bucketed by their top plane on axis 0; blocks of planes processed in two colours
  int blocks = K0 / order;
  if (blocks >= 2) blocks -= blocks % 2;
  else blocks = 1;
  s.block_start.assign(blocks + 1, 0);
  s.spread_order.resize(n);
  {
    std::vector<int> block_of(n);
    for (long long i = 0; i < n; ++i) {
      const long long top = fd3::positive_mod(s.base[3 * i], K0);
      block_of[i] = static_cast<int>(top * blocks / K0);
      ++s.block_start[block_of[i] + 1];
    }
    for (int b = 0; b < blocks; ++b) s.block_start[b + 1] += s.block_start[b];
    std::vector<int> fill(s.block_start.begin(), s.block_start.end() - 1);
    for (long long i = 0; i < n; ++i) s.spread_order[fill[block_of[i]]++] = static_cast<int>(i);
  }
  auto spread_block = [&](int b, int l) {
    for (int k = s.block_start[b]; k < s.block_start[b + 1]; ++k) {
      const int i = s.spread_order[k];
      const double c = s.coef[std::size_t(i) * R + l];
      double* g = s.grid.data() + std::size_t(species[i] * R + l) * M;
      const double* w0 = s.sw.data() + (3 * std::size_t(i)) * order;
      const double* w1 = w0 + order;
      const double* w2 = w1 + order;
      const long long* bs = s.base.data() + 3 * std::size_t(i);
      int i2s[fd3::kMaxOrder];
      for (int k2 = 0; k2 < order; ++k2) i2s[k2] = static_cast<int>(fd3::positive_mod(bs[2] - k2, K2));
      for (int k0 = 0; k0 < order; ++k0) {
        const std::size_t i0 = static_cast<std::size_t>(fd3::positive_mod(bs[0] - k0, K0));
        for (int k1 = 0; k1 < order; ++k1) {
          const std::size_t i1 = static_cast<std::size_t>(fd3::positive_mod(bs[1] - k1, K1));
          const double w01 = w0[k0] * w1[k1];
          double* row = g + (i0 * K1 + i1) * K2;
          for (int k2 = 0; k2 < order; ++k2) row[i2s[k2]] += (w01 * w2[k2]) * c;
        }
      }
    }
  };
  if (blocks == 1) {
#pragma omp parallel for schedule(static)
    for (int l = 0; l < R; ++l) spread_block(0, l);
  } else {
    for (int colour = 0; colour < 2; ++colour) {
      const int tasks = (blocks / 2) * R;
#pragma omp parallel for schedule(dynamic, 1)
      for (int t = 0; t < tasks; ++t) spread_block(2 * (t / R) + colour, t % R);
    }
  }
  const auto t_sp1 = Clock::now();

  // ------------------------------------------------------------------------------------------- FFT
  s.fft.forward(s.grid.data(), s.spec.data(), channels);
  const auto t_fft1 = Clock::now();

  // ------------------------------------------------------------------------------------------- k-space tables
  const double volume = std::fabs(det) / (kBohr * kBohr * kBohr);  // bohr^3
  double invb[9];
  for (int c = 0; c < 9; ++c) invb[c] = inv[c] * kBohr;
  const int npairs = S * (S + 1) / 2;
  auto tri = [S](int x, int y) { return x <= y ? x * S - x * (x - 1) / 2 + (y - x) : y * S - y * (y - 1) / 2 + (x - y); };
  // k vector (bohr^-1) of the signed frequencies h: k_a = 2 pi sum_j inv[a][j] h_j (rows of inv: inv[a*3 + j])
  auto kvec = [&](int h0, int h1, int h2, double* k) {
    for (int a = 0; a < 3; ++a) k[a] = 2.0 * fd3::kPi * (invb[a * 3 + 0] * h0 + invb[a * 3 + 1] * h1 + invb[a * 3 + 2] * h2);
  };
  auto norm3 = [](const double* k) { return std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]); };
  const bool need_virial = virial != nullptr;
  if (!s.table_ok || (need_virial && !s.dtable_ok)) {
    const bool with_d = need_virial;
    s.kbar.resize(std::size_t(npairs) * Mh);
    if (with_d) s.dtab.resize(std::size_t(npairs) * Mh);
#pragma omp parallel for schedule(static)
    for (int m0 = 0; m0 < K0; ++m0)
      for (int m1 = 0; m1 < K1; ++m1)
        for (int m2 = 0; m2 < H; ++m2) {
          const std::size_t idx = (std::size_t(m0) * K1 + m1) * H + m2;
          const int h0 = fd3::fftfreq(m0, K0), h1 = fd3::fftfreq(m1, K1), h2 = fd3::fftfreq(m2, K2);
          const int g0 = fd3::fftfreq((K0 - m0) % K0, K0), g1 = fd3::fftfreq((K1 - m1) % K1, K1),
                    g2 = fd3::fftfreq((K2 - m2) % K2, K2);
          const bool mirror = g0 == -h0 && g1 == -h1 && g2 == -h2;
          double k1[3], k2[3];
          kvec(h0, h1, h2, k1);
          const double n1 = norm3(k1);
          double n2 = n1;
          if (!mirror) {
            kvec(g0, g1, g2, k2);
            n2 = norm3(k2);
          }
          const double b = (s.bmod[0][m0] * s.bmod[1][m1]) * s.bmod[2][m2];
          for (int x = 0; x < S; ++x)
            for (int y = x; y < S; ++y) {
              const auto& pc = s.tab.pairs[x * S + y];
              double v1, d1, v2;
              fd3::pair_kernel(pc, n1, &v1, with_d ? &d1 : nullptr);
              if (mirror) {
                v2 = v1;
              } else {
                fd3::pair_kernel(pc, n2, &v2, nullptr);
              }
              const std::size_t at_pair = std::size_t(tri(x, y)) * Mh + idx;
              s.kbar[at_pair] = mirror ? v1 * b : 0.5 * (v1 + v2) * b;
              if (with_d) s.dtab[at_pair] = n1 < 1e-12 ? 0.0 : b * d1 / n1;
            }
        }
    s.table_ok = true;
    s.dtable_ok = with_d;
    ++s.table_builds;
  }
  const auto t_tab1 = Clock::now();

  // ------------------------------------------------------------------------------------------- k-space sums
  // per-plane partial sums (energy, virial xx yy zz yz xz xy): independent of the thread count
  std::vector<double> plane(std::size_t(K0) * 7, 0.0);
  const double scale = -1.0 / volume;
#pragma omp parallel for schedule(static)
  for (int m0 = 0; m0 < K0; ++m0) {
    double acc[7] = {0, 0, 0, 0, 0, 0, 0};
    cplx F[fd3::kMaxSpecies], G[fd3::kMaxSpecies];
    double dm2[fd3::kMaxSpecies * fd3::kMaxSpecies];
    for (int m1 = 0; m1 < K1; ++m1)
      for (int m2 = 0; m2 < H; ++m2) {
        const std::size_t idx = (std::size_t(m0) * K1 + m1) * H + m2;
        const double weight = (m2 == 0 || 2 * m2 == K2) ? 1.0 : 2.0;
        double e_point = 0.0, d1 = 0.0, d2 = 0.0;
        // the mirror image for the virial (Nyquist indices); only needed with the virial
        bool mirror = true;
        double k1[3] = {0, 0, 0}, k2[3] = {0, 0, 0}, n2 = 0.0;
        const int h0 = fd3::fftfreq(m0, K0), h1 = fd3::fftfreq(m1, K1), h2 = fd3::fftfreq(m2, K2);
        if (need_virial) {
          const int g0 = fd3::fftfreq((K0 - m0) % K0, K0), g1 = fd3::fftfreq((K1 - m1) % K1, K1),
                    g2 = fd3::fftfreq((K2 - m2) % K2, K2);
          mirror = g0 == -h0 && g1 == -h1 && g2 == -h2;
          kvec(h0, h1, h2, k1);
          if (!mirror) {
            kvec(g0, g1, g2, k2);
            n2 = norm3(k2);
            const double b = (s.bmod[0][m0] * s.bmod[1][m1]) * s.bmod[2][m2];
            for (int x = 0; x < S; ++x)
              for (int y = x; y < S; ++y) {
                double v, d;
                fd3::pair_kernel(s.tab.pairs[x * S + y], n2, &v, &d);
                dm2[x * S + y] = dm2[y * S + x] = n2 < 1e-12 ? 0.0 : b * d / n2;
              }
          }
        }
        for (int l = 0; l < R; ++l) {
          for (int x = 0; x < S; ++x) F[x] = s.spec[std::size_t(x * R + l) * Mh + idx];
          for (int x = 0; x < S; ++x) {
            cplx g = 0.0, dsum = 0.0, dsum2 = 0.0;
            for (int y = 0; y < S; ++y) {
              const std::size_t p = std::size_t(tri(x, y)) * Mh + idx;
              g += s.kbar[p] * F[y];
              if (need_virial) {
                dsum += s.dtab[p] * F[y];
                if (!mirror) dsum2 += dm2[x * S + y] * F[y];
              }
            }
            G[x] = lam[l] * g;
            e_point += (std::conj(F[x]) * G[x]).real();
            if (need_virial) {
              d1 += lam[l] * (std::conj(F[x]) * dsum).real();
              if (!mirror) d2 += lam[l] * (std::conj(F[x]) * dsum2).real();
            }
          }
          for (int x = 0; x < S; ++x) s.spec[std::size_t(x * R + l) * Mh + idx] = scale * G[x];
        }
        acc[0] += weight * e_point;
        if (need_virial) {
          const double f1 = mirror ? weight * d1 : 0.5 * weight * d1, f2 = 0.5 * weight * d2;
          const int ab[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
          for (int c = 0; c < 6; ++c) {
            acc[1 + c] += f1 * k1[ab[c][0]] * k1[ab[c][1]];
            if (!mirror) acc[1 + c] += f2 * k2[ab[c][0]] * k2[ab[c][1]];
          }
        }
      }
    for (int c = 0; c < 7; ++c) plane[std::size_t(m0) * 7 + c] = acc[c];
  }
  double ksum[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int m0 = 0; m0 < K0; ++m0)
    for (int c = 0; c < 7; ++c) ksum[c] += plane[std::size_t(m0) * 7 + c];
  const double e_rec = -0.5 / volume * ksum[0];
  const auto t_k1 = Clock::now();

  // ------------------------------------------------------------------------------------------- inverse FFT
  s.fft.backward(s.spec.data(), s.grid.data(), channels);  // grid = dE/dg (hartree)
  const auto t_ifft1 = Clock::now();

  // ------------------------------------------------------------------------------------------- gather
  s.pmesh.resize(n * R);
  s.dpos.assign(3 * n, 0.0);
  s.gtheta.resize(n);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < n; ++i) {
    const int x = species[i];
    const double* w0 = s.sw.data() + 3 * i * order;
    const double* w1 = w0 + order;
    const double* w2 = w1 + order;
    const double* d0 = s.sdw.data() + 3 * i * order;
    const double* d1 = d0 + order;
    const double* d2 = d1 + order;
    const long long* bs = s.base.data() + 3 * i;
    int i2s[fd3::kMaxOrder];
    for (int k2 = 0; k2 < order; ++k2) i2s[k2] = static_cast<int>(fd3::positive_mod(bs[2] - k2, K2));
    double du[3] = {0, 0, 0};
    double gt = 0.0;
    for (int l = 0; l < R; ++l) {
      const double* pot = s.grid.data() + std::size_t(x * R + l) * M;
      double p = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0;
      for (int k0 = 0; k0 < order; ++k0) {
        const std::size_t i0 = static_cast<std::size_t>(fd3::positive_mod(bs[0] - k0, K0));
        for (int k1 = 0; k1 < order; ++k1) {
          const std::size_t i1 = static_cast<std::size_t>(fd3::positive_mod(bs[1] - k1, K1));
          const double* row = pot + (i0 * K1 + i1) * K2;
          double r = 0.0, rd = 0.0;
          for (int k2 = 0; k2 < order; ++k2) {
            r += w2[k2] * row[i2s[k2]];
            rd += d2[k2] * row[i2s[k2]];
          }
          p += (w0[k0] * w1[k1]) * r;
          g0 += (d0[k0] * w1[k1]) * r;
          g1 += (w0[k0] * d1[k1]) * r;
          g2 += (w0[k0] * w1[k1]) * rd;
        }
      }
      const double c = s.coef[i * R + l];
      s.pmesh[i * R + l] = p;
      du[0] += c * g0;
      du[1] += c * g1;
      du[2] += c * g2;
      gt += s.dcoef[i * R + l] * (p + lam[l] * c * s.tab.phi0[x]);
    }
    s.gtheta[i] = gt;
    for (int c = 0; c < 3; ++c)  // u_a = K_a sum_c pos_c inv[c][a]
      s.dpos[3 * i + c] = du[0] * K0 * inv[c * 3 + 0] + du[1] * K1 * inv[c * 3 + 1] + du[2] * K2 * inv[c * 3 + 2];
  }
  const auto t_g1 = Clock::now();

  // ------------------------------------------------------------------------------------------- coordination backward
  s.wvir.assign(need_virial ? 6 * n : 0, 0.0);
#pragma omp parallel for schedule(dynamic, 64)
  for (long long i = 0; i < n; ++i) {
    const int x = species[i];
    const double gi = s.gtheta[i];
    double f[3] = {0, 0, 0}, w[6] = {0, 0, 0, 0, 0, 0};
    neighbors(i, [&](int j, const double* d, double r) {
      double v, dv;
      fd3::counting(r / kBohr, rcov[x] + rcov[species[j]], rcut_b, &v, &dv);
      if (dv == 0.0) return;
      const double dpr = dv / kBohr / r;  // d f / d d_c = dpr d_c
      const double both = (gi + s.gtheta[j]) * dpr;
      for (int c = 0; c < 3; ++c) f[c] -= both * d[c];
      if (need_virial) {
        const double own = gi * dpr;
        w[0] += own * d[0] * d[0];
        w[1] += own * d[1] * d[1];
        w[2] += own * d[2] * d[2];
        w[3] += own * d[1] * d[2];
        w[4] += own * d[0] * d[2];
        w[5] += own * d[0] * d[1];
      }
    });
    for (int c = 0; c < 3; ++c) s.dpos[3 * i + c] += f[c];
    if (need_virial)
      for (int c = 0; c < 6; ++c) s.wvir[6 * i + c] = w[c];
  }
  const auto t_cb1 = Clock::now();

  // ------------------------------------------------------------------------------------------- outputs
  double eself_sum;
  chunked_sums(n, 1, [&](long long i, double* p) { p[0] += s.eself[i]; }, &eself_sum);
  const double total = (eself_sum + e_rec) * kHartree;
  if (energy) *energy = accumulate ? *energy + total : total;
  if (forces)
    for (long long i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) {
        const double value = -s.dpos[3 * i + c] * kHartree;
        double& out = forces[3 * at(i) + c];
        out = accumulate ? out + value : value;
      }
  if (node_energy)
    for (long long i = 0; i < n; ++i) {
      double half = 0.0;
      for (int l = 0; l < R; ++l) half += s.coef[i * R + l] * s.pmesh[i * R + l];
      const double value = (s.eself[i] + 0.5 * half) * kHartree;
      double& out = node_energy[at(i)];
      out = accumulate ? out + value : value;
    }
  if (virial) {
    double wcn[6];
    chunked_sums(n, 6, [&](long long i, double* p) { for (int c = 0; c < 6; ++c) p[c] += s.wvir[6 * i + c]; }, wcn);
    const double rec = 0.5 / volume;
    double w[6];
    for (int c = 0; c < 6; ++c) w[c] = rec * ksum[1 + c] + wcn[c] - (c < 3 ? e_rec : 0.0);
    const int map[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};
    for (int c = 0; c < 9; ++c) {
      const double value = w[map[c]] * kHartree;
      virial[c] = accumulate ? virial[c] + value : value;
    }
  }
  const auto t_end = Clock::now();
  s.info = {{"mesh0", K0}, {"mesh1", K1}, {"mesh2", K2}, {"order", order}, {"rank", R},
            {"rank_error", s.tab.setup.rank_error}, {"species", S}, {"cn_edges", double(edges)},
            {"table_builds", s.table_builds},
            {"time_cn", seconds(t_cn0, t_cn1)}, {"time_spread", seconds(t_sp0, t_sp1)},
            {"time_fft", seconds(t_sp1, t_fft1) + seconds(t_k1, t_ifft1)}, {"time_table", seconds(t_fft1, t_tab1)},
            {"time_kspace", seconds(t_tab1, t_k1)}, {"time_gather", seconds(t_ifft1, t_g1)},
            {"time_cn_backward", seconds(t_g1, t_cb1)}, {"time_total", seconds(t0, t_end)}};
}

// ------------------------------------------------------------------------------------------------ testing hooks
void fourier_d3_testing_rfft3(const int* dims, const double* in, double* out) {
  fd3::Fft3d fft(dims[0], dims[1], dims[2]);
  fft.forward(in, reinterpret_cast<cplx*>(out), 1);
}

void fourier_d3_testing_irfft3(const int* dims, const double* in, double* out) {
  fd3::Fft3d fft(dims[0], dims[1], dims[2]);
  std::vector<cplx> copy(reinterpret_cast<const cplx*>(in),
                         reinterpret_cast<const cplx*>(in) + std::size_t(dims[0]) * dims[1] * (dims[2] / 2 + 1));
  fft.backward(copy.data(), out, 1);
}

}  // namespace turbomace

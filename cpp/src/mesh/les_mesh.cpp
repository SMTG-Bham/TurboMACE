// Opt-in particle-mesh path of the MACELES k-space sum (#544), host part: see les_mesh.hpp.

#include "les_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../fourier_d3/fd3_math.hpp"
#include "../polar_common.hpp"

namespace turbomace::lesmesh {

namespace {

using fft::cplx;
constexpr double kTwoPi = 2.0 * polar::kPi;

long long pmod(long long a, long long n) {
  const long long r = a % n;
  return r < 0 ? r + n : r;
}

// the value of an environment variable, or null when unset or empty
const char* env(const char* name) {
  const char* v = std::getenv(name);
  return v && *v ? v : nullptr;
}

}  // namespace

Options Options::from_env() {
  Options o;
  if (const char* v = env("TM_LES_MESH")) {
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || n < 0)
      throw std::invalid_argument(std::string("TM_LES_MESH must be 0 (the direct sum), 1 (the particle mesh for every "
                                              "periodic system) or a minimum atom count, got '") + v + "'");
    o.min_atoms = n;
  }
  if (const char* v = env("TM_LES_MESH_ORDER")) {
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < kMinOrder || n > kMaxOrder || n % 2)
      throw std::invalid_argument(std::string("TM_LES_MESH_ORDER must be an even B-spline order from ") +
                                  std::to_string(kMinOrder) + " to " + std::to_string(kMaxOrder) + ", got '" + v + "'");
    o.order = int(n);
  }
  if (const char* v = env("TM_LES_MESH_OVERSAMPLE")) {
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x >= 1.0 && x <= 16.0))
      throw std::invalid_argument(std::string("TM_LES_MESH_OVERSAMPLE must be a number from 1 to 16, got '") + v + "'");
    o.oversample = x;
  }
  return o;
}

int good_size(int n) {
  for (int m = std::max(n, 1);; ++m) {
    int r = m;
    for (int f : {2, 3, 5})
      while (r % f == 0) r /= f;
    if (r == 1) return m;
  }
}

std::array<int, 3> mesh_dims(const double* cell, const double* rc, double kc, double oversample) {
  std::array<int, 3> d{};
  for (int a = 0; a < 3; ++a) {
    const double x = polar::sphere_extent(cell, rc, a, kc);
    if (!(x < double(1 << 20)))
      throw std::runtime_error("lr_les mesh: the k-space sphere spans too many mesh points along a cell vector");
    const double want = std::ceil(oversample * double(2 * int64_t(std::floor(x)) + 1));
    if (!(want < double(1 << 20)))
      throw std::runtime_error("lr_les mesh: too many mesh points along a cell vector");
    d[size_t(a)] = good_size(std::max(int(want), 1));
  }
  return d;
}

std::vector<double> euler_moduli(int K, int order) {
  double at[kMaxOrder], dummy[kMaxOrder];
  fd3::spline_weights(0.0, order, at, dummy);  // M(k), k = 0..order-1
  std::vector<double> out(static_cast<size_t>(K));
  for (int m = 0; m < K; ++m) {
    const double h = fd3::fftfreq(m, K);
    double re = 0.0, im = 0.0;
    for (int j = 0; j < order - 1; ++j) {
      const double angle = kTwoPi * ((h / K) * j);
      re += std::cos(angle) * at[j + 1];
      im += std::sin(angle) * at[j + 1];
    }
    out[size_t(m)] = 1.0 / (re * re + im * im);
  }
  return out;
}

std::size_t HostSystem::bytes() const {
  std::size_t b = (table_.capacity() + grid_.capacity() + sw_.capacity() + sdw_.capacity()) * sizeof(double) +
                  spec_.capacity() * sizeof(cplx) + base_.capacity() * sizeof(int64_t) +
                  (order_atoms_.capacity() + block_start_.capacity()) * sizeof(int);
  for (const auto& v : bmod_) b += v.capacity() * sizeof(double);
  return b;
}

void HostSystem::release() {
  std::vector<double>().swap(grid_);
  std::vector<cplx>().swap(spec_);
  std::vector<double>().swap(sw_);
  std::vector<double>().swap(sdw_);
  std::vector<int64_t>().swap(base_);
  std::vector<int>().swap(order_atoms_);
  std::vector<int>().swap(block_start_);
}

void HostSystem::forward(int64_t n, const double* pos, const double* q, const double* cell, int64_t system,
                         double sigma, double C, double kc, const Options& o, double* phi, double* W) {
  double rc[9];
  const double det = polar::reciprocal_rows(cell, rc, system);
  const double vol = std::abs(det);
  const auto mesh = mesh_dims(cell, rc, kc, o.oversample);
  const int p = o.order;
  const int K0 = mesh[0], K1 = mesh[1], K2 = mesh[2], H = K2 / 2 + 1;
  const std::size_t M = std::size_t(K0) * K1 * K2, Mh = std::size_t(K0) * K1 * H;
  if (mesh != mesh_ || p != order_) {
    mesh_ = mesh;
    order_ = p;
    fft_ = fft::Fft3d(K0, K1, K2);
    for (int a = 0; a < 3; ++a) bmod_[size_t(a)] = euler_moduli(mesh[size_t(a)], p);
    table_ok_ = false;
  }
  for (int c = 0; c < 9; ++c) inv_[c] = rc[c] / kTwoPi;  // rows: d frac_a / d r = rc_a / (2 pi)
  const double key[12] = {cell[0], cell[1], cell[2], cell[3], cell[4], cell[5], cell[6], cell[7], cell[8],
                          sigma, C, kc};
  const double k2max = kc * kc * (1.0 + polar::kLesSphereTol);
  // k_m of mesh entry (m0, m1, m2): the signed frequencies h on the reciprocal rows, as polar::kvectors
  auto kvec = [&](int m0, int m1, int m2, double* kv) {
    const double h0 = fd3::fftfreq(m0, K0), h1 = fd3::fftfreq(m1, K1), h2 = fd3::fftfreq(m2, K2);
    for (int c = 0; c < 3; ++c) kv[c] = h0 * rc[c] + h1 * rc[3 + c] + h2 * rc[6 + c];
    return kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
  };
  if (!table_ok_ || std::memcmp(key, table_key_, sizeof key) != 0) {
    table_.assign(Mh, 0.0);
#pragma omp parallel for schedule(static)
    for (int m0 = 0; m0 < K0; ++m0)
      for (int m1 = 0; m1 < K1; ++m1)
        for (int m2 = 0; m2 < H; ++m2) {
          double kv[3];
          const double k2 = kvec(m0, m1, m2, kv);
          if (!(k2 <= k2max) || (m0 == 0 && m1 == 0 && m2 == 0)) continue;
          const double b = (bmod_[0][size_t(m0)] * bmod_[1][size_t(m1)]) * bmod_[2][size_t(m2)];
          table_[(std::size_t(m0) * K1 + m1) * H + m2] = 4 * polar::kPi * C * std::exp(-0.5 * sigma * sigma * k2) /
                                                         (k2 * vol) * b;
        }
    std::memcpy(table_key_, key, sizeof key);
    table_ok_ = true;
  }

  // ------------------------------------------------------------------------------------------ spline weights
  base_.resize(size_t(3 * n));
  sw_.resize(size_t(3 * n * p));
  sdw_.resize(size_t(3 * n * p));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i)
    for (int a = 0; a < 3; ++a) {
      const double* r = pos + 3 * i;
      const double* b = inv_ + 3 * a;
      const double u = (b[0] * r[0] + b[1] * r[1] + b[2] * r[2]) * mesh[size_t(a)];
      const double fl = std::floor(u);
      base_[size_t(3 * i + a)] = int64_t(fl);
      fd3::spline_weights(u - fl, p, sw_.data() + (3 * i + a) * p, sdw_.data() + (3 * i + a) * p);
    }

  // ------------------------------------------------------------------------------------------ spreading
  // atoms bucketed by their top plane on axis 0; blocks of at least p planes, processed in two colours, so that two
  // blocks of one colour never write the same plane: the sums do not depend on the thread count
  grid_.assign(M, 0.0);
  int blocks = K0 / p;
  if (blocks >= 2) blocks -= blocks % 2;
  else blocks = 1;
  block_start_.assign(size_t(blocks + 1), 0);
  order_atoms_.resize(size_t(n));
  {
    std::vector<int> block_of(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      const long long top = pmod(base_[size_t(3 * i)], K0);
      block_of[size_t(i)] = int(top * blocks / K0);
      ++block_start_[size_t(block_of[size_t(i)] + 1)];
    }
    for (int b = 0; b < blocks; ++b) block_start_[size_t(b + 1)] += block_start_[size_t(b)];
    std::vector<int> fill(block_start_.begin(), block_start_.end() - 1);
    for (int64_t i = 0; i < n; ++i) order_atoms_[size_t(fill[size_t(block_of[size_t(i)])]++)] = int(i);
  }
  auto spread_block = [&](int b) {
    for (int t = block_start_[size_t(b)]; t < block_start_[size_t(b + 1)]; ++t) {
      const int i = order_atoms_[size_t(t)];
      const double c = q[i];
      const double* w0 = sw_.data() + 3 * std::size_t(i) * p;
      const double* w1 = w0 + p;
      const double* w2 = w1 + p;
      const int64_t* bs = base_.data() + 3 * std::size_t(i);
      int i2s[kMaxOrder];
      for (int k2 = 0; k2 < p; ++k2) i2s[k2] = int(pmod(bs[2] - k2, K2));
      for (int k0 = 0; k0 < p; ++k0) {
        const std::size_t i0 = std::size_t(pmod(bs[0] - k0, K0));
        for (int k1 = 0; k1 < p; ++k1) {
          const std::size_t i1 = std::size_t(pmod(bs[1] - k1, K1));
          const double w01 = (w0[k0] * w1[k1]) * c;
          double* row = grid_.data() + (i0 * K1 + i1) * K2;
          for (int k2 = 0; k2 < p; ++k2) row[i2s[k2]] += w01 * w2[k2];
        }
      }
    }
  };
  if (blocks == 1) {
    spread_block(0);
  } else {
    for (int colour = 0; colour < 2; ++colour) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int t = 0; t < blocks / 2; ++t) spread_block(2 * t + colour);
    }
  }

  // ------------------------------------------------------------------------------------------ k-space
  spec_.resize(Mh);
  fft_.forward(grid_.data(), spec_.data(), 1);
  // per-plane partial sums (energy, strain xx yy zz yz xz xy), added in plane order
  std::vector<double> plane(std::size_t(K0) * 7, 0.0);
  const double s2 = sigma * sigma;
#pragma omp parallel for schedule(static)
  for (int m0 = 0; m0 < K0; ++m0) {
    double acc[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int m1 = 0; m1 < K1; ++m1)
      for (int m2 = 0; m2 < H; ++m2) {
        const std::size_t idx = (std::size_t(m0) * K1 + m1) * H + m2;
        const double t = table_[idx];
        if (t == 0.0) {
          spec_[idx] = 0.0;
          continue;
        }
        const cplx f = spec_[idx];
        const double em = (m2 == 0 ? 0.5 : 1.0) * t * std::norm(f);  // both m and -m when m2 > 0
        double kv[3];
        const double k2 = kvec(m0, m1, m2, kv);
        const double c = em * (-s2 - 2.0 / k2);
        acc[0] += em;
        acc[1] -= c * kv[0] * kv[0];
        acc[2] -= c * kv[1] * kv[1];
        acc[3] -= c * kv[2] * kv[2];
        acc[4] -= c * kv[1] * kv[2];
        acc[5] -= c * kv[0] * kv[2];
        acc[6] -= c * kv[0] * kv[1];
        spec_[idx] = t * f;
      }
    for (int c = 0; c < 7; ++c) plane[std::size_t(m0) * 7 + c] = acc[c];
  }
  double sum[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int m0 = 0; m0 < K0; ++m0)
    for (int c = 0; c < 7; ++c) sum[c] += plane[std::size_t(m0) * 7 + c];
  const int map[9] = {1, 6, 5, 6, 2, 4, 5, 4, 3};
  for (int c = 0; c < 9; ++c) W[c] = sum[map[c]] - (c % 4 == 0 ? sum[0] : 0.0);
  fft_.backward(spec_.data(), grid_.data(), 1);  // grid = Psi

  // ------------------------------------------------------------------------------------------ gather
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const double* w0 = sw_.data() + 3 * std::size_t(i) * p;
    const double* w1 = w0 + p;
    const double* w2 = w1 + p;
    const int64_t* bs = base_.data() + 3 * std::size_t(i);
    int i2s[kMaxOrder];
    for (int k2 = 0; k2 < p; ++k2) i2s[k2] = int(pmod(bs[2] - k2, K2));
    double v = 0.0;
    for (int k0 = 0; k0 < p; ++k0) {
      const std::size_t i0 = std::size_t(pmod(bs[0] - k0, K0));
      for (int k1 = 0; k1 < p; ++k1) {
        const std::size_t i1 = std::size_t(pmod(bs[1] - k1, K1));
        const double* row = grid_.data() + (i0 * K1 + i1) * K2;
        double r = 0.0;
        for (int k2 = 0; k2 < p; ++k2) r += w2[k2] * row[i2s[k2]];
        v += (w0[k0] * w1[k1]) * r;
      }
    }
    phi[i] = v;
  }
}

void HostSystem::backward(int64_t n, const double* q, double* g) const {
  const int p = order_;
  const int K0 = mesh_[0], K1 = mesh_[1], K2 = mesh_[2];
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const double* w0 = sw_.data() + 3 * std::size_t(i) * p;
    const double* w1 = w0 + p;
    const double* w2 = w1 + p;
    const double* d0 = sdw_.data() + 3 * std::size_t(i) * p;
    const double* d1 = d0 + p;
    const double* d2 = d1 + p;
    const int64_t* bs = base_.data() + 3 * std::size_t(i);
    int i2s[kMaxOrder];
    for (int k2 = 0; k2 < p; ++k2) i2s[k2] = int(pmod(bs[2] - k2, K2));
    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (int k0 = 0; k0 < p; ++k0) {
      const std::size_t i0 = std::size_t(pmod(bs[0] - k0, K0));
      for (int k1 = 0; k1 < p; ++k1) {
        const std::size_t i1 = std::size_t(pmod(bs[1] - k1, K1));
        const double* row = grid_.data() + (i0 * K1 + i1) * K2;
        double r = 0.0, rd = 0.0;
        for (int k2 = 0; k2 < p; ++k2) {
          r += w2[k2] * row[i2s[k2]];
          rd += d2[k2] * row[i2s[k2]];
        }
        g0 += (d0[k0] * w1[k1]) * r;
        g1 += (w0[k0] * d1[k1]) * r;
        g2 += (w0[k0] * w1[k1]) * rd;
      }
    }
    // u_a = K_a (inv_a . r): dE/dr_c = q sum_a dE/du_a K_a inv_a[c]
    const double du[3] = {g0 * K0, g1 * K1, g2 * K2};
    for (int c = 0; c < 3; ++c)
      g[3 * i + c] += q[i] * (du[0] * inv_[c] + du[1] * inv_[3 + c] + du[2] * inv_[6 + c]);
  }
}

}  // namespace turbomace::lesmesh

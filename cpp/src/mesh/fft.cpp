// Mixed-radix FFT of the host mesh codes (FourierD3 #551, MACELES mesh #544); see fft.hpp.

#include "fft.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace turbomace::fft {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

cplx unit(long long numerator, long long denominator) {  // exp(-2 pi i numerator / denominator)
  const double angle = -kTwoPi * static_cast<double>(numerator % denominator) / static_cast<double>(denominator);
  return {std::cos(angle), std::sin(angle)};
}

inline cplx twiddle(const cplx& w, int sign) { return sign < 0 ? w : std::conj(w); }

}  // namespace

Fft1d::Fft1d(int n) : n_(n) {
  if (n < 1) throw std::invalid_argument("FFT length must be positive");
  std::vector<int> radices;
  int rest = n;
  while (rest % 4 == 0) radices.push_back(4), rest /= 4;
  for (int p : {2, 3, 5}) while (rest % p == 0) radices.push_back(p), rest /= p;
  for (int p = 7; rest > 1; p += 2)
    while (rest % p == 0) radices.push_back(p), rest /= p;
  int ns = 1;
  for (int p : radices) {
    Pass pass{p, ns, twiddles_.size(), roots_.size()};
    for (int k = 0; k < ns; ++k)
      for (int r = 0; r < p; ++r) twiddles_.push_back(unit(static_cast<long long>(r) * k, static_cast<long long>(ns) * p));
    if (p != 2 && p != 3 && p != 4)
      for (int q = 0; q < p; ++q) roots_.push_back(unit(q, p));
    passes_.push_back(pass);
    ns *= p;
  }
}

void Fft1d::run(cplx* data, cplx* work, int sign) const {
  if (passes_.empty()) return;
  const int n = n_;
  cplx* in = data;
  cplx* out = work;
  cplx v[64];
  std::vector<cplx> big;
  for (const Pass& pass : passes_) {
    const int p = pass.radix, ns = pass.ns, m = n / p;
    const cplx* tw = twiddles_.data() + pass.twiddle;
    cplx* vv = v;
    if (p > 64) {
      big.resize(2 * p);
      vv = big.data();
    }
    for (int j = 0; j < m; ++j) {
      const int k = j % ns;
      vv[0] = in[j];
      for (int r = 1; r < p; ++r) vv[r] = in[j + r * m] * twiddle(tw[k * p + r], sign);
      const int base = (j / ns) * ns * p + k;
      if (p == 2) {
        out[base] = vv[0] + vv[1];
        out[base + ns] = vv[0] - vv[1];
      } else if (p == 4) {
        const cplx t0 = vv[0] + vv[2], t1 = vv[0] - vv[2], t2 = vv[1] + vv[3];
        const cplx d = vv[1] - vv[3];
        const cplx t3 = sign < 0 ? cplx(d.imag(), -d.real()) : cplx(-d.imag(), d.real());  // d * (sign i)
        out[base] = t0 + t2;
        out[base + ns] = t1 + t3;
        out[base + 2 * ns] = t0 - t2;
        out[base + 3 * ns] = t1 - t3;
      } else if (p == 3) {
        constexpr double c = 0.86602540378443864676372317075294;  // sqrt(3) / 2
        const cplx t = vv[1] + vv[2];
        const cplx d = (vv[1] - vv[2]) * c;
        const cplx u = sign < 0 ? cplx(d.imag(), -d.real()) : cplx(-d.imag(), d.real());
        const cplx h = vv[0] - 0.5 * t;
        out[base] = vv[0] + t;
        out[base + ns] = h + u;
        out[base + 2 * ns] = h - u;
      } else {
        const cplx* root = roots_.data() + pass.roots;
        for (int q = 0; q < p; ++q) {
          cplx sum = vv[0];
          for (int r = 1; r < p; ++r) sum += vv[r] * twiddle(root[(static_cast<long long>(q) * r) % p], sign);
          out[base + q * ns] = sum;
        }
      }
    }
    std::swap(in, out);
  }
  if (in != data) std::copy(in, in + n, data);
}

Fft3d::Fft3d(int n0, int n1, int n2) : n_{n0, n1, n2}, axis_{Fft1d(n0), Fft1d(n1), Fft1d(n2)} {}

namespace {

// Complex transforms along strided lines: `bases` blocks, each with `cols` contiguous columns; line element t of a
// column is at base + t * stride + col.
void strided_lines(cplx* data, std::size_t bases, std::size_t base_step, int len, std::size_t stride,
                   std::size_t cols, const Fft1d& fft, int sign) {
  constexpr std::size_t kBlock = 8;
  const std::size_t blocks = (cols + kBlock - 1) / kBlock;
  const long long tasks = static_cast<long long>(bases * blocks);
#pragma omp parallel
  {
    std::vector<cplx> lines(kBlock * len), work(len);
#pragma omp for schedule(static)
    for (long long task = 0; task < tasks; ++task) {
      cplx* base = data + (task / blocks) * base_step;
      const std::size_t c0 = (task % blocks) * kBlock, nc = std::min(kBlock, cols - c0);
      for (int t = 0; t < len; ++t)
        for (std::size_t c = 0; c < nc; ++c) lines[c * len + t] = base[t * stride + c0 + c];
      for (std::size_t c = 0; c < nc; ++c) fft.run(lines.data() + c * len, work.data(), sign);
      for (int t = 0; t < len; ++t)
        for (std::size_t c = 0; c < nc; ++c) base[t * stride + c0 + c] = lines[c * len + t];
    }
  }
}

}  // namespace

void Fft3d::forward(const double* real, cplx* spectrum, int channels) const {
  const int n0 = n_[0], n1 = n_[1], n2 = n_[2], h = half();
  const long long lines = static_cast<long long>(channels) * n0 * n1;
  const long long pairs = (lines + 1) / 2;
#pragma omp parallel
  {
    std::vector<cplx> z(n2), work(n2);
#pragma omp for schedule(static)
    for (long long q = 0; q < pairs; ++q) {
      const long long la = 2 * q, lb = 2 * q + 1;
      const double* a = real + la * n2;
      const double* b = lb < lines ? real + lb * n2 : nullptr;
      for (int m = 0; m < n2; ++m) z[m] = cplx(a[m], b ? b[m] : 0.0);
      axis_[2].run(z.data(), work.data(), -1);
      cplx* A = spectrum + la * h;
      cplx* B = b ? spectrum + lb * h : nullptr;
      for (int k = 0; k < h; ++k) {
        const cplx zk = z[k], zc = std::conj(z[(n2 - k) % n2]);
        A[k] = 0.5 * (zk + zc);
        if (B) {
          const cplx d = 0.5 * (zk - zc);
          B[k] = cplx(d.imag(), -d.real());  // d / i
        }
      }
    }
  }
  strided_lines(spectrum, static_cast<std::size_t>(channels) * n0, static_cast<std::size_t>(n1) * h, n1, h, h,
                axis_[1], -1);
  strided_lines(spectrum, channels, static_cast<std::size_t>(n0) * n1 * h, n0, static_cast<std::size_t>(n1) * h,
                static_cast<std::size_t>(n1) * h, axis_[0], -1);
}

void Fft3d::backward(cplx* spectrum, double* real, int channels) const {
  const int n0 = n_[0], n1 = n_[1], n2 = n_[2], h = half();
  strided_lines(spectrum, channels, static_cast<std::size_t>(n0) * n1 * h, n0, static_cast<std::size_t>(n1) * h,
                static_cast<std::size_t>(n1) * h, axis_[0], +1);
  strided_lines(spectrum, static_cast<std::size_t>(channels) * n0, static_cast<std::size_t>(n1) * h, n1, h, h,
                axis_[1], +1);
  const long long lines = static_cast<long long>(channels) * n0 * n1;
  const long long pairs = (lines + 1) / 2;
#pragma omp parallel
  {
    std::vector<cplx> z(n2), work(n2);
#pragma omp for schedule(static)
    for (long long q = 0; q < pairs; ++q) {
      const long long la = 2 * q, lb = 2 * q + 1;
      const bool has_b = lb < lines;
      const cplx* A = spectrum + la * h;
      const cplx* B = has_b ? spectrum + lb * h : nullptr;
      auto value = [&](const cplx* X, int k) -> cplx {  // the Hermitian line, imaginary parts of real points dropped
        if (!X) return {};
        if (k < h) {
          if (k == 0 || 2 * k == n2) return {X[k].real(), 0.0};
          return X[k];
        }
        return std::conj(X[n2 - k]);
      };
      for (int k = 0; k < n2; ++k) {
        const cplx a = value(A, k), b = value(B, k);
        z[k] = cplx(a.real() - b.imag(), a.imag() + b.real());  // a + i b
      }
      axis_[2].run(z.data(), work.data(), +1);
      double* ra = real + la * n2;
      for (int m = 0; m < n2; ++m) ra[m] = z[m].real();
      if (has_b) {
        double* rb = real + lb * n2;
        for (int m = 0; m < n2; ++m) rb[m] = z[m].imag();
      }
    }
  }
}

}  // namespace turbomace::fft

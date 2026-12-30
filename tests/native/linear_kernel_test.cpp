// The packed-weight kernel of the CPU linear layers (lin::gemm in cpp/src/cpu/linear_kernel.hpp) against a
// plain reference in long double, for every row tail of the register tile, panel widths with a partial last panel,
// zero to three sources (one packed from a transposed matrix, as the backward pass packs), with and without bias and
// accumulation; and the bit identity of the same rows computed in other splits (the claim that makes the linear
// layers independent of the thread count). Rows and columns outside the call must stay untouched.
// tests/backends/cpu/test_cpu_linear_tasks.py compiles it per precision (-DTM_CPU_F32) and with the flags of each
// ISA build.
#include "linear_kernel.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace turbomace {
TM_PREC_BEGIN

// k0 > 0: the first source has k0 inputs (weights above lin::kWideBytes take the wide row blocks)
static int check(int64_t m, int64_t n, int ns, bool with_bias, bool acc, std::mt19937& rng, int64_t k0 = 0) {
  const int64_t Ks[3] = {k0 > 0 ? k0 : 37, 128, 1};
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  auto fill = [&](std::vector<real>& v) {
    for (auto& a : v) a = real(uni(rng));
  };
  const int64_t rows = m + 3, ldc = n + 3;  // rows past m and columns past n must not be written
  std::vector<std::vector<real>> A(static_cast<size_t>(ns)), B(static_cast<size_t>(ns));
  std::vector<lin::Packed> P(static_cast<size_t>(ns));
  std::vector<lin::Src> src(static_cast<size_t>(ns));
  for (int q = 0; q < ns; ++q) {
    const int64_t K = Ks[q], lda = K + 2;
    A[size_t(q)].resize(size_t(rows * lda));
    B[size_t(q)].resize(size_t(K * n));  // B[k][j]
    fill(A[size_t(q)]);
    fill(B[size_t(q)]);
    if (q == 1) {  // packed from the transpose, as the backward pass packs W^T
      std::vector<real> T(size_t(K * n));
      for (int64_t k = 0; k < K; ++k)
        for (int64_t j = 0; j < n; ++j) T[size_t(j * K + k)] = B[size_t(q)][size_t(k * n + j)];
      lin::pack_panels(T.data(), K, n, 1, K, P[size_t(q)]);
    } else {
      lin::pack_panels(B[size_t(q)].data(), K, n, n, 1, P[size_t(q)]);
    }
    src[size_t(q)] = {A[size_t(q)].data(), lda, P[size_t(q)].data(), K};
  }
  std::vector<real> bias(static_cast<size_t>(n));
  fill(bias);
  lin::Packed bpk;
  lin::pack_bias(bias.data(), n, bpk);
  std::vector<real> C0(static_cast<size_t>(rows * ldc));
  fill(C0);
  std::vector<real> C = C0;
  const real* bp = with_bias ? bpk.data() : nullptr;
  lin::gemm(src.data(), ns, m, n, bp, C.data(), ldc, acc);

  const long double tol = sizeof(real) == 4 ? 2e-5L : 1e-13L;
  int bad = 0;
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t j = 0; j < ldc; ++j) {
      const size_t i = size_t(r * ldc + j);
      if (r >= m || j >= n) {
        if (std::memcmp(&C[i], &C0[i], sizeof(real))) ++bad;
        continue;
      }
      long double ref = acc ? (long double)C0[i] : 0.0L, scale = std::fabs(ref);
      if (with_bias) ref += bias[size_t(j)], scale += std::fabs((long double)bias[size_t(j)]);
      for (int q = 0; q < ns; ++q)
        for (int64_t k = 0; k < Ks[q]; ++k) {
          const long double t = (long double)A[size_t(q)][size_t(r * (Ks[q] + 2) + k)] *
                                (long double)B[size_t(q)][size_t(k * n + j)];
          ref += t;
          scale += std::fabs(t);
        }
      if (std::fabs((long double)C[i] - ref) > tol * (scale + 1)) ++bad;
    }
  // the same rows in other splits: one row per call, and two calls cut at every row
  auto split = [&](const std::vector<int64_t>& cuts) {
    std::vector<real> D = C0;
    for (size_t c = 0; c + 1 < cuts.size(); ++c) {
      std::vector<lin::Src> s = src;
      for (auto& x : s) x.A += cuts[c] * x.lda;
      lin::gemm(s.data(), ns, cuts[c + 1] - cuts[c], n, bp, D.data() + cuts[c] * ldc, ldc, acc);
    }
    return std::memcmp(D.data(), C.data(), D.size() * sizeof(real)) != 0;
  };
  std::vector<int64_t> each;
  for (int64_t r = 0; r <= m; ++r) each.push_back(r);
  if (split(each)) ++bad;
  for (int64_t c = 1; c < m; ++c)
    if ((k0 == 0 || c % 7 == 1) && split({0, c, m})) ++bad;
  if (bad)
    std::printf("m %lld, n %lld, %d sources, bias %d, acc %d: %d wrong values\n", (long long)m, (long long)n, ns,
                int(with_bias), int(acc), bad);
  return bad;
}

static int run() {
  std::mt19937 rng(302);
  int bad = 0, shapes = 0;
  std::vector<int64_t> ms;
  for (int64_t r = 1; r <= 2 * lin::kMR + 1; ++r) ms.push_back(r);
  ms.push_back(4 * lin::kMR + 5);  // across a row block (kMC)
  ms.push_back(50);
  for (int64_t m : ms)
    for (int64_t n : {int64_t(1), int64_t(3), int64_t(lin::kW), int64_t(lin::kPW - 1), int64_t(lin::kPW),
                      int64_t(lin::kPW + 1), int64_t(lin::kPW * 3 / 2 - 1), int64_t(lin::kPW * 3 / 2),
                      int64_t(lin::kPW * 3 / 2 + 1), int64_t(2 * lin::kPW + 3), int64_t(128)})
      for (int ns = 0; ns <= 3; ++ns)
        for (int bf = 0; bf < 4; ++bf) {
          ++shapes;
          bad += check(m, n, ns, bf & 1, bf & 2, rng);
        }
  // weights above kWideBytes (1280 x 131 in fp64, 1280 x 259 in fp32; as the edge MLP's 256 x 1280 layer and its
  // transpose): blocks of kMCWide rows, the same sums
  for (int64_t m : {int64_t(7), lin::kMCWide + 5})
    for (int ns = 1; ns <= 2; ++ns)
      for (int bf = 0; bf < 4; ++bf) {
        ++shapes;
        bad += check(m, int64_t(1024 / sizeof(real)) + 3, ns, bf & 1, bf & 2, rng, 1280);
      }
  std::printf("%d shapes, %d failures (%d-byte reals, %d lanes, %d x %d-vector tile)\n", shapes, bad,
              int(sizeof(real)), lin::kW, lin::kMR, lin::kNV);
  return bad ? 1 : 0;
}

TM_PREC_END
}  // namespace turbomace

int main() {
#ifdef TM_CPU_F32
  return turbomace::f32::run();
#else
  return turbomace::run();
#endif
}

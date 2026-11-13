// #289: the conv fused sender pass forms the reverse edge's T from the edge's T by parity. This checks the identity
// it relies on, bit for bit, as the engine forms its harmonics: unit = v * (1 / sqrt(|v|^2)) in float64, Y from
// sph::eval in the feature type; for the reverse edge v is exactly negated. Expected: Y_rev[k] = -Y[k] for odd l and
// Y[k] for even l (zeros may differ in sign only), and a CG-weighted sum t = sum c * Y (pair_T's loop) gives
// t_rev = 0 - t exactly (a zero may differ in sign). Compiled per ISA by tests/backends/test_kernel_conv_fuse.py.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "turbomace/math/sph_harm_gen.hpp"

namespace {

template <class T>
bool same_bits(T a, T b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// pair_T's sum: starts at +0 and adds in index order (not inlined, so the two calls compile the same way)
template <class T>
__attribute__((noinline)) T pair_sum(const T* c, const T* Y, int k0, int n) {
  T t = 0;
  for (int k = 0; k < n; ++k) t += c[k] * Y[k0 + k];
  return t;
}

template <class T>
int check(const double v[3], std::mt19937_64& rng) {
  constexpr int L = turbomace::sph::kMaxL;
  constexpr int nY = (L + 1) * (L + 1);
  double u[2][3];
  for (int s = 0; s < 2; ++s) {
    double w[3];
    for (int k = 0; k < 3; ++k) w[k] = s ? -v[k] : v[k];
    const double r2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double inv = 1.0 / std::sqrt(r2);
    for (int k = 0; k < 3; ++k) u[s][k] = w[k] * inv;
  }
  T Y[nY], Yr[nY];
  turbomace::sph::eval<T>(L, T(u[0][0]), T(u[0][1]), T(u[0][2]), Y);
  turbomace::sph::eval<T>(L, T(u[1][0]), T(u[1][1]), T(u[1][2]), Yr);
  int fail = 0;
  std::uniform_real_distribution<double> cd(-2.0, 2.0);
  for (int l = 0; l <= L; ++l) {
    for (int k = l * l; k < (l + 1) * (l + 1); ++k) {
      const T want = l % 2 ? T(-Y[k]) : Y[k];
      const bool ok = same_bits(Yr[k], want) || (Yr[k] == T(0) && Y[k] == T(0));
      if (!ok) {
        if (fail < 5) std::printf("Y l=%d k=%d: %.17g vs %.17g\n", l, k, double(Yr[k]), double(Y[k]));
        ++fail;
      }
    }
    // CG-like sums over the l block (every length from 1 to 2l + 1), some coefficients exactly cancelling
    T c[2 * L + 1];
    for (int n = 1; n <= 2 * l + 1; ++n) {
      for (int k = 0; k < n; ++k) c[k] = T(cd(rng));
      const T t = pair_sum(c, Y, l * l, n), tr = pair_sum(c, Yr, l * l, n);
      const T want = l % 2 ? T(T(0) - t) : t;
      // a zero sum may come out as -0 on one side with FMA contraction (v3/v4, seen at l = 5): equal values, and a
      // zero T adds nothing to the sender's gradient, so only the sign of an exactly zero sum can follow it
      if (!same_bits(tr, want) && !(tr == T(0) && want == T(0))) {
        if (fail < 5) std::printf("T l=%d n=%d: %.17g vs %.17g\n", l, n, double(tr), double(t));
        ++fail;
      }
    }
  }
  return fail;
}

}  // namespace

int main() {
  std::mt19937_64 rng(289);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(-6.0, 6.0);
  int fail = 0, cases = 0;
  auto run = [&](const double v[3]) {
    fail += check<double>(v, rng) + check<float>(v, rng);
    ++cases;
  };
  for (int i = 0; i < 200000; ++i) {  // random directions and lengths, as edge vectors
    const double v[3] = {ud(rng), ud(rng), ud(rng)};
    if (v[0] == 0 && v[1] == 0 && v[2] == 0) continue;
    run(v);
  }
  for (int i = 0; i < 20000; ++i) {  // zero and tiny components (axis-aligned bonds, near-degenerate products)
    double v[3] = {nd(rng), nd(rng), nd(rng)};
    for (int k = 0; k < 3; ++k) {
      const int m = int(rng() % 4);
      if (m == 0) v[k] = 0.0;
      if (m == 1) v[k] *= 1e-12;
    }
    if (v[0] == 0 && v[1] == 0 && v[2] == 0) continue;
    run(v);
  }
  std::printf("%d directions, %d failures\n", cases, fail);
  return fail ? 1 : 0;
}

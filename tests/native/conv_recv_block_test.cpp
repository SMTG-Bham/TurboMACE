// Every shape of the instruction-level conv receiver kernel (recv_block in cpp/src/cpu/conv_host.hpp)
// against a plain reference in long double: channel counts with whole vectors, an odd number of vectors and a
// scalar tail, with and without the first-writer store. The same for the kernel that evaluates the weights from the
// spline row itself, or reads them from a WeightFn with 32-byte vectors (row_block), with and without the sender term,
// and for the one that takes all pairs of an instruction at once (pass_instr).
// tests/backends/test_kernel_conv_fuse.py compiles it per precision (-DTM_CPU_F32) and with the flags of each ISA build.
#include "conv_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace turbomace {
TM_PREC_BEGIN

template <class V>
static int check_shape(int nh, int np, bool st, int64_t C, std::mt19937& rng) {
  const RecvFn fn = st ? recv_block_fn<true, V>(nh, np) : recv_block_fn<false, V>(nh, np);
  if (!fn) {
    std::printf("no kernel for %d hubs x %d partners\n", nh, np);
    return 1;
  }
  // more rows and pairs than the block uses: hubs in reverse row order, partner rows repeat, pair ids scattered
  const int nk = nh * np, nx = nh + 2, ny = np + 3, npair = nk + 4;
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  auto fill = [&](std::vector<real>& v) {
    for (auto& a : v) a = real(uni(rng));
  };
  std::vector<real> xb(size_t(nx * C)), yb(size_t(ny * C)), wb(static_cast<size_t>(C)), gw(static_cast<size_t>(C));
  std::vector<real> T(static_cast<size_t>(npair)), gt(static_cast<size_t>(npair), real(-77));
  fill(xb);
  fill(yb);
  fill(wb);
  fill(gw);
  fill(T);
  const std::vector<real> gw0 = gw;
  std::vector<int32_t> hub(static_cast<size_t>(nh)), part(static_cast<size_t>(nk)), pid(static_cast<size_t>(npair));
  for (int h = 0; h < nh; ++h) hub[size_t(h)] = int32_t((nx - 1 - h) * C);
  for (int k = 0; k < nk; ++k) part[size_t(k)] = int32_t(((k * 2 + k / np) % ny) * C);
  for (int k = 0; k < npair; ++k) pid[size_t(k)] = k;
  std::shuffle(pid.begin(), pid.end(), rng);
  fn(xb.data(), yb.data(), hub.data(), part.data(), pid.data(), T.data(), wb.data(), gw.data(), gt.data(), C);

  const long double tol = sizeof(real) == 4 ? 2e-5L : 1e-13L;
  int bad = 0;
  for (int64_t u = 0; u < C; ++u) {  // dE/dweights
    long double ref = st ? 0.0L : (long double)gw0[size_t(u)], scale = std::fabs(ref);
    for (int h = 0; h < nh; ++h) {
      const long double x = xb[size_t(hub[size_t(h)] + u)];
      for (int i = 0; i < np; ++i) {
        const int k = h * np + i;
        const long double term = x * (long double)T[size_t(pid[size_t(k)])] * (long double)yb[size_t(part[size_t(k)] + u)];
        ref += term;
        scale += std::fabs(term);
      }
    }
    if (std::fabs((long double)gw[size_t(u)] - ref) > tol * (scale + 1)) ++bad;
  }
  for (int k = 0; k < nk; ++k) {  // dE/dT of each pair
    long double ref = 0, scale = 0;
    for (int64_t u = 0; u < C; ++u) {
      const long double term = (long double)wb[size_t(u)] * (long double)xb[size_t(hub[size_t(k / np)] + u)] *
                               (long double)yb[size_t(part[size_t(k)] + u)];
      ref += term;
      scale += std::fabs(term);
    }
    if (std::fabs((long double)gt[size_t(pid[size_t(k)])] - ref) > tol * (scale + 1)) ++bad;
  }
  for (int k = nk; k < npair; ++k)  // pairs outside the block are not written
    if (gt[size_t(pid[size_t(k)])] != real(-77)) ++bad;
  if (bad) std::printf("%d hubs x %d partners, store %d, %lld channels: %d wrong values\n", nh, np, int(st), (long long)C, bad);
  return bad;
}

// Cubic rows in the precision's default layout, cubic rows of four arrays, quintic B-spline rows
enum RowKind { kPacked, kPlain, kBspline };
// The reference of row_block from its table row: w and dw/dt per channel, then the sums of the block
template <class V>
static int check_row_shape(int nh, int np, bool send, RowKind kind, int64_t C, std::mt19937& rng) {
  typedef CubicSource<V> Cubic;
  typedef BsplineSource<V> Bspline;
  const bool bs = kind == kBspline, plain = kind == kPlain;
  const RowFn fn = send ? (bs ? row_block_fn<true, V, Bspline>(nh, np) : row_block_fn<true, V, Cubic>(nh, np))
                        : (bs ? row_block_fn<false, V, Bspline>(nh, np) : row_block_fn<false, V, Cubic>(nh, np));
  if (!fn) {
    std::printf("no row kernel for %d hubs x %d partners\n", nh, np);
    return 1;
  }
  const int nk = nh * np, nx = nh + 2, ny = np + 3, npair = nk + 4;
  const int64_t woff = 32, n_out = woff + C + 16;  // the instruction's weights start inside the row
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  auto fill = [&](std::vector<real>& v) {
    for (auto& a : v) a = real(uni(rng));
  };
  std::vector<real> xb(size_t(nx * C)), yb(size_t(ny * C)), gh(size_t(nx * C)), T(static_cast<size_t>(npair)),
      gt(static_cast<size_t>(npair), real(-77));
  fill(xb);
  fill(yb);
  fill(gh);
  fill(T);
  const std::vector<real> gh0 = gh;
  // the row in its layout (plain, or the default one of the precision), and its coefficients per column
  std::vector<unsigned char> row(size_t(n_out + 16) * 4 * sizeof(real));
  std::vector<long double> coef(size_t(4 * n_out));
  for (int64_t c = 0; c < n_out; ++c)
    for (int k = 0; k < 4; ++k) {
      const float f = float(uni(rng));
      coef[size_t(k * n_out + c)] = f;
      if (plain) {
        reinterpret_cast<real*>(row.data())[k * n_out + c] = f;
      } else if (sizeof(real) == 4) {
        reinterpret_cast<float*>(row.data())[(c / 16 * 4 + k) * 16 + c % 16] = f;
      } else if (k < 2) {
        reinterpret_cast<double*>(row.data())[k * n_out + c] = f;
      } else {
        reinterpret_cast<float*>(row.data() + 16 * n_out)[(k - 2) * n_out + c] = f;
      }
    }
  std::vector<int32_t> hub(static_cast<size_t>(nh)), part(static_cast<size_t>(nk)), pid(static_cast<size_t>(npair));
  for (int h = 0; h < nh; ++h) hub[size_t(h)] = int32_t((nx - 1 - h) * C);
  for (int k = 0; k < nk; ++k) part[size_t(k)] = int32_t(((k * 2 + k / np) % ny) * C);
  for (int k = 0; k < npair; ++k) pid[size_t(k)] = k;
  std::shuffle(pid.begin(), pid.end(), rng);
  RowArgs a;
  a.row = row.data();
  a.t[0] = real(0.375);
  a.plain = plain;
  a.n_out = n_out;
  a.woff = woff;
  // B-spline rows: six rows of c (fp64), or of c and the differences D (fp32), and their weights
  const bool fp32 = sizeof(real) == 4;
  const int64_t stride = (fp32 ? 2 : 1) * (n_out + 16);
  std::vector<real> table(size_t(6 * stride));
  if (bs) {
    fill(table);
    for (real& x : a.t) x = real(uni(rng));
    a.row = table.data();
    a.n_out = stride;
  }
  std::vector<real> formed(static_cast<size_t>(2 * C)), values(static_cast<size_t>(C));
  int bad = 0;
  if (kReadyWeights<V>) {
    weight_fn<true, V>(bs)(a, formed.data(), C);
    weight_fn<false, V>(bs)(a, values.data(), C);
    bad += !std::equal(values.begin(), values.end(), formed.begin());
    a.row = formed.data(), a.n_out = C, a.woff = 0;
  }
  V::store(a.gr, V::bcast(real(0.5)));  // added to
  fn(xb.data(), yb.data(), hub.data(), part.data(), pid.data(), T.data(), a, gt.data(), send ? gh.data() : nullptr, C);

  const long double tol = sizeof(real) == 4 ? 2e-5L : 1e-13L, t = a.t[0];
  std::vector<long double> w(static_cast<size_t>(C)), dw(static_cast<size_t>(C)), rt(static_cast<size_t>(nk)),
      rgh(gh0.begin(), gh0.end());
  long double rgr = 0.5L * V::W;
  for (int64_t u = 0; u < C; ++u) {
    const long double A = coef[size_t(woff + u)], B = coef[size_t(n_out + woff + u)], Cc = coef[size_t(2 * n_out + woff + u)],
                      D = coef[size_t(3 * n_out + woff + u)];
    w[size_t(u)] = A + t * (B + t * (Cc + t * D));
    dw[size_t(u)] = B + t * (2 * Cc + 3 * t * D);
    if (bs) {
      const auto at = [&](int k, int64_t part_off) { return (long double)table[size_t(k * stride + part_off + woff + u)]; };
      w[size_t(u)] = fp32 ? at(2, 0) : 0.0L;
      dw[size_t(u)] = 0;
      for (int k = 0; k < (fp32 ? 5 : 6); ++k) {
        const long double x = at(k, fp32 ? stride / 2 : 0);
        w[size_t(u)] += a.t[k] * x;
        dw[size_t(u)] += a.t[6 + k] * x;
      }
    }
    for (int k = 0; k < nk; ++k) {
      const size_t h = size_t(hub[size_t(k / np)] + u);
      const long double x = xb[h], y = yb[size_t(part[size_t(k)] + u)], tk = T[size_t(pid[size_t(k)])];
      rt[size_t(k)] += w[size_t(u)] * x * y;
      rgr += dw[size_t(u)] * x * tk * y;
      if (send) rgh[h] += w[size_t(u)] * tk * y;
    }
  }
  const auto wrong = [&](real got, long double ref) { return std::fabs((long double)got - ref) > tol * (std::sqrt((long double)C) * nk + 1); };
  for (int k = 0; k < nk; ++k) bad += wrong(gt[size_t(pid[size_t(k)])], rt[size_t(k)]);
  bad += wrong(simd::hsum_inl<real>(V::load(a.gr)), rgr);
  for (size_t i = 0; i < gh.size(); ++i) bad += wrong(gh[i], rgh[i]);
  for (int k = nk; k < npair; ++k) bad += gt[size_t(pid[size_t(k)])] != real(-77);
  if (bad)
    std::printf("row kernel, %d hubs x %d partners, sender %d, rows of kind %d, %lld channels: %d wrong values\n", nh, np,
                int(send), int(kind), (long long)C, bad);
  return bad;
}

#if defined(TM_CONV_TILE_ZMM_BUILD) && defined(TM_CPU_F32)
// Cancellation makes a different reduction tree visible even when the
// long-double accuracy test above would allow either answer.
static int check_lane_order() {
  std::mt19937 rng(431);
  for (int trial = 0; trial < 1024; ++trial) {
    TileZ::v x;
    float ref[16];
    for (int i = 0; i < 16; ++i) {
      const int exponent = int(rng() % 61) - 30;
      x[i] = ref[i] = std::ldexp(float(int(rng() % 1025) - 512), exponent);
    }
    for (int stride : {8, 4, 2, 1})
      for (int i = 0; i < stride; ++i) ref[i] += ref[i + stride];
    const float sum = simd::hsum_inl<float>(x);
    if (std::memcmp(&sum, ref, sizeof(float)) != 0) return 1;
  }
  return 0;
}
#endif

#ifdef TM_CONV_TILE_ZMM_BUILD
// pass_instr on a plain cubic or a B-spline row against the same sums in long double.
static int check_pass(int d1, int d2, uint64_t mask, bool send, bool bs, int64_t C, std::mt19937& rng) {
  const PassFn fn = bs ? pass_fns<TileZ, BsplineRow<TileZ>>(d1, d2, mask)[send]
                       : pass_fns<TileZ, CubicRow<TileZ>>(d1, d2, mask)[send];
  if (!fn) {
    std::printf("no kernel for %dx%d, pairs %llx\n", d1, d2, (unsigned long long)mask);
    return 1;
  }
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  const auto fill = [&](size_t n) {
    std::vector<real> v(n);
    for (real& x : v) x = real(uni(rng));
    return v;
  };
  const int nk = __builtin_popcountll(mask);
  const int64_t woff = 32, st = 2 * (woff + C);
  const std::vector<real> h = fill(size_t(d1 * C)), go = fill(size_t(d2 * C)), T = fill(size_t(nk)),
                          row = fill(size_t(6 * st));
  std::vector<real> gh = fill(size_t(d1 * C)), gt(size_t(nk + 3), real(-77));
  std::vector<long double> rgh(gh.begin(), gh.end()), rt(size_t(nk + 1));
  RowRef a;
  a.row = row.data(), a.plain = true, a.n_out = st, a.woff = woff;
  for (real& x : a.t) x = real(uni(rng));
  fn(h.data(), go.data(), T.data(), a, gt.data(), send ? gh.data() : nullptr, C);
  for (int64_t u = 0; u < C; ++u) {
    const auto at = [&](int k, int64_t off = 0) { return (long double)row[size_t(k * st + off + woff + u)]; };
    const long double t = a.t[0];
    long double w = at(0) + t * (at(1) + t * (at(2) + t * at(3))), dw = at(1) + t * (2 * at(2) + 3 * t * at(3));
    if (bs) {
      const bool fp32 = sizeof(real) == 4;  // c of the third row and the differences, or c
      w = fp32 ? at(2) : 0.0L, dw = 0;
      for (int k = 0; k < (fp32 ? 5 : 6); ++k) {
        w += a.t[k] * at(k, fp32 ? st / 2 : 0);
        dw += a.t[6 + k] * at(k, fp32 ? st / 2 : 0);
      }
    }
    int k = 0;
    for (int M = 0; M < d2; ++M)
      for (int m = 0; m < d1; ++m) {
        if (!(mask >> (M * d1 + m) & 1)) continue;
        const long double x = h[size_t(m * C + u)], y = go[size_t(M * C + u)];
        rt[size_t(k)] += w * x * y;
        rt[size_t(nk)] += dw * x * y * T[size_t(k)];
        if (send) rgh[size_t(m * C + u)] += w * y * T[size_t(k)];
        ++k;
      }
  }
  const long double tol = (sizeof(real) == 4 ? 2e-5L : 1e-13L) * (std::sqrt((long double)C) * nk + 1);
  int bad = 0;
  for (int k = 0; k <= nk; ++k) bad += std::fabs(gt[size_t(k)] - rt[size_t(k)]) > tol;
  for (size_t i = 0; i < gh.size(); ++i) bad += std::fabs(gh[i] - rgh[i]) > tol;
  bad += gt[size_t(nk + 1)] != real(-77);
  if (bad)
    std::printf("%dx%d, pairs %llx, sender %d, B-spline %d: %d wrong values\n", d1, d2, (unsigned long long)mask,
                send, bs, bad);
  return bad;
}
#endif

static int run() {
  std::mt19937 rng(287);
  int bad = 0, shapes = 0;
#if defined(TM_CONV_TILE_ZMM_BUILD) && defined(TM_CPU_F32)
  bad += check_lane_order();
#endif
  for (int np = 1; np <= kRecvMaxPartners; ++np)
    for (int nh = 1; nh * np <= kRecvMaxPairs; ++nh) {
      ++shapes;
      for (int st = 0; st < 2; ++st) {
        for (int64_t C : {1, 3, 4, 7, 8, 12, 16, 20, 33, 128}) bad += check_shape<TileY>(nh, np, st != 0, C, rng);
#ifdef TM_CONV_TILE_ZMM_BUILD
        for (int64_t C : {64, 96, 128}) bad += check_shape<TileZ>(nh, np, st != 0, C, rng);
        for (int64_t C : {64, 96, 128})
          for (RowKind k : {kPacked, kPlain, kBspline}) bad += check_row_shape<TileZ>(nh, np, st != 0, k, C, rng);
#endif
        for (int64_t C : {16, 32, 48, 128})
          for (RowKind k : {kPacked, kPlain, kBspline}) bad += check_row_shape<TileY>(nh, np, st != 0, k, C, rng);
      }
    }
#ifdef TM_CONV_TILE_ZMM_BUILD
  const struct { int d1, d2; uint64_t mask; } patterns[] = {
      {1, 1, 0x1}, {1, 3, 0x7}, {1, 5, 0x1F}, {1, 7, 0x7F}, {3, 1, 0x7},
      {3, 3, 0x111}, {3, 3, 0x1FF}, {3, 5, 0x5DDD}, {3, 5, 0x7FFF}, {3, 7, 0x17FFFD}};
  for (const auto& p : patterns)
    for (int k = 0; k < 4; ++k)
      for (int64_t C : {64, 96}) bad += check_pass(p.d1, p.d2, p.mask, k & 1, k & 2, C, rng);
#endif
  // the schedule only forms blocks of these shapes; anything else has no kernel
  if (recv_block_fn<true, TileY>(kRecvMaxPairs + 1, 1) || recv_block_fn<false, TileY>(1, kRecvMaxPartners + 1) ||
      recv_block_fn<false, TileY>(2, 6) || row_block_fn<true, TileY, CubicSource<TileY>>(2, 6)) {
    std::printf("a kernel exists outside the block limits\n");
    ++bad;
  }
  std::printf("%d shapes, %d failures (%d-byte reals, %d lanes)\n", shapes, bad, int(sizeof(real)), simd::Vec<real>::W);
  return bad || shapes != 25 ? 1 : 0;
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

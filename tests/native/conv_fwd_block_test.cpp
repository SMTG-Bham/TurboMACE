// Every shape of the instruction-level conv forward kernel (fwd_block in cpp/src/cpu/conv_host.hpp), all
// three modes (output or input components as hubs, shared partner rows), against (1) the previous forward loops
// (weighted inputs through a scratch row, then the same expressions per output component), which it must match
// bit for bit, and (2) a plain reference in long double.
// Channel counts with whole vectors, an odd number of vectors and a scalar tail; for 4 or more partners also two
// hubs on the same accumulator row (the pieces of a split hub). tests/backends/test_kernel_conv_fuse.py compiles
// it per precision (-DTM_CPU_F32) and with the flags of each ISA build.
#include "conv_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace turbomace {
TM_PREC_BEGIN

// the previous loops of ConvOp::forward_impl for one block: hubs h with partners k = h * np + i (the sums of 2 and 3
// terms with the same explicit multiply-adds as there, simd::madd)
static void previous(bool bym1, int nh, int np, const real* hb, real* ab, const int32_t* hub, const int32_t* part,
                     const int32_t* pid, const real* T, const real* wb, int64_t C) {
  std::vector<real> xs(static_cast<size_t>(C));
  if (bym1) {  // single-pair output rows: a[M] += t * (h * w)
    for (int h = 0; h < nh; ++h) {
      const real* hp = hb + hub[h];
      for (int64_t u = 0; u < C; ++u) xs[size_t(u)] = hp[u] * wb[u];
      for (int i = 0; i < np; ++i) {
        const int k = h * np + i;
        const real t0 = T[pid[k]];
        const real* __restrict x0 = xs.data();
        real* __restrict a = ab + part[k];
        for (int64_t u = 0; u < C; ++u) a[u] = simd::madd(t0, x0[u], a[u]);
      }
    }
    return;
  }
  std::vector<real> hw(static_cast<size_t>(np * C));
  for (int h = 0; h < nh; ++h) {
    for (int i = 0; i < np; ++i) {
      const real* __restrict hp = hb + part[h * np + i];
      real* __restrict x = hw.data() + i * C;
      for (int64_t u = 0; u < C; ++u) x[u] = hp[u] * wb[u];
    }
    real* __restrict a = ab + hub[h];
    const real* tq = T;
    const int32_t* q = pid + h * np;
    if (np == 1) {
      const real t0 = tq[q[0]];
      const real* __restrict x0 = hw.data();
      for (int64_t u = 0; u < C; ++u) a[u] = simd::madd(t0, x0[u], a[u]);
    } else if (np == 2) {
      const real t0 = tq[q[0]], t1 = tq[q[1]];
      const real* __restrict x0 = hw.data();
      const real* __restrict x1 = hw.data() + C;
      for (int64_t u = 0; u < C; ++u) {
        real sum = t0 * x0[u];
        sum = simd::madd(t1, x1[u], sum);
        a[u] += sum;
      }
    } else if (np == 3) {
      const real t0 = tq[q[0]], t1 = tq[q[1]], t2 = tq[q[2]];
      const real* __restrict x0 = hw.data();
      const real* __restrict x1 = hw.data() + C;
      const real* __restrict x2 = hw.data() + 2 * C;
      for (int64_t u = 0; u < C; ++u) {
        real sum = t0 * x0[u];
        sum = simd::madd(t1, x1[u], sum);
        sum = simd::madd(t2, x2[u], sum);
        a[u] += sum;
      }
    } else {
      for (int i = 0; i < np; ++i) {
        const real t = tq[q[i]];
        const real* __restrict xi = hw.data() + i * C;
        for (int64_t u = 0; u < C; ++u) a[u] = simd::madd(t, xi[u], a[u]);
      }
    }
  }
}

static int check_shape(int nh, int np, int mode, bool same_hub, int64_t C, std::mt19937& rng) {
  const bool bym1 = mode == kFwdByM1;
  const FwdFn fn = mode == kFwdByM1 ? fwd_block_fn<kFwdByM1>(nh, np)
                   : mode == kFwdShared ? fwd_block_fn<kFwdShared>(nh, np)
                                        : fwd_block_fn<kFwdByM>(nh, np);
  if (!fn) {
    std::printf("no kernel for %d hubs x %d partners\n", nh, np);
    return 1;
  }
  // more rows and pairs than the block uses, pair ids scattered. by_M: hubs are accumulator rows in reverse
  // order (or all the same row), partner input rows repeat. by_m1: hubs are input rows, every partner its own
  // accumulator row.
  const int nk = nh * np, npair = nk + 4;
  const int nin = bym1 ? nh + 2 : np + 3, nacc = bym1 ? nk + 2 : nh + 2;
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  auto fill = [&](std::vector<real>& v) {
    for (auto& a : v) a = real(uni(rng));
  };
  std::vector<real> hb(static_cast<size_t>(nin * C)), ab(static_cast<size_t>(nacc * C)), wb(static_cast<size_t>(C)),
      T(static_cast<size_t>(npair));
  fill(hb);
  fill(ab);
  fill(wb);
  fill(T);
  std::vector<int32_t> hub(static_cast<size_t>(nh)), part(static_cast<size_t>(nk)), pid(static_cast<size_t>(npair));
  if (bym1) {
    for (int h = 0; h < nh; ++h) hub[size_t(h)] = int32_t((nin - 1 - h) * C);
    std::vector<int32_t> rows(static_cast<size_t>(nacc));
    for (int r = 0; r < nacc; ++r) rows[size_t(r)] = r;
    std::shuffle(rows.begin(), rows.end(), rng);
    for (int k = 0; k < nk; ++k) part[size_t(k)] = int32_t(rows[size_t(k)] * C);
  } else {
    for (int h = 0; h < nh; ++h) hub[size_t(h)] = int32_t((same_hub ? 1 : nacc - 1 - h) * C);
    for (int k = 0; k < nk; ++k)  // kFwdShared: every hub has the partner rows of the first
      part[size_t(k)] = int32_t((((mode == kFwdShared ? k % np : k) * 2 + (mode == kFwdShared ? 0 : k / np)) % nin) * C);
  }
  for (int k = 0; k < npair; ++k) pid[size_t(k)] = k;
  std::shuffle(pid.begin(), pid.end(), rng);

  std::vector<real> got = ab, old = ab;
  fn(hb.data(), got.data(), hub.data(), part.data(), pid.data(), T.data(), wb.data(), C);
  previous(bym1, nh, np, hb.data(), old.data(), hub.data(), part.data(), pid.data(), T.data(), wb.data(), C);

  // long double reference: every accumulator element plus its terms
  std::vector<long double> ref(ab.begin(), ab.end()), scale(ab.size());
  for (size_t q = 0; q < ab.size(); ++q) scale[q] = std::fabs((long double)ab[q]);
  for (int k = 0; k < nk; ++k) {
    const int h = k / np;
    const int32_t in_row = bym1 ? hub[size_t(h)] : part[size_t(k)], acc_row = bym1 ? part[size_t(k)] : hub[size_t(h)];
    for (int64_t u = 0; u < C; ++u) {
      const long double term =
          (long double)T[size_t(pid[size_t(k)])] * (long double)hb[size_t(in_row + u)] * (long double)wb[size_t(u)];
      ref[size_t(acc_row + u)] += term;
      scale[size_t(acc_row + u)] += std::fabs(term);
    }
  }
  const long double tol = sizeof(real) == 4 ? 2e-5L : 1e-13L;
  int bad = 0, diff = 0;
  for (size_t q = 0; q < ab.size(); ++q) {
    if (std::fabs((long double)got[q] - ref[q]) > tol * (scale[q] + 1)) ++bad;
    if (got[q] != old[q]) ++diff;
  }
  if (bad || diff)
    std::printf("%d hubs x %d partners, mode %d, same hub %d, %lld channels: %d wrong values, %d differ from the "
                "previous loops\n",
                nh, np, mode, int(same_hub), (long long)C, bad, diff);
  return bad + diff;
}

static int run() {
  std::mt19937 rng(288);
  int bad = 0, shapes = 0;
  for (int np = 1; np <= kRecvMaxPartners; ++np)
    for (int nh = 1; nh * np <= kRecvMaxPairs; ++nh) {
      ++shapes;
      for (int64_t C : {1, 3, 4, 7, 8, 12, 16, 20, 33, 128}) {
        for (int mode : {int(kFwdByM), int(kFwdByM1), int(kFwdShared)}) bad += check_shape(nh, np, mode, false, C, rng);
        if (np >= 4 && nh >= 2) bad += check_shape(nh, np, kFwdByM, true, C, rng);
      }
    }
  if (fwd_block_fn<kFwdByM>(kRecvMaxPairs + 1, 1) || fwd_block_fn<kFwdByM1>(1, kRecvMaxPartners + 1) ||
      fwd_block_fn<kFwdShared>(2, 6)) {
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

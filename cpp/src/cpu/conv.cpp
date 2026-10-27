// Equivariant convolution (channelwise "uvu" tensor product + neighbour sum),
// with the radial weights evaluated on the fly per edge (never materialised).
//
//   m[n][out][M][u] = sum_{e in row n} sum_ins sum_{(M,m1,m2)} cg * H[snd][in][m1][u]
//                                                   * Y[e][m2] * R[e][w_off+u]
#include <algorithm>
#include <cstring>

#include "ops_common.hpp"

namespace turbomace {
namespace {

struct Instr {
  int in_block, out_block, sh_off;
  int64_t w_off;  // column in the radial function
  // entries sorted by m1: (M, m1, m2, cg)
  std::vector<int32_t> M, m1, m2;
  std::vector<real> cg;
  std::vector<int32_t> m1_ptr;  // entries for m1 = k are [m1_ptr[k], m1_ptr[k+1])
};

struct ConvOp : Op {
  Irreps ir_in, ir_out;
  std::vector<Instr> ins;
  int64_t C = 0;
  int64_t wcol0 = 0, wncol = 0;

  ConvOp(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& in4 = p.ints("instructions");  // in_block, out_block, sh_off, w_off
    int64_t lo = INT64_MAX, hi = 0;
    for (size_t k = 0; k < in4.size() / 4; ++k) {
      Instr I;
      I.in_block = int(in4[4 * k]);
      I.out_block = int(in4[4 * k + 1]);
      I.sh_off = int(in4[4 * k + 2]);
      I.w_off = in4[4 * k + 3];
      const auto& idx = p.ints("cg_idx" + std::to_string(k));
      const auto& val = p.reals("cg_val" + std::to_string(k));
      const int d1 = 2 * ir_in.b[I.in_block].l + 1;
      std::vector<size_t> order(val.size());
      for (size_t q = 0; q < order.size(); ++q) order[q] = q;
      std::stable_sort(order.begin(), order.end(),
                       [&](size_t a, size_t b) { return idx[3 * a + 1] < idx[3 * b + 1]; });
      I.m1_ptr.assign(d1 + 1, 0);
      for (size_t q : order) {
        I.M.push_back(int32_t(idx[3 * q]));
        I.m1.push_back(int32_t(idx[3 * q + 1]));
        I.m2.push_back(int32_t(idx[3 * q + 2]));
        I.cg.push_back(val[q]);
        I.m1_ptr[idx[3 * q + 1] + 1]++;
      }
      for (int m = 0; m < d1; ++m) I.m1_ptr[m + 1] += I.m1_ptr[m];
      C = ir_in.b[I.in_block].mul;
      lo = std::min(lo, I.w_off);
      hi = std::max(hi, I.w_off + C);
      ins.push_back(std::move(I));
    }
    wcol0 = lo;
    wncol = hi - lo;
  }
  std::string name() const override { return "conv"; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }

  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    const real* H = eng.val(in[0]).data.data();
    const Value& Yv = eng.val(in[1]);
    const RadialFn* R = get_radial(eng, in[2]);
    real* O = eng.val(out).data.data();
    const int64_t nY = Yv.cols;
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < N; ++n) {
      // thread-local accumulators
      thread_local std::vector<real> acc, w, hw;
      acc.assign(size_t(ir_out.dim), real(0));
      w.resize(size_t(wncol));
      hw.resize(size_t(C));
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        R->eval(g, e, wcol0, wncol, w.data(), nullptr);
        const real* Y = Yv.data.data() + e * nY;
        const int64_t s = g.sender[e];
        for (const Instr& I : ins) {
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const int64_t d1 = 2 * Bi.l + 1;
          const real* hb = H + N * Bi.off + s * d1 * C;
          const real* wb = w.data() + (I.w_off - wcol0);
          real* ab = acc.data() + Bo.off;  // per-node layout [M][u]
          for (int64_t m1 = 0; m1 < d1; ++m1) {
            const int32_t q0 = I.m1_ptr[m1], q1 = I.m1_ptr[m1 + 1];
            if (q0 == q1) continue;
            const real* h = hb + m1 * C;
            for (int64_t u = 0; u < C; ++u) hw[u] = h[u] * wb[u];
            for (int32_t q = q0; q < q1; ++q) {
              const real coef = I.cg[q] * Y[I.sh_off + I.m2[q]];
              real* a = ab + int64_t(I.M[q]) * C;
              for (int64_t u = 0; u < C; ++u) a[u] += coef * hw[u];
            }
          }
        }
      }
      for (size_t b = 0; b < ir_out.b.size(); ++b) {
        const auto& Bo = ir_out.b[b];
        const int64_t w_ = ir_out.block_dim(int(b));
        std::memcpy(O + N * Bo.off + n * w_, acc.data() + Bo.off, w_ * sizeof(real));
      }
    }
  }

  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    Value& Hv = eng.val(in[0]);
    Value& Yv = eng.val(in[1]);
    const RadialFn* R = get_radial(eng, in[2]);
    const real* H = Hv.data.data();
    const real* GO = eng.val(out).grad.data();
    const int64_t nY = Yv.cols;
    real* gr = eng.val(eng.r_id).grad.data();

    // receiver pass: dE/dY and dE/dr per edge
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < N; ++n) {
      thread_local std::vector<real> w, dw, gw, t;
      w.resize(size_t(wncol));
      dw.resize(size_t(wncol));
      gw.resize(size_t(wncol));
      t.resize(size_t(C));
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        R->eval(g, e, wcol0, wncol, w.data(), dw.data());
        std::fill(gw.begin(), gw.end(), real(0));
        const real* Y = Yv.data.data() + e * nY;
        real* gY = Yv.grad.data() + e * nY;
        const int64_t s = g.sender[e];
        for (const Instr& I : ins) {
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const int64_t d1 = 2 * Bi.l + 1, d2 = 2 * Bo.l + 1;
          const real* hb = H + N * Bi.off + s * d1 * C;
          const real* gob = GO + N * Bo.off + n * d2 * C;
          const real* wb = w.data() + (I.w_off - wcol0);
          real* gwb = gw.data() + (I.w_off - wcol0);
          for (size_t q = 0; q < I.cg.size(); ++q) {
            const real* h = hb + int64_t(I.m1[q]) * C;
            const real* go = gob + int64_t(I.M[q]) * C;
            const real cy = I.cg[q] * Y[I.sh_off + I.m2[q]];
            real sy = 0;
            for (int64_t u = 0; u < C; ++u) {
              const real hg = h[u] * go[u];
              gwb[u] += cy * hg;
              sy += hg * wb[u];
            }
            gY[I.sh_off + I.m2[q]] += I.cg[q] * sy;
          }
        }
        real acc = 0;
        for (int64_t c = 0; c < wncol; ++c) acc += gw[c] * dw[c];
        gr[e] += acc;
      }
    }

    // sender pass: dE/dH (gathers over edges grouped by sender; deterministic)
    if (!Hv.needs_grad) return;
    real* GH = Hv.grad.data();
    TM_PARALLEL_FOR_DYN
    for (int64_t s = 0; s < N; ++s) {
      thread_local std::vector<real> w, gacc;
      w.resize(size_t(wncol));
      gacc.assign(size_t(ir_in.dim), real(0));
      for (int64_t q0 = g.send_ptr[s]; q0 < g.send_ptr[s + 1]; ++q0) {
        const int64_t e = g.send_edges[q0];
        const int64_t n = g.receiver[e];
        R->eval(g, e, wcol0, wncol, w.data(), nullptr);
        const real* Y = Yv.data.data() + e * nY;
        for (const Instr& I : ins) {
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const int64_t d2 = 2 * Bo.l + 1;
          const real* gob = GO + N * Bo.off + n * d2 * C;
          const real* wb = w.data() + (I.w_off - wcol0);
          real* gh = gacc.data() + Bi.off;
          for (size_t q = 0; q < I.cg.size(); ++q) {
            const real cy = I.cg[q] * Y[I.sh_off + I.m2[q]];
            const real* go = gob + int64_t(I.M[q]) * C;
            real* gm = gh + int64_t(I.m1[q]) * C;
            for (int64_t u = 0; u < C; ++u) gm[u] += cy * wb[u] * go[u];
          }
        }
      }
      for (size_t b = 0; b < ir_in.b.size(); ++b) {
        const auto& Bi = ir_in.b[b];
        const int64_t w_ = ir_in.block_dim(int(b));
        real* dst = GH + N * Bi.off + s * w_;
        const real* src = gacc.data() + Bi.off;
        for (int64_t k = 0; k < w_; ++k) dst[k] += src[k];
      }
    }
  }
};

}  // namespace

std::unique_ptr<Op> make_conv_op(const std::string& kind, const Params& p) {
  if (kind == "conv") return std::make_unique<ConvOp>(p);
  return nullptr;
}

}  // namespace turbomace

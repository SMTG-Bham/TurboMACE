// Metal backend: the ops of the program (command encoding of the forward and backward passes, the
// model-specialised conv / symmetric-contraction kernels from specialise.hpp) and encode_network
// (see metal_engine_impl.h). MRadial and MRadialOp are in the header because compute() uses them.

#include "metal_engine_impl.h"

#include "../halo_schedule.hpp"

namespace turbomace {

namespace {

// ---------------------------------------------------------------- active rows (skipped ghosts, see E.NA)
// The node ranges of the active rows [0, NA) and their element (a graph sorted by (ghost, species) has
// 2 n_elements ranges; the owned ones come first, so cutting at NA leaves the owned rows).
struct ElemRange {
  int64_t a, b, el;
};
std::vector<ElemRange> elem_ranges(const Eng& E) {
  std::vector<ElemRange> out;
  const auto& ep = E.g.elem_ptr_h;
  for (size_t r = 0; r + 1 < ep.size(); ++r) {
    const int64_t a = ep[r], b = std::min(ep[r + 1], E.NA);
    if (b > a) out.push_back({a, b, int64_t(r % size_t(E.n_elements))});
  }
  return out;
}
// (offset, count) in elements of a node value's active rows: one span, or one per irreps block when rows are
// skipped (block-major layout N * off + row * dim + col)
std::vector<std::pair<int64_t, int64_t>> row_spans(const Eng& E, const MValue& v) {
  const int64_t N = E.g.N, NA = E.NA;
  if (NA >= N) return {{0, N * v.width()}};
  if (v.kind != Kind::NodeFeat) return {{0, NA * v.width()}};
  std::vector<std::pair<int64_t, int64_t>> out;
  for (size_t k = 0; k < v.ir.b.size(); ++k) out.push_back({N * v.ir.b[k].off, NA * v.ir.block_dim(int(k))});
  return out;
}

// ============================================================================ ops
struct MEmbed : MOp {
  Irreps ir;
  MBuf<float> table;
  explicit MEmbed(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) { table.upload(p.reals("table")); }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(Eng& E) override {
    E.run_1d(E.pso("k_embed"), E.g.N * ir.dim, L(E.g.N), L(ir.dim), E.g.species, table, E.val(out).data);
  }
};

struct MLinear : MOp {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<MBuf<float>> W;
  std::vector<std::pair<int, MBuf<float>>> bias;
  bool per_elem;
  std::vector<MBuf<float>> WT;  // W transposed (backward)
  // fused path (TM_METAL_LIN_FUSED, k_lin_fused): every path's weights (all elements) in one buffer followed by the
  // biases, the transposed weights at the same offsets in another, and per pass a table of segments, terms and
  // tiles rebuilt when the node count or element ranges change
  MBuf<float> Wf, WTf;
  std::vector<int64_t> woff;  // per path: offset of its weights in Wf and WTf
  std::vector<int64_t> boff;  // per output block: offset of its bias in Wf, -1 none
  bool fused_ok = true;
  struct FusedPlan {
    bool valid = false;
    std::vector<int64_t> key;
    MBuf<int32_t> tab;
    int64_t term0 = 0, tile0 = 0, ntile = 0;
  } plan[2];
  MLinear(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      MBuf<float> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
    }
    // the same weights transposed, [Bo.mul][Bi.mul] per block (per element), for the backward pass (fast_gemm)
    for (size_t k = 0; k < paths.size(); ++k) {
      const int64_t mi = ir_in.b[size_t(paths[k].first)].mul, mo = ir_out.b[size_t(paths[k].second)].mul;
      const auto& src = p.reals("w" + std::to_string(k));
      const size_t blk = size_t(mi * mo), nb = blk ? src.size() / blk : 0;
      MBuf<float> t;
      t.ensure(std::max<size_t>(src.size(), 1));
      for (size_t b = 0; b < nb; ++b)
        for (int64_t i = 0; i < mi; ++i)
          for (int64_t o = 0; o < mo; ++o) t.p()[b * blk + size_t(o * mi + i)] = float(src[b * blk + size_t(i * mo + o)]);
      WT.push_back(std::move(t));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) {
        MBuf<float> b;
        b.upload(p.reals("b" + std::to_string(bo)));
        bias.push_back({int(bo), std::move(b)});
      }
    // the packed weights of the fused path
    std::vector<float> wf, wtf;
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& Bi = ir_in.b[size_t(paths[k].first)];
      const auto& Bo = ir_out.b[size_t(paths[k].second)];
      fused_ok = fused_ok && Bi.l == Bo.l;
      woff.push_back(int64_t(wf.size()));
      const auto& src = p.reals("w" + std::to_string(k));
      wf.insert(wf.end(), src.begin(), src.end());
      wtf.insert(wtf.end(), WT[k].p(), WT[k].p() + src.size());
    }
    boff.assign(ir_out.b.size(), -1);
    for (auto& bb : bias) {
      fused_ok = fused_ok && ir_out.b[size_t(bb.first)].l == 0;
      boff[size_t(bb.first)] = int64_t(wf.size());
      const auto& src = p.reals("b" + std::to_string(bb.first));
      wf.insert(wf.end(), src.begin(), src.end());
    }
    fused_ok = fused_ok && wf.size() < size_t(INT32_MAX);
    wtf.resize(wf.size(), 0.0f);
    Wf.upload(wf.empty() ? std::vector<float>{0.0f} : wf);
    WTf.upload(wtf.empty() ? std::vector<float>{0.0f} : wtf);
  }
  // The fused pass: one segment per output block (backward: per input block a path reads) and element range, its
  // terms the paths into it. Returns false (unfused path) for shapes the kernel does not cover.
  bool run_fused(Eng& E, bool bwd, const MBuf<float>& x, const MBuf<float>& y) {
    if (!fused_ok || !E.use_lin_fused(E.NA)) return false;
    const int64_t N = E.g.N, NA = E.NA;  // N: the block stride; NA: the rows written (skipped ghosts)
    const auto& ep = E.g.elem_ptr_h;
    // a layer that is one GEMM with a short inner dimension (readout outputs and their gradients): k_gemm_small is
    // faster there (TM_PROFILE at 64 atoms: 7-13 against 13-17 us); with K = 128 the tile kernel wins even for
    // 1-16 output columns (18 against 25-49 us)
    if (!per_elem && paths.size() == 1 && E.fast_gemm) {
      const auto& Bi = ir_in.b[size_t(paths[0].first)];
      const auto& Bo = ir_out.b[size_t(paths[0].second)];
      const int64_t m = NA * (2 * Bi.l + 1), k = bwd ? Bo.mul : Bi.mul;
      if (k <= Eng::kSmallGemm && m <= Eng::kTransposedRows) return false;
    }
    FusedPlan& P = plan[bwd ? 1 : 0];
    const int64_t T = E.lin_tile ? E.lin_tile : (N > Eng::kLinTile64N ? 64 : 32);  // output tile rows (32 columns)
    std::vector<int64_t> key{N, NA, T};
    if (per_elem) key.insert(key.end(), ep.begin(), ep.end());
    if (!P.valid || P.key != key) {
      P.valid = false;
      std::vector<std::pair<int64_t, int64_t>> rng;  // node ranges and their element
      std::vector<int64_t> rel;
      if (!per_elem) {
        rng.push_back({0, NA});
        rel.push_back(0);
      } else {
        // the unfused forward zeroes all N rows first: the ranges must cover the active ones
        if (ep.size() < 2 || ep.front() != 0 || ep.back() != N) return false;
        for (const ElemRange& r : elem_ranges(E)) {
          rng.push_back({r.a, r.b});
          rel.push_back(r.el);
        }
      }
      const Irreps& ir_y = bwd ? ir_in : ir_out;
      const Irreps& ir_x = bwd ? ir_out : ir_in;
      std::vector<int64_t> segs, terms, tiles;
      for (size_t by = 0; by < ir_y.b.size(); ++by) {
        const auto& By = ir_y.b[by];
        const int64_t d = 2 * By.l + 1;
        std::vector<size_t> ks;
        for (size_t k = 0; k < paths.size(); ++k)
          if (size_t(bwd ? paths[k].first : paths[k].second) == by) ks.push_back(k);
        if (bwd && ks.empty()) continue;  // gradients of input blocks no path reads are left alone
        for (size_t r = 0; r < rng.size(); ++r) {
          const int64_t a = rng[r].first, rows = (rng[r].second - a) * d;
          if (rows == 0 || By.mul == 0) continue;
          const int64_t seg = int64_t(segs.size() / 6);
          segs.insert(segs.end(), {N * By.off + a * d * By.mul, rows, By.mul, bwd ? -1 : boff[by],
                                   int64_t(terms.size() / 3), int64_t(ks.size())});
          for (size_t k : ks) {
            const auto& Bx = ir_x.b[size_t(bwd ? paths[k].second : paths[k].first)];
            const int64_t mi = ir_in.b[size_t(paths[k].first)].mul, mo = ir_out.b[size_t(paths[k].second)].mul;
            terms.insert(terms.end(), {N * Bx.off + a * d * Bx.mul, woff[k] + rel[r] * mi * mo, Bx.mul});
          }
          for (int64_t r0 = 0; r0 < rows; r0 += T)
            for (int64_t c0 = 0; c0 < By.mul; c0 += 32) tiles.insert(tiles.end(), {seg, r0, c0});
        }
      }
      std::vector<int32_t> tab;
      tab.reserve(segs.size() + terms.size() + tiles.size() + 1);
      for (const auto* v : {&segs, &terms, &tiles})
        for (int64_t q : *v) {
          if (q > INT32_MAX || q < INT32_MIN) return false;
          tab.push_back(int32_t(q));
        }
      tab.push_back(0);
      P.tab = MBuf<int32_t>{};  // a new buffer: an earlier command buffer may still hold the old one
      P.tab.upload(tab);
      P.term0 = int64_t(segs.size());
      P.tile0 = int64_t(segs.size() + terms.size());
      P.ntile = int64_t(tiles.size() / 3);
      P.key = std::move(key);
      P.valid = true;
    }
    E.run_groups(E.pso(T == 64 ? "k_lin_fused_64" : "k_lin_fused"), P.ntile, 128, 0, at(x), at(y), bwd ? WTf : Wf, at(P.tab), at(P.tab, P.term0),
                 at(P.tab, P.tile0), I(bwd ? 1 : 0));
    return true;
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(Eng& E) override {
    const int64_t N = E.g.N;
    const MBuf<float>& x = E.val(in[0]).data;
    const MBuf<float>& y = E.val(out).data;
    if (run_fused(E, false, x, y)) return;
    E.zero(y, 0, N * ir_out.dim);
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[size_t(bi)];
      const auto& Bo = ir_out.b[size_t(bo)];
      const int64_t d = 2 * Bi.l + 1;
      if (!per_elem) {
        E.gemm(false, false, E.NA * d, Bo.mul, Bi.mul, 1.0f, at(x, N * Bi.off), Bi.mul, at(W[k]), Bo.mul, 1.0f,
               at(y, N * Bo.off), Bo.mul);
      } else {
        for (const ElemRange& r : elem_ranges(E))
          E.gemm(false, false, (r.b - r.a) * d, Bo.mul, Bi.mul, 1.0f, at(x, N * Bi.off + r.a * d * Bi.mul), Bi.mul,
                 at(W[k], r.el * Bi.mul * Bo.mul), Bo.mul, 1.0f, at(y, N * Bo.off + r.a * d * Bo.mul), Bo.mul);
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[size_t(bb.first)];
      E.run_1d(E.pso("k_bias"), E.NA * Bo.mul, L(E.NA), I(Bo.mul), bb.second, at(y, N * Bo.off));
    }
  }
  void backward(Eng& E) override {
    MValue& X = E.val(in[0]);
    if (!X.needs_grad) return;
    const int64_t N = E.g.N;
    const MBuf<float>& gy = E.val(out).grad;
    const MBuf<float>& gx = X.grad;
    if (run_fused(E, true, gy, gx)) return;
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[size_t(bi)];
      const auto& Bo = ir_out.b[size_t(bo)];
      const int64_t d = 2 * Bi.l + 1;
      // gx += gy W^T: on the pre-transposed weights for small row counts (fast_gemm, see MetalEngineImpl)
      auto bwd = [&](int64_t rows, Slice g_y, int64_t woff, Slice g_x) {
        if (E.fast_gemm && rows <= Eng::kTransposedRows)
          E.gemm(false, false, rows, Bi.mul, Bo.mul, 1.0f, g_y, Bo.mul, at(WT[k], woff), Bi.mul, 1.0f, g_x, Bi.mul);
        else
          E.gemm(false, true, rows, Bi.mul, Bo.mul, 1.0f, g_y, Bo.mul, at(W[k], woff), Bo.mul, 1.0f, g_x, Bi.mul);
      };
      if (!per_elem) {
        bwd(E.NA * d, at(gy, N * Bo.off), 0, at(gx, N * Bi.off));
      } else {
        for (const ElemRange& r : elem_ranges(E))
          bwd((r.b - r.a) * d, at(gy, N * Bo.off + r.a * d * Bo.mul), r.el * Bi.mul * Bo.mul,
              at(gx, N * Bi.off + r.a * d * Bi.mul));
      }
    }
  }
};

struct MAdd : MOp {
  void declare(Eng& E) override {
    E.val(out).kind = E.val(in[0]).kind;
    E.val(out).ir = E.val(in[0]).ir;
    E.val(out).cols = E.val(in[0]).cols;
  }
  void forward(Eng& E) override {
    for (auto [o, n] : row_spans(E, E.val(out)))
      E.run_1d(E.pso("k_add"), n, L(n), at(E.val(in[0]).data, o), at(E.val(in[1]).data, o), at(E.val(out).data, o));
  }
  void backward(Eng& E) override {
    for (auto [o, n] : row_spans(E, E.val(out)))
      for (int k = 0; k < 2; ++k)
        if (E.val(in[k]).needs_grad)
          E.run_1d(E.pso("k_axpy"), n, L(n), F(1.0), at(E.val(out).grad, o), at(E.val(in[k]).grad, o));
  }
};

struct MAct : MOp {
  int fn;
  float cst;
  explicit MAct(const Params& p) : fn(int(p.i("fn"))), cst(float(p.f("cst"))) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
  }
  void forward(Eng& E) override {
    for (auto [o, n] : row_spans(E, E.val(out)))
      E.run_1d(E.pso("k_act"), n, L(n), I(fn), cst, at(E.val(in[0]).data, o), at(E.val(out).data, o));
  }
  void backward(Eng& E) override {
    if (!E.val(in[0]).needs_grad) return;
    for (auto [o, n] : row_spans(E, E.val(out)))
      E.run_1d(E.pso("k_act_bwd"), n, L(n), I(fn), cst, at(E.val(in[0]).data, o), at(E.val(out).grad, o),
               at(E.val(in[0]).grad, o));
  }
};

struct MGate : MOp {
  Irreps ir_in, ir_out;
  GateDev G{};
  MBuf<int32_t> in_off, out_off, d, mul, goff;
  explicit MGate(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = int(ir_in.b[0].mul);
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = float(p.reals("csts")[0]);
    G.cg = float(p.reals("csts")[1]);
    std::vector<int32_t> io, oo, vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      io.push_back(to_i32(ir_in.b[size_t(gg[k])].off, "gate offset"));
      oo.push_back(to_i32(ir_out.b[size_t(gg[k + 1])].off, "gate offset"));
      vd.push_back(2 * ir_in.b[size_t(gg[k])].l + 1);
      vm.push_back(int32_t(ir_in.b[size_t(gg[k])].mul));
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(Eng& E) override {
    if (!E.g.N) return;
    const MBuf<float>& x = E.val(in[0]).data;
    E.run_groups(E.pso("k_gate"), E.NA, 128, 0, L(E.g.N), G, in_off, out_off, d, mul, goff, x, x, E.val(out).data,
                 x, I(0));
  }
  void backward(Eng& E) override {
    if (!E.g.N || !E.val(in[0]).needs_grad) return;
    const MBuf<float>& x = E.val(in[0]).data;
    E.run_groups(E.pso("k_gate"), E.NA, 128, 0, L(E.g.N), G, in_off, out_off, d, mul, goff, x,
                 E.val(out).grad, x, E.val(in[0]).grad, I(1));
  }
};

// NonLinear block's node_div -> add -> gate chain (turbomace.lowering.fuse_nl_gate): in = [m1, rho, res],
// y = gate(m1 / (a rho + b) + res); res_blocks[j] = the gate input block that res block j adds to.
struct MNlGate : MOp {
  Irreps ir_in, ir_out;
  NlGateDev G{};
  std::vector<int64_t> res_blocks, gin;  // gin[k] = gate input block of gated entry k
  MBuf<int32_t> in_off, out_off, d, mul, goff, roff;
  explicit MNlGate(const Params& p) : res_blocks(p.ints("res_blocks")) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = int(ir_in.b[0].mul);
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = float(p.reals("csts")[0]);
    G.cg = float(p.reals("csts")[1]);
    G.a = float(p.f("a"));
    G.b = float(p.f("b"));
    if (ir_in.b[0].l != 0) fail("nl_gate: the first input block must be scalars");
    std::vector<int32_t> io, oo, vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      gin.push_back(gg[k]);
      io.push_back(to_i32(ir_in.b[size_t(gg[k])].off, "nl_gate offset"));
      oo.push_back(to_i32(ir_out.b[size_t(gg[k + 1])].off, "nl_gate offset"));
      vd.push_back(2 * ir_in.b[size_t(gg[k])].l + 1);
      vm.push_back(int32_t(ir_in.b[size_t(gg[k])].mul));
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    for (int64_t rb : res_blocks)
      if (rb < 0 || rb >= int64_t(ir_in.b.size())) fail("nl_gate: res block out of range");
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
    const Irreps& im = E.val(in[0]).ir;
    const Irreps& ir = E.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) fail("nl_gate: input irreps do not match the gate");
    // res row offset of each x block (-1: res does not reach it)
    std::vector<int32_t> rmap(ir_in.b.size(), -1);
    for (size_t j = 0; j < res_blocks.size(); ++j) rmap[size_t(res_blocks[j])] = to_i32(ir.b[j].off, "nl_gate offset");
    G.r0off = rmap[0];
    std::vector<int32_t> ro;
    for (int64_t k : gin) ro.push_back(rmap[size_t(k)]);
    roff.upload(ro);
  }
  void forward(Eng& E) override {
    if (!E.g.N) return;
    E.run_groups(E.pso("k_nl_gate"), E.NA, 128, 0, L(E.g.N), G, in_off, out_off, d, mul, goff, roff,
                 E.val(in[0]).data, E.val(in[1]).data, E.val(in[2]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    MValue& M = E.val(in[0]);
    MValue& Rh = E.val(in[1]);
    MValue& Rs = E.val(in[2]);
    if (!E.g.N || !(M.needs_grad || Rh.needs_grad || Rs.needs_grad)) return;
    NlGateDev g = G;
    g.gm = M.needs_grad;
    g.grho = Rh.needs_grad;
    g.gr = Rs.needs_grad;
    E.run_groups(E.pso("k_nl_gate_bwd"), E.NA, 128, 0, L(E.g.N), g, in_off, out_off, d, mul, goff, roff, M.data,
                 Rh.data, Rs.data, E.val(out).grad, M.needs_grad ? M.grad : E.none_f(),
                 Rh.needs_grad ? Rh.grad : E.none_f(), Rs.needs_grad ? Rs.grad : E.none_f());
  }
};

struct MEdgeSum : MOp {
  int64_t col;
  explicit MEdgeSum(const Params& p) : col(p.i("col")) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void run(Eng& E, bool bwd) {
    MRadial* R = radial_of(E, in[0]);
    const MBuf<float>& go = bwd ? E.val(out).grad : E.val(out).data;
    E.run_1d(E.pso("k_edge_sum", nil, R->quintic), E.NA * 32, L(E.NA), L(R->host.n_out), L(col), R->table, E.g.row_ptr,
             R->loc_idx, R->loc_t, R->loc_ih, go, E.val(out).data, E.val(E.r_id).grad, I(bwd));
  }
  void forward(Eng& E) override;  // after MNodeDiv (its consumer may do this forward)
  bool bwd_done = false;  // set by the consuming node_div when it did this backward (fused, this call only)
  void backward(Eng& E) override {
    if (bwd_done) {
      bwd_done = false;
      return;
    }
    run(E, true);
  }
};

// node_div (density blocks). TM_NODE_DIV=0: the scalar kernels with the block table in a buffer; 1: the
// vectorised kernels (as the CUDA engine's); 2 or unset (the default): also rho's edge_sum forward and
// backward fused into this op's when rho has no other reader and there is no halo.
struct MNodeDiv : MOp {
  float a, b;
  MBuf<int32_t> boff, bw;
  int nb = 0;
  NdBlocksDev vb{};  // vb.nb = 0: the scalar kernels (TM_NODE_DIV=0, more than kMax blocks, or a width not a multiple of 4)
  explicit MNodeDiv(const Params& p) : a(float(p.f("a"))), b(float(p.f("b"))) {}
  static int mode() {
    static const int m = [] {
      const char* v = std::getenv("TM_NODE_DIV");
      return v && std::string(v) == "0" ? 0 : v && std::string(v) == "1" ? 1 : 2;
    }();
    return m;
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
    std::vector<int32_t> o, w;
    const Irreps& ir = E.val(in[0]).ir;
    for (size_t k = 0; k < ir.b.size(); ++k) {
      o.push_back(to_i32(ir.b[k].off, "node_div offset"));
      w.push_back(to_i32(ir.block_dim(int(k)), "node_div width"));
    }
    nb = int(o.size());
    boff.upload(o);
    bw.upload(w);
    vb = NdBlocksDev{};
    bool ok = mode() > 0 && nb <= NdBlocksDev::kMax;
    for (int k = 0; ok && k < nb; ++k) ok = o[size_t(k)] % 4 == 0 && w[size_t(k)] % 4 == 0;
    if (ok) {
      vb.nb = nb;
      for (int k = 0; k < nb; ++k) {
        vb.off[k] = o[size_t(k)] / 4;
        vb.w[k] = w[size_t(k)] / 4;
      }
    }
  }
  template <class T>
  static bool al(const MBuf<T>& m) { return m.off % 16 == 0; }
  // rho's producer when its forward and backward can run inside this op's: TM_NODE_DIV unset or 2, the vectorised
  // kernels, rho made by an edge_sum and read by no other op, and no halo (whose rows per op and exchanges assume
  // the ops run separately)
  MEdgeSum* fused_edge_sum(Eng& E) {
    if (mode() != 2 || !vb.nb || E.halo.on || !al(E.val(in[0]).data) || !al(E.val(out).data)) return nullptr;
    MEdgeSum* es = nullptr;
    int uses = 0;
    for (auto& op : E.ops) {
      if (op->out == in[1]) es = dynamic_cast<MEdgeSum*>(op.get());
      for (int v : op->in) uses += v == in[1];
    }
    return uses == 1 ? es : nullptr;
  }
  void forward(Eng& E) override {
    if (!E.g.N) return;
    const MValue& X = E.val(in[0]);
    MValue& Y = E.val(out);
    if (vb.nb && al(X.data) && al(Y.data)) {
      if (MEdgeSum* es = fused_edge_sum(E)) {
        MRadial* R = radial_of(E, es->in[0]);
        // one simdgroup per node: the edge sum is a simdgroup's work, and wider groups leave threads idle (with 128
        // threads slower than the vectorised kernel)
        E.run_groups(E.pso("k_node_div_es_v", nil, R->quintic), E.NA, 32, 0, L(E.g.N), vb, a, b, E.val(in[1]).data, X.data, Y.data,
                     L(R->host.n_out), L(es->col), R->table, E.g.row_ptr, R->loc_idx, R->loc_t);
        return;
      }
      E.run_groups(E.pso("k_node_div_v"), E.NA, 128, 0, L(E.g.N), vb, a, b, E.val(in[1]).data, X.data, Y.data);
      return;
    }
    E.run_groups(E.pso("k_node_div"), E.NA, 128, 0, L(E.g.N), I(nb), boff, bw, a, b, E.val(in[1]).data, X.data,
                 Y.data);
  }
  void backward(Eng& E) override {
    if (!E.g.N) return;
    MValue& X = E.val(in[0]);
    MValue& Rho = E.val(in[1]);
    MValue& Y = E.val(out);
    if (vb.nb && al(Y.data) && al(Y.grad) && (!X.needs_grad || al(X.grad))) {
      MEdgeSum* es = Rho.needs_grad ? fused_edge_sum(E) : nullptr;
      if (es) {
        MRadial* R = radial_of(E, es->in[0]);
        E.run_groups(E.pso("k_node_div_bwd_v", nil, R->quintic), E.NA, 128, 0, L(E.g.N), vb, a, b, Rho.data, Y.data, Y.grad,
                     X.needs_grad ? X.grad : E.none_f(), Rho.grad, I(X.needs_grad), I(1), I(1), L(R->host.n_out),
                     L(es->col), R->table, E.g.row_ptr, R->loc_idx, R->loc_t, R->loc_ih, E.val(E.r_id).grad);
        es->bwd_done = true;
        return;
      }
      E.run_groups(E.pso("k_node_div_bwd_v"), E.NA, 128, 0, L(E.g.N), vb, a, b, Rho.data, Y.data, Y.grad,
                   X.needs_grad ? X.grad : E.none_f(), Rho.needs_grad ? Rho.grad : E.none_f(), I(X.needs_grad),
                   I(Rho.needs_grad), I(0), L(0), L(0), E.none_f(), E.none, E.none, E.none_f(), E.none_f(),
                   E.none_f());
      return;
    }
    E.run_groups(E.pso("k_node_div_bwd"), E.NA, 128, 0, L(E.g.N), I(nb), boff, bw, a, b, Rho.data, Y.data, Y.grad,
                 X.needs_grad ? X.grad : E.none_f(), Rho.needs_grad ? Rho.grad : E.none_f(), I(X.needs_grad),
                 I(Rho.needs_grad));
  }
};

void MEdgeSum::forward(Eng& E) {
  bwd_done = false;
  for (auto& op : E.ops)  // the consuming node_div computes rho itself (TM_NODE_DIV=2)
    if (auto* nd = dynamic_cast<MNodeDiv*>(op.get()); nd && nd->in[1] == out && nd->fused_edge_sum(E) == this) return;
  run(E, false);
}

struct MZbl : MOp {
  ZblDev z{};
  MBuf<float> radii, Z;
  explicit MZbl(const Params& p) {
    const auto& c = p.reals("c");
    for (int k = 0; k < 4; ++k) z.c[k] = float(c[size_t(k)]);
    z.p = int(p.i("p"));
    z.a_exp = float(p.f("a_exp"));
    z.a_pref = float(p.f("a_prefactor"));
    radii.upload(p.reals("radii"));
    Z.upload(p.reals("Z"));
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    z.r_cut = float(E.r_max);
  }
  void run(Eng& E, bool bwd) {
    const MBuf<float>& go = bwd ? E.val(out).grad : E.val(out).data;
    E.run_1d(E.pso("k_zbl"), E.NA * 32, L(E.NA), z, radii, Z, E.g.row_ptr, E.g.sender, E.g.species,
             E.val(E.r_id).data, go, E.val(out).data, E.val(E.r_id).grad, I(bwd));
  }
  void forward(Eng& E) override { run(E, false); }
  void backward(Eng& E) override { run(E, true); }
};

struct MEnergy : MOp {
  float scale;
  double shift;
  int64_t n_scaled;
  std::vector<double> e0;
  explicit MEnergy(const Params& p)
      : scale(float(p.f("scale"))), shift(p.f("shift")), n_scaled(p.i("n_scaled")), e0(p.reals("e0")) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    E.energy_offsets.resize(e0.size());
    std::vector<float> hi(e0.size()), lo(e0.size());
    for (size_t k = 0; k < e0.size(); ++k) {
      E.energy_offsets[k] = e0[k] + shift;
      hi[k] = float(E.energy_offsets[k]);
      lo[k] = float(E.energy_offsets[k] - double(hi[k]));
    }
    E.energy_offset_hi.upload(hi);
    E.energy_offset_lo.upload(lo);
  }
  void forward(Eng& E) override {
    const int64_t N = E.NA;  // skipped ghost rows carry no energy (zero)
    const MBuf<float>& o = E.val(out).data;
    E.zero(o, 0, E.g.N);
    for (int64_t k = 0; k < n_scaled; ++k) E.run_1d(E.pso("k_axpy"), N, L(N), scale, E.val(in[size_t(k)]).data, o);
    for (size_t k = size_t(n_scaled); k < in.size(); ++k)
      E.run_1d(E.pso("k_axpy"), N, L(N), F(1.0), E.val(in[k]).data, o);
  }
  void backward(Eng& E) override {
    const int64_t N = E.NA;
    for (size_t k = 0; k < in.size(); ++k)
      if (E.val(in[k]).needs_grad)
        E.run_1d(E.pso("k_axpy"), N, L(N), int64_t(k) < n_scaled ? scale : 1.0f, E.val(out).grad, E.val(in[k]).grad);
  }
};

constexpr size_t kHeBudget = size_t(1) << 30;  // bytes of per-edge dE/dh the fused backward may keep
// The fused convolution backward (default; TM_FUSE=0: off, read when a layer's kernels are built): the receiver
// pass also stores dE/dh per edge, so the sender pass sums those instead of gathering dE/dout of every receiver (40
// values per edge and channel in the second layer of MACE-MPA-0, against 4 stored). Above kHeBudget bytes of
// per-edge values the sender pass gathers. TM_TEST_METAL_HE_BUDGET (bytes) lowers the budget, for tests.
inline size_t conv_he_budget() {
  const char* v = std::getenv("TM_TEST_METAL_HE_BUDGET");
  return v && *v ? size_t(std::strtoull(v, nullptr, 10)) : kHeBudget;
}

struct MConv : MOp {
  ConvOp host;
  ConvDev c{};
  MBuf<int32_t> itab;
  MBuf<float> ftab;
  int threads = 32;
  id<MTLLibrary> jit = nil;  // model-specialised kernels; nil = generic kernels
  bool jit_tried = false;
  bool jit_wm = false;  // jit was generated for materialised weights (the attention block's edge_mlp output)
  std::vector<int32_t> it;  // tables under construction
  std::vector<float> ft;

  template <class V>
  int addi(const V& v) {
    const int off = int(it.size());
    for (auto x : v) it.push_back(int32_t(x));
    return off;
  }
  template <class V>
  int addf(const V& v) {
    const int off = int(ft.size());
    for (auto x : v) ft.push_back(float(x));
    return off;
  }

  explicit MConv(const Params& p) : host(p) {
    std::vector<int32_t> vin, vout, vw, vd1, vd2, vsh, vq0{0}, vM, vm1, vm2, vib, vibd;
    std::vector<float> vcg;
    for (const auto& I_ : host.ins) {
      vin.push_back(to_i32(host.ir_in.b[size_t(I_.in_block)].off, "conv offset"));
      vout.push_back(to_i32(host.ir_out.b[size_t(I_.out_block)].off, "conv offset"));
      vw.push_back(to_i32(I_.w_off, "conv weight column"));
      vd1.push_back(2 * host.ir_in.b[size_t(I_.in_block)].l + 1);
      vd2.push_back(2 * host.ir_out.b[size_t(I_.out_block)].l + 1);
      vsh.push_back(I_.sh_off);
      for (size_t q = 0; q < I_.cg.size(); ++q) {
        vM.push_back(I_.M[q]);
        vm1.push_back(I_.m1[q]);
        vm2.push_back(I_.m2[q]);
        vcg.push_back(float(I_.cg[q]));
      }
      vq0.push_back(int32_t(vcg.size()));
    }
    for (auto& B : host.ir_in.b) {
      vib.push_back(to_i32(B.off, "conv offset"));
      vibd.push_back(2 * B.l + 1);
    }
    for (auto& B : host.ir_out.b)
      if (B.mul != host.C) fail("conv: non-uniform channel count");
    c.n_ins = int(host.ins.size());
    c.C = int(host.C);
    c.o_in_off = addi(vin); c.o_out_off = addi(vout); c.o_wcol = addi(vw); c.o_d1 = addi(vd1); c.o_d2 = addi(vd2);
    c.o_sh_off = addi(vsh); c.o_q0 = addi(vq0); c.o_eM = addi(vM); c.o_em1 = addi(vm1); c.o_em2 = addi(vm2);
    c.f_ecg = addf(vcg);
    c.n_in_blk = int(vib.size());
    c.o_ib_off = addi(vib); c.o_ib_d = addi(vibd);
    c.in_dim = to_i32(host.ir_in.dim, "conv input width");
    build_T_tables();
    itab.upload(it);
    ftab.upload(ft);
    it.clear(); it.shrink_to_fit();
    ft.clear(); ft.shrink_to_fit();
    threads = pow2_at_least(c.C);
    if (threads > 1024) fail("conv: more than 1024 channels");
  }

  // Pack the host convolution's pair schedule into the Metal integer/float tables.
  void build_T_tables() {
    const auto p = detail::pack_conv_schedule<float>(host);
    c.nT = p.nT; c.nco = p.nco; c.nci = p.nci; c.slabs = p.slabs;
    c.o_tptr = addi(p.tptr); c.o_pm2 = addi(p.pm2); c.f_pcg = addf(p.pcg);
    c.o_tm1 = addi(p.tm1);
    c.o_sk_ptr = addi(p.sk); c.o_sm1 = addi(p.sm1); c.o_sg_ptr = addi(p.sg); c.o_sord_t = addi(p.sord_t);
    c.o_sord_M = addi(p.sord_M);
    c.o_comp_ptr = addi(p.comp_ptr); c.o_grp_k = addi(p.grp_k); c.o_grp_t0 = addi(p.grp_t0); c.o_grp_t1 = addi(p.grp_t1);
    c.o_ic_off = addi(p.ic_off); c.o_ic_d = addi(p.ic_d); c.o_ic_m = addi(p.ic_m);
    c.o_oc_off = addi(p.oc_off); c.o_oc_d = addi(p.oc_d); c.o_oc_m = addi(p.oc_m);
  }

  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  size_t sh_fwd() const {
    return sizeof(float) * (size_t(c.nco) * 32 + 2 * size_t(c.nT) + size_t(c.nci) * 32 + size_t(c.n_ins) * 32);
  }
  size_t sh_send_blk() const { return sizeof(float) * (size_t(c.in_dim) + 2 * size_t(c.nT)); }
  size_t sh_send() const {
    return sizeof(float) * (4 * (2 * size_t(c.nT) + size_t(c.n_ins) * 32) + 4 * size_t(c.nci) * 32);
  }
  size_t sh_recv(int nY) const { return sizeof(float) * size_t(nY + 1) * size_t(threads + 2 * (threads / 32)); }
  void prepare(Eng& E) override {
    if (env_flag("TM_DEBUG") && !jit_tried) {
      size_t q = 0;
      for (const auto& I_ : host.ins) q += I_.cg.size();
      fprintf(stderr, "metal conv: %d paths, %zu CG entries, %d (M,m1) pairs, C=%d, in comps %d, out comps %d\n", c.n_ins, q,
              c.nT, c.C, c.nci, c.nco);
    }
    if (!jit_tried) {
      jit_tried = true;
      // materialised weights (no radial provider) get their own variant; TM_METAL_CONV_WM=0: generic kernels (A/B)
      const bool wm = !E.val(in[2]).provider;
      fuse = env_on("TM_FUSE") && !wm;
      if (env_on("TM_JIT") && (!wm || env_on("TM_METAL_CONV_WM"))) {
        try {
          auto src = metal_src::gen_conv_src(host, int(E.val(E.Y_id).cols), fuse, wm);
          jit_wm = wm;
          // Exercise the real compiler error and generic fallback once at model preparation.
          if (env_flag("TM_TEST_METAL_CONV_COMPILE_FAILURE")) src += "\n#error forced convolution compile failure\n";
          jit = E.compile(src, "specialised convolution", env_on("TM_FASTMATH"));
          if (wm && env_flag("TM_DEBUG")) fprintf(stderr, "metal conv: specialised kernels for materialised weights\n");
        } catch (const std::exception& ex) {
          fprintf(stderr, "turbomace: %s\n", ex.what());
          E.notify("a convolution layer could not use the model-specialised Metal kernels (see the message on "
                   "standard error): using the generic Metal kernels, which are several times slower");
        }
      }
    }
    // The generic kernels keep a per-channel column per node in threadgroup memory and only run without the
    // specialised ones, which reduce in registers: a 1024-channel layer (MACE-OMOL-0) fits only those.
    if (jit) return;
    const char* why = " (the model-specialised kernels, which need less, are unavailable: TM_JIT=0 or a compile failure)";
    if (sh_fwd() > E.max_tg_mem)
      fail("conv: the forward kernel needs " + std::to_string(sh_fwd()) + " bytes of threadgroup memory (limit " +
           std::to_string(E.max_tg_mem) + ")" + why);
    if (std::min(sh_send(), sh_send_blk()) > E.max_tg_mem)
      fail(std::string("conv: the sender kernels exceed the threadgroup memory") + why);
    if (sh_recv(int(E.val(E.Y_id).cols)) > E.max_tg_mem)
      fail("conv: the receiver kernel needs " + std::to_string(sh_recv(int(E.val(E.Y_id).cols))) +
           " bytes of threadgroup memory (limit " + std::to_string(E.max_tg_mem) + ")" + why);
  }
  bool recv_slices_reported = false;
  bool fuse = false;  // the specialised receiver pass can store dE/dh per edge (see kHeBudget)
  int send_reported = -1;  // TM_DEBUG: the sender pass last reported (0 gathers, 1 sums per-edge dE/dh)
  int64_t sh_recv_jit(int nY, int tg) const { return int64_t(sizeof(float)) * 2 * (nY + 1) * (tg / 32); }
  // The specialised receiver pass over channel slices of at most the pipeline's thread limit (a power of two),
  // in order: a single dispatch whenever the limit admits every channel.
  template <class... A>
  void run_recv_jit(Eng& E, bool quintic, int64_t groups, int nY, const A&... a) {
    auto p = E.pso("conv_recv_jit", jit, quintic);
    // TM_TEST_METAL_RECV_THREADS caps the slice (tests: several slices on a small model)
    size_t cap = [p maxTotalThreadsPerThreadgroup];
    if (const char* v = std::getenv("TM_TEST_METAL_RECV_THREADS")) cap = std::min(cap, size_t(std::max(32, std::atoi(v))));
    int tg = threads;
    while (tg > 32 && size_t(tg) > cap) tg /= 2;
    if (env_flag("TM_DEBUG") && !recv_slices_reported) {
      recv_slices_reported = true;
      fprintf(stderr, "metal conv: receiver pass in %d channel slice(s) of %d threads (C=%d, pipeline limit %zu)\n",
              (c.C + tg - 1) / tg, tg, c.C, size_t([p maxTotalThreadsPerThreadgroup]));
    }
    for (int u0 = 0; u0 < c.C; u0 += tg) E.run_groups(p, groups, tg, size_t(sh_recv_jit(nY, tg)), a..., I(u0));
  }

  // weights come from the spline table (per-edge location) or from a materialised edge value (Att block)
  void run_fwd(Eng& E) {
    MValue& Wv = E.val(in[2]);
    ConvDev cc = c;
    MRadial* R = Wv.provider ? radial_of(E, in[2]) : nullptr;
    cc.use_wm = R ? 0 : 1;
    cc.wstride = R ? 0 : int(Wv.cols);
    const MValue& Yv = E.val(in[1]);
    if (jit && R) {
      E.run_1d(E.pso("conv_fwd_jit", jit, R->quintic), E.NA * c.slabs * 32, L(E.g.N), I(c.C), L(R->host.n_out), R->table,
               E.g.row_ptr, E.g.sender, R->loc_idx, R->loc_t, Yv.data, E.val(in[0]).data, E.val(out).data);
      return;
    }
    if (jit && jit_wm) {  // materialised weights: Wm in the table slot, its row stride as n_out
      E.run_1d(E.pso("conv_fwd_jit", jit), E.NA * c.slabs * 32, L(E.g.N), I(c.C), L(Wv.cols), Wv.data, E.g.row_ptr,
               E.g.sender, E.none, E.none_f(), Yv.data, E.val(in[0]).data, E.val(out).data);
      return;
    }
    E.run_groups(E.pso("k_conv_fwd", nil, R && R->quintic), E.NA * c.slabs, 128, sh_fwd(), L(E.g.N), cc, itab, ftab,
                 R ? R->table : E.none_f(), L(R ? R->host.n_out : 0), E.g.row_ptr, E.g.sender,
                 R ? R->loc_idx : E.none, R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data,
                 I(Yv.cols), E.val(in[0]).data, E.val(out).data);
  }
  void forward(Eng& E) override {
    if (E.g.N == 0) return;
    run_fwd(E);
  }
  void backward(Eng& E) override {
    if (E.g.N == 0) return;
    MValue& Hv = E.val(in[0]);
    MValue& Yv = E.val(in[1]);
    MValue& Wv = E.val(in[2]);
    const int nY = int(Yv.cols);
    MRadial* R = Wv.provider ? radial_of(E, in[2]) : nullptr;
    ConvDev cc = c;
    cc.use_wm = R ? 0 : 1;
    cc.wstride = R ? 0 : int(Wv.cols);
    cc.J = int(std::max<int64_t>(1, std::min<int64_t>(8, (256 + E.g.N - 1) / E.g.N)));
    if (const char* jv = std::getenv("TM_RECV_J")) cc.J = std::max(1, std::atoi(jv));
    const MBuf<float>& tbl = R ? R->table : E.none_f();
    const int64_t n_out = R ? R->host.n_out : 0;
    // the receiver passes cover the active rows (E.NA: skipped ghosts receive no edges); the sender passes, which
    // write the input gradient of every sender, cover all N rows (ghosts are senders, their rows go back to their
    // owners through the halo)
    if (jit && R) {
      // The receiver pass also stores dE/dh per edge, so the sender pass is a plain sum that reads neither the
      // spline table nor dE/dout again (unless the per-edge buffer would exceed the budget).
      const int64_t he_elems = E.g.E * c.nci * int64_t(c.C);
      const bool use_he = Hv.needs_grad && fuse && size_t(he_elems) * sizeof(float) <= conv_he_budget();
      if (Hv.needs_grad && env_flag("TM_DEBUG") && send_reported != int(use_he)) {
        send_reported = int(use_he);
        if (use_he)
          fprintf(stderr, "metal conv: sender pass sums the per-edge dE/dh (%lld MB)\n",
                  (long long)(size_t(he_elems) * sizeof(float) >> 20));
        else
          fprintf(stderr, "metal conv: sender pass gathers dE/dout\n");
      }
      if (use_he) E.he.ensure(size_t(he_elems));
      run_recv_jit(E, R->quintic, E.NA * cc.J, nY, L(E.g.N), I(c.C), I(cc.J), L(n_out), tbl, E.g.row_ptr, E.g.sender, R->loc_idx,
                   R->loc_t, R->loc_ih, Yv.data, Hv.data, E.val(out).grad, Yv.grad, E.val(E.r_id).grad,
                   use_he ? E.he : E.none_f(), I(use_he));
      E.mark("conv receiver pass");
      if (use_he)
        E.run_1d(E.pso("k_conv_gather_he"), E.g.N * c.slabs * 32, L(E.g.N), cc, itab, E.g.send_ptr, E.g.send_edges,
                 R->loc_idx, E.he, Hv.grad);
      else if (Hv.needs_grad)
        E.run_1d(E.pso("conv_send_jit", jit, R->quintic), E.g.N * c.slabs * 32, L(E.g.N), I(c.C), L(n_out), tbl, E.g.send_ptr,
                 E.g.send_edges, E.g.receiver, R->loc_idx, R->loc_t, Yv.data, E.val(out).grad, Hv.grad);
      E.mark("conv sender pass");
      return;
    }
    if (jit && jit_wm) {  // materialised weights: dE/dWm through the gr slot when Wm needs a gradient
      const bool gw = Wv.needs_grad;
      run_recv_jit(E, false, E.NA * cc.J, nY, L(E.g.N), I(c.C), I(cc.J), L(Wv.cols), Wv.data, E.g.row_ptr, E.g.sender,
                   E.none, E.none_f(), E.none_f(), Yv.data, Hv.data, E.val(out).grad, Yv.grad,
                   gw ? Wv.grad : E.none_f(), E.none_f(), I(gw));
      E.mark("conv receiver pass");
      if (Hv.needs_grad)
        E.run_1d(E.pso("conv_send_jit", jit), E.g.N * c.slabs * 32, L(E.g.N), I(c.C), L(Wv.cols), Wv.data,
                 E.g.send_ptr, E.g.send_edges, E.g.receiver, E.none, E.none_f(), Yv.data, E.val(out).grad, Hv.grad);
      E.mark("conv sender pass");
      return;
    }
    E.run_groups(E.pso("k_conv_bwd_recv", nil, R && R->quintic), E.NA * cc.J, threads, sh_recv(nY), L(E.g.N), cc, itab, ftab, tbl,
                 L(n_out), E.g.row_ptr, E.g.sender, R ? R->loc_idx : E.none, R ? R->loc_t : E.none_f(),
                 R ? R->loc_ih : E.none_f(), R ? E.none_f() : Wv.data,
                 (!R && Wv.needs_grad) ? Wv.grad : E.none_f(), I(!R && Wv.needs_grad), Yv.data, I(nY), Hv.data,
                 E.val(out).grad, Yv.grad, E.val(E.r_id).grad);
    if (!Hv.needs_grad) return;
    const bool blk = E.g.N >= 160 ? sh_send_blk() <= E.max_tg_mem : sh_send() > E.max_tg_mem;
    if (blk)
      E.run_groups(E.pso("k_conv_bwd_send_blk", nil, R && R->quintic), E.g.N, threads, sh_send_blk(), L(E.g.N), cc, itab, ftab, tbl,
                   L(n_out), E.g.send_ptr, E.g.send_edges, E.g.receiver, R ? R->loc_idx : E.none,
                   R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data, I(nY), E.val(out).grad, Hv.grad);
    else
      E.run_groups(E.pso("k_conv_bwd_send", nil, R && R->quintic), E.g.N * c.slabs, 128, sh_send(), L(E.g.N), cc, itab, ftab, tbl,
                   L(n_out), E.g.send_ptr, E.g.send_edges, E.g.receiver, R ? R->loc_idx : E.none,
                   R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data, I(nY), E.val(out).grad, Hv.grad);
  }
};

struct MSymcon : MOp {
  SymconOp host;
  SymDev d{};
  MBuf<int32_t> comp_off, comp_d, comp_m, el_slot;
  struct Blk {
    SymBlockDev dev{};
    MBuf<int32_t> parent, last, pM, pmono;
    MBuf<float> coef;
    MBuf<float> coef_jit;  // the coefficients in the order the specialised kernels consume them
  };
  std::vector<Blk> blks;
  int threads = 32;
  id<MTLLibrary> lib = nil;
  id<MTLLibrary> jit = nil;  // monomials and entries baked in; nil = generic kernels
  bool jit_tried = false;
  MBuf<int32_t> tile_start, tile_n;  // slot-uniform tiles of up to kSymTile atoms for the specialised kernels
  int n_tiles = 0;
  int64_t tiles_epoch = -1, tiles_rows = -1;  // the graph epoch and active rows (E.NA) of the tiles
  explicit MSymcon(const Params& p) : host(p) {
    std::vector<int32_t> co, cd;
    for (int i = 0; i < host.n_comp; ++i) {
      co.push_back(to_i32(host.ir_in.b[size_t(host.comp_block[size_t(i)])].off, "symcon offset"));
      cd.push_back(2 * host.ir_in.b[size_t(host.comp_block[size_t(i)])].l + 1);
    }
    comp_off.upload(co);
    comp_d.upload(cd);
    comp_m.upload(host.comp_m);
    d.C = int(host.C);
    d.n_comp = int(host.n_comp);
    d.agnostic = host.agnostic;
    threads = pow2_at_least(d.C);
    if (threads > 1024) fail("symcon: more than 1024 channels");
    blks.resize(host.blocks.size());
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  void prepare(Eng& E) override {
    host.prepare_coefs(E.n_elements, E.present);
    el_slot.upload(host.el_slot);
    int max_store = 1, max_d = 1;
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      Blk& K = blks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      K.parent.upload(B.parent);
      K.last.upload(B.last);
      K.pM.upload(B.pM);
      K.pmono.upload(B.pmono);
      K.coef.upload(B.coef);
      K.dev.L = B.L;
      K.dev.n_store = n_store;
      K.dev.P = to_i32(int64_t(B.pM.size()), "symcon entries");
      K.dev.out_off = to_i32(host.ir_out.b[b].off, "symcon offset");
      max_store = std::max(max_store, n_store);
      max_d = std::max(max_d, 2 * B.L + 1);
    }
    std::ostringstream s;
    s << "#include <metal_stdlib>\nusing namespace metal;\ntypedef float fp;\n#define SYM_NCOMP " << std::max(1, d.n_comp)
      << "\n#define SYM_NSTORE " << max_store << "\n#define SYM_MAXD " << max_d << "\n"
      << metal_src::kSymcon;
    lib = E.compile(s.str(), "symmetric contraction");
    if (!jit_tried) {
      jit_tried = true;
      build_jit(E);
    }
    if (jit) permute_coefficients();  // the coefficients change with the present elements
  }
  // tiles of up to kSymTile consecutive active atoms that share an element (atoms are sorted by element)
  void build_tiles(Eng& E) {
    if (tiles_epoch == E.epoch && tiles_rows == E.NA) return;
    std::vector<int32_t> ts, tn;
    for (const ElemRange& r : elem_ranges(E))
      for (int64_t a = r.a; a < r.b; a += metal_src::kSymTile) {
        ts.push_back(int32_t(a));
        tn.push_back(int32_t(std::min<int64_t>(metal_src::kSymTile, r.b - a)));
      }
    n_tiles = int(ts.size());
    tile_start = MBuf<int32_t>{};  // a new buffer: an earlier command buffer may still read the old one
    tile_n = MBuf<int32_t>{};
    tile_start.upload(ts.empty() ? std::vector<int32_t>{0} : ts);
    tile_n.upload(tn.empty() ? std::vector<int32_t>{0} : tn);
    tiles_epoch = E.epoch;
    tiles_rows = E.NA;
  }
  void run_jit(Eng& E, id<MTLComputePipelineState> pj, bool bwd) {
    if (n_tiles == 0) return;  // no active rows (a rank that holds only ghosts)
    auto e = E.encoder();
    [e setComputePipelineState:pj];
    int i = 0;
    set_arg(e, i++, L(E.g.N)); set_arg(e, i++, I(d.C)); set_arg(e, i++, E.g.species); set_arg(e, i++, el_slot);
    set_arg(e, i++, tile_start); set_arg(e, i++, tile_n); set_arg(e, i++, E.val(in[0]).data);
    set_arg(e, i++, bwd ? E.val(out).grad : E.val(out).data);
    for (auto& K : blks) set_arg(e, i++, K.coef_jit);
    if (bwd) set_arg(e, i++, E.val(in[0]).grad);
    const int slabs = (d.C + 31) / 32;
    [e setThreadgroupMemoryLength:size_t(2 * metal_src::kSymChunk * 32) * sizeof(float) atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(n_tiles) * NSUInteger(slabs), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NSUInteger(metal_src::kSymTile) * 32, 1, 1)];
  }
  // coefficient table in the consumption order of the specialised kernels: [slot][rank][C]
  void permute_coefficients() {
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      const std::vector<int> order = metal_src::sym_entry_order(B);
      const size_t P = B.pM.size(), C = size_t(d.C);
      if (P == 0 || B.coef.empty()) continue;
      const size_t n_slots = B.coef.size() / (P * C);
      blks[b].coef_jit.ensure(B.coef.size());
      float* dst = blks[b].coef_jit.p();
      for (size_t sl = 0; sl < n_slots; ++sl)
        for (size_t k = 0; k < P; ++k)
          for (size_t u = 0; u < C; ++u) dst[(sl * P + k) * C + u] = float(B.coef[(sl * P + size_t(order[k])) * C + u]);
    }
  }
  void build_jit(Eng& E) {
    if (!env_on("TM_JIT")) return;
    // keep the generated code small: very large monomial sets use the generic kernels
    size_t total = 0;
    bool small = host.n_comp <= 64 && host.blocks.size() <= 16;
    for (const auto& B : host.blocks) {
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      if (n_store > 160 || B.pM.size() > 1500) small = false;
      total += B.pM.size() + size_t(n_store);
    }
    if (env_flag("TM_DEBUG"))
      for (const auto& B : host.blocks) {
        int ns = 0;
        for (auto pr : B.parent) ns = std::max(ns, pr + 1);
        fprintf(stderr, "metal symcon block: L=%d entries=%zu monomials=%zu stored=%d\n", B.L, B.pM.size(), B.parent.size(), ns);
      }
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "metal symcon: %d components, %zu blocks, %zu entries+stored in total, specialised: %s\n", int(host.n_comp),
              host.blocks.size(), total, (small && total <= 4000) ? "yes" : "no");
    if (!small || total > 4000) {
      E.notify("the symmetric contraction of this model is too large for the model-specialised Metal kernels "
               "(limits: 160 stored monomials, 1500 entries per block, 64 input components, 4000 in total): "
               "using the generic Metal kernels, which are much slower");
      return;
    }
    try {
      jit = E.compile(metal_src::gen_symcon_src(host), "specialised symmetric contraction", env_on("TM_FASTMATH"));
    } catch (const std::exception& ex) {
      fprintf(stderr, "turbomace: %s\n", ex.what());
      E.notify("the symmetric contraction could not use the model-specialised Metal kernels (see the message on "
               "standard error): using the generic Metal kernels, which are much slower");
    }
  }
  void forward(Eng& E) override {
    if (E.g.N == 0) return;
    if (jit) {
      build_tiles(E);
      for (size_t b = 0; b < blks.size(); ++b) run_jit(E, E.pso("symcon_fwd_jit_b" + std::to_string(b), jit), false);
      return;
    }
    auto p = E.pso("k_symcon_fwd", lib);
    for (auto& K : blks)
      E.run_groups(p, E.NA, threads, 0, L(E.g.N), d, K.dev, comp_off, comp_d, comp_m, el_slot, E.g.species,
                   K.parent, K.last, K.pM, K.pmono, K.coef, E.val(in[0]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    if (E.g.N == 0 || !E.val(in[0]).needs_grad) return;
    if (jit) {
      build_tiles(E);
      for (size_t b = 0; b < blks.size(); ++b) run_jit(E, E.pso("symcon_bwd_jit_b" + std::to_string(b), jit), true);
      return;
    }
    auto p = E.pso("k_symcon_bwd", lib);
    for (auto& K : blks)
      E.run_groups(p, E.NA, threads, 0, L(E.g.N), d, K.dev, comp_off, comp_d, comp_m, el_slot, E.g.species,
                   K.parent, K.last, K.pM, K.pmono, K.coef, E.val(in[0]).data, E.val(out).grad,
                   E.val(in[0]).grad);
  }
};

struct MEdgeMlp : MOp {
  RadialOp host;  // basis parameters
  BasisDev B{};
  MBuf<float> bw, radii;
  std::vector<MBuf<float>> W;
  std::vector<int64_t> width;
  std::vector<int> act;
  std::vector<float> cst;
  int64_t nb, K;
  float r_max;
  MBuf<float> F_, dF, cut, dcut, G, Gp, gF, HM;
  bool lean = false;  // the last forward wrote R with one GEMM from the masked last hidden layer
  std::vector<MBuf<float>> Z, Hs;
  explicit MEdgeMlp(const Params& p) : host(p) {
    nb = host.n_basis;
    K = p.i("n_out");
    r_max = float(p.f("r_max"));
    const auto& a = p.ints("mlp_acts");
    const auto& cs = p.reals("mlp_csts");
    for (size_t j = 0; j < a.size(); ++j) {
      const std::string key = j == 0 ? "w_r" : "w" + std::to_string(j);
      MBuf<float> w;
      w.upload(p.reals(key));
      W.push_back(std::move(w));
      width.push_back(p.shape.at(key)[1]);
      act.push_back(int(a[j]));
      cst.push_back(float(cs[j]));
    }
    Z.resize(W.size());
    Hs.resize(W.size());
    bw.upload(host.bw.empty() ? std::vector<double>{0.0} : host.bw);
    radii.upload(host.radii.empty() ? std::vector<double>{0.0} : host.radii);
    B.basis = host.basis; B.n_basis = int(nb); B.cut_p = host.cut_p; B.transform = host.transform;
    B.apply_cutoff = host.apply_cutoff; B.prefactor = float(host.prefactor); B.gcoeff = float(host.gcoeff);
    B.cut_rmax = float(host.cut_rmax); B.tq = float(host.tq); B.tp = float(host.tp); B.ta = float(host.ta);
    B.talpha = float(host.talpha);
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::Edge;
    E.val(out).cols = K;
  }
  int64_t workspace_bytes() const override {  // the per-edge activations and features (sized by every call)
    int64_t b = F_.bytes() + dF.bytes() + cut.bytes() + dcut.bytes() + G.bytes() + Gp.bytes() + gF.bytes() + HM.bytes();
    for (const auto& z : Z) b += z.bytes();
    for (const auto& h : Hs) b += h.bytes();
    return b;
  }
  void release_workspace() override {
    for (MBuf<float>* m : {&F_, &dF, &cut, &dcut, &G, &Gp, &gF, &HM}) m->release();
    for (auto& z : Z) z.release();
    for (auto& h : Hs) h.release();
  }
  void forward(Eng& E) override {
    const int64_t Ne = E.g.E;
    if (Ne == 0) return;
    F_.ensure(size_t(Ne * nb)); dF.ensure(size_t(Ne * nb)); cut.ensure(size_t(Ne)); dcut.ensure(size_t(Ne));
    E.run_1d(E.pso("k_mlp_feats"), Ne, L(Ne), B, bw, radii, E.g.sender, E.g.receiver, E.g.species,
             E.val(E.r_id).data, F_, dF, cut, dcut);
    const size_t Lr = W.size();
    Z[0].ensure(size_t(Ne * width[0]));
    E.gemm(false, false, Ne, width[0], nb, 1.0f, at(F_), nb, at(W[0]), width[0], 0.0f, at(Z[0]), width[0]);
    E.run_1d(E.pso("k_mlp_addnodes"), Ne * width[0], L(Ne), L(width[0]), E.g.sender, E.g.receiver,
             E.val(in[1]).data, E.val(in[2]).data, Z[0]);
    // lean (TM_METAL_MLP_LEAN=0: the previous passes, A/B): with a linear last layer, R = m * (H W) =
    // (m H) W, so the cutoff mask goes on the last hidden layer and the GEMM writes R directly: no [E, K] copy,
    // mask pass or (backward) per-edge K-wide reduction
    lean = Lr >= 2 && act[Lr - 1] < 0 && width[Lr - 1] == K && env_on("TM_METAL_MLP_LEAN");
    for (size_t j = 0; j < Lr; ++j) {
      if (lean && j + 1 == Lr) break;
      const int64_t n = Ne * width[j];
      Hs[j].ensure(size_t(n));
      if (act[j] >= 0) {
        E.run_1d(E.pso("k_act"), n, L(n), I(act[j]), cst[j], Z[j], Hs[j]);
      } else {  // identity: y = 1 * x
        E.run_1d(E.pso("k_act"), n, L(n), I(0), 1.0f, Z[j], Hs[j]);
      }
      if (lean && j + 2 == Lr) {
        HM.ensure(size_t(n));
        E.run_1d(E.pso("k_mlp_mask"), n, L(Ne), L(width[j]), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut,
                 Hs[j], HM);
        E.gemm(false, false, Ne, K, width[j], 1.0f, at(HM), width[j], at(W[j + 1]), K, 0.0f, at(E.val(out).data), K);
      } else if (j + 1 < Lr) {
        Z[j + 1].ensure(size_t(Ne * width[j + 1]));
        E.gemm(false, false, Ne, width[j + 1], width[j], 1.0f, at(Hs[j]), width[j], at(W[j + 1]), width[j + 1], 0.0f,
               at(Z[j + 1]), width[j + 1]);
      }
    }
    if (!lean)
      E.run_1d(E.pso("k_mlp_out"), Ne * K, L(Ne), L(K), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut,
               Hs[Lr - 1], E.val(out).data);
  }
  void backward(Eng& E) override {
    const int64_t Ne = E.g.E, N = E.g.N;
    if (Ne == 0) return;
    const size_t Lr = W.size();
    const MBuf<float>& gr = E.val(E.r_id).grad;
    int64_t maxw = 0;
    for (auto w : width) maxw = std::max(maxw, w);
    G.ensure(size_t(Ne * maxw));
    Gp.ensure(size_t(Ne * maxw));
    size_t top = Lr;  // layers whose backward runs in the loop below
    if (lean) {  // dE/d(m H) = dE/dR W^T, then the mask and its dE/dr (one simdgroup per edge)
      const int64_t wh = width[Lr - 2];
      E.gemm(false, true, Ne, wh, K, 1.0f, at(E.val(out).grad), K, at(W[Lr - 1]), K, 0.0f, at(G), wh);
      E.run_1d(E.pso("k_mlp_gmask"), Ne * 32, L(Ne), L(wh), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut, dcut,
               Hs[Lr - 2], G, gr);
      top = Lr - 1;
    } else {
      E.run_1d(E.pso("k_mlp_gout"), Ne, L(Ne), L(K), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut, dcut,
               E.val(out).grad, Hs[Lr - 1], G, gr);
    }
    for (size_t j = top; j-- > 0;) {
      if (act[j] >= 0)
        E.run_1d(E.pso("k_mlp_dact"), Ne * width[j], L(Ne * width[j]), I(act[j]), cst[j], Z[j], G);
      if (j == 0) break;
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0f, at(G), width[j], at(W[j]), width[j], 0.0f, at(Gp),
             width[j - 1]);
      std::swap(G, Gp);
    }
    gF.ensure(size_t(Ne * nb));
    E.gemm(false, true, Ne, nb, width[0], 1.0f, at(G), width[0], at(W[0]), width[0], 0.0f, at(gF), nb);
    E.run_1d(E.pso("k_mlp_gr"), Ne, L(Ne), I(nb), gF, dF, gr);
    MValue& Av = E.val(in[1]);
    MValue& Bv = E.val(in[2]);
    if (N && (Av.needs_grad || Bv.needs_grad))
      E.run_1d(E.pso("k_mlp_gnodes"), N * width[0], L(N), L(width[0]), E.g.send_ptr, E.g.send_edges, E.g.row_ptr, G,
               Av.needs_grad ? Av.grad : E.none_f(), Bv.needs_grad ? Bv.grad : E.none_f(), I(Av.needs_grad),
               I(Bv.needs_grad));
  }
};

struct MNodeInput : MOp {
  Irreps ir;
  explicit MNodeInput(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(Eng& E) override {  // host gather (unified memory), before the command buffer is committed
    auto it = E.inputs.find(out);
    const int64_t N = E.g.N, D = ir.dim;
    float* dst = E.val(out).data.p();
    auto ps = E.input_per_system.find(out);
    if (it != E.inputs.end() && ps != E.input_per_system.end() && ps->second) {
      // one row per system, gathered by the internal graph's system index (host memory)
      const int64_t S = E.g.S;
      if (int64_t(it->second.size()) != S * D || int64_t(E.hg.system.size()) != N)
        fail("node_input: missing or wrong-size input");
      const double* src = it->second.data();
      const int32_t* sys = E.hg.system.data();
      par_for(N, [&](int64_t j) {
        const double* row = src + int64_t(sys[j]) * D;
        for (int64_t k = 0; k < D; ++k) dst[j * D + k] = float(row[k]);
      });
      return;
    }
    if (it == E.inputs.end() || int64_t(it->second.size()) != N * D) fail("node_input: missing or wrong-size input");
    const double* src = it->second.data();
    const int64_t* perm = E.node_perm.data();
    par_for(N, [&](int64_t j) {
      for (int64_t k = 0; k < D; ++k) dst[j * D + k] = float(src[perm[j] * D + k]);
    });
  }
};

// The uniform external electric field of each atom's system as a 1x1o vector per atom (V/Angstrom), the input of a
// MACEField model's field blocks (on the CPU, cpu/edge_mlp.cpp FieldInputOp; Metal). Written on the host
// (unified memory, as node_input) from the per-system inputs that set_system_inputs stores on the host float64 engine
// (metal_polar.mm; the field blocks' dot_uvu / scale_uvu run there), zero when none is set. The value always needs a
// gradient: its rows summed over a system are dE/dfield (MetalEngine::grad_system_sums). No backward: no inputs.
struct MFieldInput : MOp {
  explicit MFieldInput(const Params& p) {
    if (Irreps::from(p.ints("irreps_out")).dim != 3) fail("field_input: irreps_out must be 1x1o");
  }
  void declare(Eng& E) override {
    polar_host_ensure(E);  // set_system_inputs keeps the field there
    MValue& v = E.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = Irreps::from({1, 1, -1});
    v.needs_grad = true;
  }
  void forward(Eng& E) override {  // host write before the work that reads it is committed
    const int64_t N = E.g.N;
    if (int64_t(E.hg.system.size()) != N) fail("field_input: no system index");
    const double* f = polar_field(E);
    float* dst = E.val(out).data.p();
    const int32_t* sys = E.hg.system.data();
    par_for(N, [&](int64_t j) {
      for (int c = 0; c < 3; ++c) dst[3 * j + c] = f ? float(f[3 * int64_t(sys[j]) + c]) : 0.0f;
    });
  }
};

}  // namespace

namespace metal_impl {

std::unique_ptr<MOp> make_metal_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<MEmbed>(p);
  if (kind == "linear") return std::make_unique<MLinear>(p, false);
  if (kind == "elem_linear") return std::make_unique<MLinear>(p, true);
  if (kind == "add") return std::make_unique<MAdd>();
  if (kind == "act") return std::make_unique<MAct>(p);
  if (kind == "gate") return std::make_unique<MGate>(p);
  if (kind == "nl_gate") return std::make_unique<MNlGate>(p);
  if (kind == "radial") return std::make_unique<MRadialOp>(p);
  if (kind == "edge_sum") return std::make_unique<MEdgeSum>(p);
  if (kind == "node_div") return std::make_unique<MNodeDiv>(p);
  if (kind == "zbl") return std::make_unique<MZbl>(p);
  if (kind == "energy") return std::make_unique<MEnergy>(p);
  if (kind == "conv") return std::make_unique<MConv>(p);
  if (kind == "symcon") return std::make_unique<MSymcon>(p);
  if (kind == "edge_mlp") return std::make_unique<MEdgeMlp>(p);
  if (kind == "node_input") return std::make_unique<MNodeInput>(p);
  if (kind == "field_input") return std::make_unique<MFieldInput>(p);
  if (auto op = make_polar_metal_op(kind, p)) return op;  // fukui, dot/scale_uvu, node_mlp, lr_feat, lr_energy
  fail("unknown op '" + kind + "'");
}

// ---------------------------------------------------------------- halo (the CPU engine's halo_exchange)
// Ghost rows skipped after the first interaction layer (TM_SKIP_GHOSTS=0 turns it off, as for the CPU engine).
bool skip_ghosts(const MetalEngineImpl& E) {
  static const bool on = env_on("TM_SKIP_GHOSTS");
  return on && E.halo.on && !E.halo.recv_user.empty();
}

// The values exchanged before op `op` (with set_halo): the inputs its senders read after an interaction layer.
std::vector<int> halo_values(const MetalEngineImpl& E, size_t op) {
  return detail::halo_values(E.ops, op, [](const MOp& o) { return o.tag; });
}

void halo_map(MetalEngineImpl& E) {
  MHalo& h = E.halo;
  if (h.mapped_epoch == E.epoch && h.mapped_N == E.g.N) return;
  const int64_t N = E.g.N;
  if (int64_t(E.node_inv.size()) != N) fail("halo: the graph has no node order");
  auto map = [&](const std::vector<int32_t>& user, std::vector<int64_t>& out) {
    out.resize(user.size());
    for (size_t k = 0; k < user.size(); ++k) {
      if (user[k] < 0 || user[k] >= N) fail("halo row " + std::to_string(user[k]) + " out of range");
      out[k] = E.node_inv[size_t(user[k])];
    }
  };
  map(h.send_user, h.send_idx);
  map(h.recv_user, h.recv_idx);
  std::vector<char> ghost(size_t(N), 0);
  for (int64_t r : h.recv_idx) ghost[size_t(r)] = 1;
  h.ghost_rows.clear();
  for (int64_t r = 0; r < N; ++r)
    if (ghost[size_t(r)]) h.ghost_rows.push_back(r);
  h.mapped_epoch = E.epoch;
  h.mapped_N = N;
}

// Every rank calls this for the same values in the same order (the caller's exchange pairs up the ranks): forward,
// the owned rows of value v to the peers and the peers' rows into the ghost rows; reverse, the ghost rows' gradients
// to their owners, added in peer order (an owned row can be a ghost on several peers). The GPU work encoded so far
// is completed first; the buffers are host memory (MTLStorageModeShared).
void halo_exchange(MetalEngineImpl& E, int v, bool reverse) {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  E.flush();
  MHalo& h = E.halo;
  const auto t1 = clk::now();
  h.wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  MValue& d = E.val(v);
  std::vector<int64_t> off, dim, cum;  // per irreps block: offset (x N), row width, first column
  int64_t width = 0;
  if (d.kind == Kind::NodeFeat) {
    for (size_t k = 0; k < d.ir.b.size(); ++k) {
      off.push_back(d.ir.b[k].off);
      dim.push_back(d.ir.block_dim(int(k)));
      cum.push_back(width);
      width += dim.back();
    }
  } else if (d.kind == Kind::NodeScalar) {
    off = {0};
    dim = {d.cols};
    cum = {0};
    width = d.cols;
  } else {
    fail("halo: an exchanged value is not a node value");
  }
  const int64_t N = E.g.N, ns = h.send_off.back(), nr = h.recv_off.back();
  const int64_t chunk = h.max_cols > 0 ? std::min(width, h.max_cols) : width;
  const size_t cap = size_t(std::max<int64_t>({ns, nr, 1}) * std::max<int64_t>(chunk, 1));
  if (h.sendbuf.size() < cap) h.sendbuf.resize(cap);
  if (h.recvbuf.size() < cap) h.recvbuf.resize(cap);
  float* src = reverse ? d.grad.p() : d.data.p();
  if (!src) fail("halo: value has no buffer");
  std::vector<int64_t> cb(static_cast<size_t>(std::max<int64_t>(chunk, 1))), cd(cb.size());  // column base, stride
  const int64_t* si = h.send_idx.data();
  const int64_t* ri = h.recv_idx.data();
  for (int64_t q0 = 0; q0 < width; q0 += chunk) {
    const int64_t cw = std::min(chunk, width - q0);
    for (int64_t q = 0, b = 0; q < cw; ++q) {
      while (b + 1 < int64_t(off.size()) && q0 + q >= cum[size_t(b) + 1]) ++b;
      cb[size_t(q)] = N * off[size_t(b)] + (q0 + q - cum[size_t(b)]);
      cd[size_t(q)] = dim[size_t(b)];
    }
    const int64_t* cbp = cb.data();
    const int64_t* cdp = cd.data();
    float* sb = h.sendbuf.data();
    float* rb = h.recvbuf.data();
    if (!reverse) {  // owned rows to the ranks that hold them as ghosts; ghost rows from their owners
      par_for(ns, [&](int64_t k) {
        for (int64_t q = 0; q < cw; ++q) sb[k * cw + q] = src[cbp[q] + si[k] * cdp[q]];
      });
      const auto c0 = clk::now();
      h.cb(0, cw, sb, rb);
      h.cb_ms += std::chrono::duration<double, std::milli>(clk::now() - c0).count();
      par_for(nr, [&](int64_t k) {  // a ghost row listed for several peers gets the same owner value each time
        for (int64_t q = 0; q < cw; ++q) src[cbp[q] + ri[k] * cdp[q]] = rb[k * cw + q];
      });
    } else {  // ghost rows' gradients back to their owners
      par_for(nr, [&](int64_t k) {
        for (int64_t q = 0; q < cw; ++q) sb[k * cw + q] = src[cbp[q] + ri[k] * cdp[q]];
      });
      const int64_t* gu = h.ghost_rows.data();
      par_for(int64_t(h.ghost_rows.size()), [&](int64_t j) {  // zeroed after packing, once per distinct ghost row
        for (int64_t q = 0; q < cw; ++q) src[cbp[q] + gu[j] * cdp[q]] = 0.0f;
      });
      const auto c0 = clk::now();
      h.cb(1, cw, sb, rb);
      h.cb_ms += std::chrono::duration<double, std::milli>(clk::now() - c0).count();
      for (int64_t k = 0; k < ns; ++k)  // sequential: an owned row can appear for several peers
        for (int64_t q = 0; q < cw; ++q) src[cbp[q] + si[k] * cdp[q]] += rb[k * cw + q];
    }
  }
  ++h.exchanges;
  h.exchange_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// forward ops and (when forces or the virial are wanted) the backward pass, encoded into the command
// buffer; returns whether a backward pass was encoded
bool encode_network(MetalEngineImpl& E, int64_t N, int64_t Ne, bool need_grad, bool prof,
                    std::vector<std::pair<std::string, double>>& times) {
  E.prof_on = prof;
  E.prof_times = &times;
  E.replay = env_on("TM_METAL_REPLAY");
  E.fast_gemm = env_on("TM_METAL_FAST_GEMM");
  {
    const char* g = std::getenv("TM_TEST_METAL_GEMM_GUARD");
    E.gemm_guard = g && *g ? (std::string(g) == "0" ? 0 : 1) : -1;
  }
  {
    const char* v = std::getenv("TM_METAL_LIN_FUSED");
    E.lin_fused = v && *v ? (std::string(v) == "0" ? 0 : std::string(v) == "1" ? 1 : -1) : -1;
    const char* vt = std::getenv("TM_METAL_LIN_TILE");
    E.lin_tile = vt && std::string(vt) == "32" ? 32 : vt && std::string(vt) == "64" ? 64 : 0;
  }
  // early commits (see MetalEngineImpl::replay): at op boundaries, once the open command buffer holds `chunk`
  // dispatches, the chunk doubling each time so a step has a handful of command buffers. Not while profiling
  // (it flushes per op anyway) and not with host-side ops (node inputs, polar), which write buffers between ops.
  bool split = E.replay && !prof;
  // a halo exchanges values at the ops of E.ops order (hv, rows below): program order then, also with host ops
  std::vector<MOp*> program;
  if (E.halo.on)
    for (auto& op : E.ops) program.push_back(op.get());
  const std::vector<MOp*>& order = E.halo.on ? program : polar_order(E);
  E.polar_syncs[0] = E.polar_syncs[1] = 0;
  E.gpu_since_host = true;
  for (auto& op : E.ops) split = split && op->tag != "node_input" && op->tag != "field_input" && !E.polar;
  int chunk = 4;
  auto boundary = [&] {
    if (!split || E.cb_dispatches < chunk) return;
    E.commit_async();
    chunk *= 2;
  };
  // a halo: the values exchanged at each op (E.ops order; polar models, whose order differs, run on one rank
  // without a halo), the GPU work completed at every exchange
  const bool halo = E.halo.on;
  std::map<const MOp*, std::vector<int>> hv;
  E.halo.exchanges = 0;
  E.halo.exchange_ms = E.halo.wait_ms = E.halo.cb_ms = 0.0;
  if (halo) {
    // host ops without positions (MACEField's field blocks) are row-local: they follow the owned rows
    // (metal_polar.mm copies the live rows only); the long-range sums of polar and MACELES models need every atom
    if (polar_long_range(E) && !E.lr_reduce)
      fail("a halo (domain decomposition) runs polar and MACELES models only with set_halo_allreduce (their sums over "
           "the ranks)");
    halo_map(E);
    for (size_t i = 0; i < E.ops.size(); ++i) hv[E.ops[i].get()] = halo_values(E, i);
  }
  polar_domain(E, halo);  // the host engine's long-range ops over the ranks, or the whole structure
  // rows per op (E.NA): all N up to the first interaction layer (its senders' inputs include ghosts), then the
  // owned rows when the graph sorts the ghosts last (skip_ghosts; as the CPU engine's rows_for)
  const bool skip = halo && E.owned_rows >= 0 && E.split_built && skip_ghosts(E);
  std::map<const MOp*, int64_t> rows;
  {
    bool after = false;
    for (auto& op : E.ops) {
      after = after || op->tag == "conv";
      rows[op.get()] = skip && after ? E.owned_rows : N;
    }
  }
  E.skip_rows = skip ? E.owned_rows : -1;
  E.NA = N;
  {
    auto step = [&](const std::string& name, auto&& fn) {
      if (!prof) {
        fn();
        return;
      }
      fn();
      E.flush();
      times.push_back({name, E.last_gpu_ms});
    };
    for (MOp* op : order) {
      if (halo)
        for (int v : hv[op]) halo_exchange(E, v, false);  // this layer's inputs at ghosts from their owners
      E.NA = rows[op];
      step("fwd " + op->tag, [&] { op->forward(E); });
      boundary();
    }
    E.NA = N;

    const bool want_grad = need_grad && E.values[size_t(E.E_id)].needs_grad;
    if (want_grad) {
      step("bwd init", [&] {
        E.zero(E.grad_arena, 0, E.grad_arena_used);
        if (N) E.run_1d(E.pso("k_fill"), N, L(N), F(1.0), E.values[size_t(E.E_id)].grad);
      });
      if (halo && !E.halo.ghost_rows.empty()) {  // ghosts carry no energy
        E.flush();
        float* ge = E.values[size_t(E.E_id)].grad.p();
        for (int64_t r : E.halo.ghost_rows) ge[r] = 0.0f;
      }
      for (auto it = order.rbegin(); it != order.rend(); ++it) {
        bool any = false;
        for (int i : (*it)->in) any = any || E.val(i).needs_grad;
        E.NA = rows[*it];
        if (any) step("bwd " + (*it)->tag, [&] { (*it)->backward(E); });
        if (halo)  // ghost rows' gradients to their owners (every rank alike: the model decides needs_grad)
          for (int v : hv[*it])
            if (E.val(v).needs_grad) halo_exchange(E, v, true);
        boundary();
      }
      E.NA = N;
    }
    return want_grad;
  }
}

}  // namespace metal_impl

}  // namespace turbomace

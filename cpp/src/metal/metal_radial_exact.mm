// Metal backend: the exact radial MLP (radial="exact", or the fallback when the spline tables exceed
// spline_mem_budget), see MRadial in metal_engine_impl.h. The forward pass evaluates the MLP of
// RadialOp::exact in float32 in forward mode in r for every edge (MPS GEMMs for the layers, the kernels of
// metal_src::kRadialExact for the basis, bias / LayerNorm / activation and the output columns) and writes
// the per-edge table rows (value, d/dr, 0, 0) that the convolution and edge_sum kernels read as spline rows at
// t = 0, so the consumers (the model-specialised ones included) and their backward passes are unchanged.

#include "metal_engine_impl.h"

#include <mutex>

namespace turbomace {

namespace metal_impl {

struct RexLayerDev {  // mirrors kRadialExact
  int n_out, has_b, has_ln, act;
  float cst, eps;
};
struct RexOutDev {
  int ld, ncol, col, post;
};

struct MRadialExact {
  struct Lay {
    RexLayerDev d{};
    int64_t n_in = 0;
    MBuf<float> W, b, g, beta;
  };
  struct Grp {
    std::vector<Lay> layers;
    int post = 0, pw = 0;
    int64_t col = 0, ncol = 0;
    MBuf<float> src, tgt;
  };
  std::vector<Grp> groups;
  BasisDev B{}, Braw{};  // Braw: apply_cutoff = 0 (k_rex_in applies the cutoff itself)
  MBuf<float> bw, radii;
  MBuf<float> H, Z;  // [2 chunk, max_width] activations (values, then d/dr)
  int64_t max_width = 0;
  id<MTLLibrary> lib = nil;

  explicit MRadialExact(const RadialOp& h) {
    auto nonempty = [](const std::vector<double>& v) { return v.empty() ? std::vector<double>{0.0} : v; };
    bw.upload(nonempty(h.bw));
    radii.upload(nonempty(h.radii));
    B.basis = h.basis; B.n_basis = int(h.n_basis); B.cut_p = h.cut_p; B.transform = h.transform;
    B.apply_cutoff = h.apply_cutoff; B.prefactor = float(h.prefactor); B.gcoeff = float(h.gcoeff);
    B.cut_rmax = float(h.cut_rmax); B.tq = float(h.tq); B.tp = float(h.tp); B.ta = float(h.ta);
    B.talpha = float(h.talpha);
    Braw = B;
    Braw.apply_cutoff = 0;
    max_width = std::max<int64_t>(h.max_width, h.n_basis);
    for (const Group& G : h.groups) {
      Grp g;
      g.post = G.post;
      g.col = G.col;
      g.ncol = G.ncol;
      g.pw = int(G.pair_inputs ? G.pair_w : 0);
      g.src.upload(G.pair_inputs ? G.src : std::vector<double>{0.0});
      g.tgt.upload(G.pair_inputs ? G.tgt : std::vector<double>{0.0});
      int64_t w = h.n_basis + g.pw;
      w += g.pw;
      for (const Layer& L : G.layers) {
        if (L.n_in != w) fail("exact radial MLP: layer input width does not match");
        Lay l;
        l.n_in = L.n_in;
        l.d.n_out = to_i32(L.n_out, "radial layer width");
        l.d.has_b = !L.b.empty();
        l.d.has_ln = !L.ln_g.empty();
        l.d.act = L.act;
        l.d.cst = float(L.cst);
        l.d.eps = float(L.ln_eps);
        l.W.upload(L.W);
        l.b.upload(L.b.empty() ? std::vector<double>{0.0} : L.b);
        l.g.upload(L.ln_g.empty() ? std::vector<double>{0.0} : L.ln_g);
        l.beta.upload(L.ln_b.empty() ? std::vector<double>{0.0} : L.ln_b);
        g.layers.push_back(std::move(l));
        w = L.n_out;
      }
      if (G.ncol > w) fail("exact radial MLP: a group has fewer outputs than columns");
      groups.push_back(std::move(g));
    }
  }
};

namespace {
std::mutex g_rex_mu;
id<MTLLibrary> g_rex_lib = nil;  // one device per process
}  // namespace

void exact_radial_prepare(MetalEngineImpl& E, MRadial& R) {
  if (!R.ex) R.ex = std::make_shared<MRadialExact>(R.host);
  if (!R.ex->lib) {
    std::lock_guard<std::mutex> lk(g_rex_mu);
    if (!g_rex_lib)
      g_rex_lib = E.compile(std::string(metal_src::kCommon) + metal_src::kRadialExact, "exact radial MLP");
    R.ex->lib = g_rex_lib;
  }
  R.table = MBuf<float>();  // the spline rows; the forward pass sizes it per graph
  R.pair_table.release();
  R.pseg.release();
  if (std::string n = R.host.fallback_notice; !n.empty()) {  // the CPU's slowdown figure does not apply here
    if (const size_t at = n.find(RadialOp::kExactCostCpu), close = n.find(')', at);
        at != std::string::npos && close != std::string::npos) {
      char mem[320];
      snprintf(mem, sizeof mem,
               "it evaluates the radial MLP of every edge on each call and keeps its values and r derivatives "
               "for every edge on the GPU: %.1f KB per edge for this radial function)",
               4.0 * double(R.host.n_out) * double(sizeof(float)) / 1024.0);
      n.replace(at, close + 1 - at, mem);
    }
    E.notify(n);
  }
}

void exact_radial_forward(MetalEngineImpl& E, MRadial& R) {
  MRadialExact& X = *R.ex;
  const int64_t Ne = E.g.E, n_out = R.host.n_out;
  R.loc_idx.ensure(size_t(std::max<int64_t>(Ne, 1)));
  R.loc_t.ensure(size_t(std::max<int64_t>(Ne, 1)));
  R.loc_ih.ensure(size_t(std::max<int64_t>(Ne, 1)));
  R.table.ensure(size_t(std::max<int64_t>(Ne, 1) * n_out * 4));
  if (Ne == 0) return;
  const MBuf<float>& r = E.val(E.r_id).data;
  E.run_1d(E.pso("k_rex_loc", X.lib), Ne, L(Ne), F(X.B.cut_rmax), r, R.loc_idx, R.loc_t, R.loc_ih);
  // chunks of edges bound the activations to about 64 MB (TM_REX_CHUNK: edges per chunk)
  int64_t chunk = std::max<int64_t>(256, (int64_t(64) << 20) / (2 * X.max_width * int64_t(sizeof(float))));
  if (const char* c = std::getenv("TM_REX_CHUNK")) chunk = std::max<int64_t>(1, std::atoll(c));
  chunk = std::min(chunk, Ne);
  X.H.ensure(size_t(2 * chunk * X.max_width));
  X.Z.ensure(size_t(2 * chunk * X.max_width));
  for (int64_t e0 = 0; e0 < Ne; e0 += chunk) {
    const int64_t m = std::min(chunk, Ne - e0);
    for (auto& G : X.groups) {
      MBuf<float>* H = &X.H;
      MBuf<float>* Z = &X.Z;
      E.run_1d(E.pso("k_rex_in", X.lib), m, L(m), L(e0), X.Braw, X.bw, X.radii, E.g.sender, E.g.receiver,
               E.g.species, r, I(G.pw), G.src, G.tgt, *H, I(X.B.apply_cutoff));
      int64_t w = X.B.n_basis + 2 * int64_t(G.pw);
      for (auto& Ly : G.layers) {
        const int64_t n = Ly.d.n_out;
        E.gemm(false, false, 2 * m, n, w, 1.0f, at(*H), w, at(Ly.W), n, 0.0f, at(*Z), n);
        if (Ly.d.has_ln)
          E.run_1d(E.pso("k_rex_ln", X.lib), m, L(m), Ly.d, Ly.b, Ly.g, Ly.beta, *Z);
        else if (Ly.d.has_b || Ly.d.act >= 0)
          E.run_1d(E.pso("k_rex_act", X.lib), m * n, L(m), Ly.d, Ly.b, *Z);
        std::swap(H, Z);
        w = n;
      }
      RexOutDev O{to_i32(w, "radial width"), to_i32(G.ncol, "radial columns"), to_i32(G.col, "radial column"),
                  G.post};
      E.run_1d(E.pso("k_rex_out", X.lib), m * G.ncol, L(m), L(e0), O, X.B, L(n_out), r, *H, R.table);
    }
  }
}

int64_t MRadialOp::workspace_bytes() const {
  int64_t b = R.loc_idx.bytes() + R.loc_t.bytes() + R.loc_ih.bytes();
  if (R.exact) {
    b += R.table.bytes();
    if (R.ex) b += R.ex->H.bytes() + R.ex->Z.bytes();
  }
  return b;
}

void MRadialOp::release_workspace() {
  R.loc_idx.release();
  R.loc_t.release();
  R.loc_ih.release();
  if (R.exact) {  // the spline tables (not exact) are the model's, not per-call buffers
    R.table.release();
    if (R.ex) {
      R.ex->H.release();
      R.ex->Z.release();
    }
  }
}

}  // namespace metal_impl

}  // namespace turbomace

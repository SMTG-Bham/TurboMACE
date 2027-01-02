// Radial functions (CPU backend): see radial_host.hpp.
#include <algorithm>
#include <functional>
#include <iterator>

#include "radial_host.hpp"

#include "linear_kernel.hpp"

namespace turbomace {

TM_PREC_BEGIN
RadialFn* get_radial(Engine& eng, int value_id) {
  auto* p = static_cast<RadialFn*>(eng.val(value_id).provider);
  if (!p) throw std::runtime_error("value is not a radial function");
  return p;
}

namespace {
// A radial function of another engine (Engine::share_radial): the source keeps the tables, and its op forms the exact
// MLP's rows of a call for this engine's graph.
struct SharedRadialOp : Op {
  RadialOp& radial;
  std::function<void(const std::vector<int32_t>&, const Graph&)> ready;  // the source's tables for these elements
  explicit SharedRadialOp(RadialOp& r) : radial(r) {}
  std::string name() const override { return "radial"; }
  void declare(Engine& eng) override {
    Value& v = eng.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;
    v.provider = static_cast<RadialFn*>(&radial);
  }
  bool covers_distances(const Graph& g) const override { return radial.covers_distances(g); }
  void prepare(Engine& eng, const Graph& g) override { ready(eng.present, g); }
  const char* radial_mode(size_t& bytes) const override { return radial.radial_mode(bytes); }
  bool reads_edges(const Graph& g) const override { return radial.reads_edges(g); }
  void forward(Engine& eng, const Graph& g) override { radial.forward(eng, g); }
};
}  // namespace

void Engine::share_radial(int id, Engine& source, int source_id) {
  RadialOp* own = nullptr;
  for (auto& op : source.ops)
    if (op->out == source_id) own = dynamic_cast<RadialOp*>(op.get());
  if (!own || &source == this)
    throw std::invalid_argument("share_radial: value " + std::to_string(source_id) + " is not another engine's radial");
  for (auto& op : ops) {
    if (op->out != id || op->name() != "radial") continue;
    auto shared = std::make_unique<SharedRadialOp>(*own);
    shared->in = op->in;
    shared->out = id;
    shared->ready = [&source, own](const std::vector<int32_t>& els, const Graph& graph) {
      std::vector<int32_t> all;  // both sets are sorted
      std::set_union(source.present.begin(), source.present.end(), els.begin(), els.end(), std::back_inserter(all));
      if (all != source.present) {
        source.present = std::move(all);
        source.prepared = false;  // its other ops prepare at its next call
      } else if (source.prepared && own->covers_distances(graph)) {
        return;
      }
      own->prepare(source, graph);
    };
    shared->declare(*this);
    op = std::move(shared);
    prepared = false;
    return;
  }
  throw std::invalid_argument("share_radial: value " + std::to_string(id) + " is not a radial op");
}

std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p) {
  if (kind == "radial") return std::make_unique<RadialOp>(p);
  return nullptr;
}

// The last layer of the blocked exact MLP on the packed-weight kernel of the linear layers (RexKernel in
// radial_host.hpp). Default as TM_LIN_KERNEL: on in the x86 builds with FMA, where every output element is
// one chain of fused multiply-adds; off in the baseline build and on other architectures, which keep the BLAS.
namespace {
void rex_pack(const real* W, int64_t K, int64_t n, RexPacked& out) { lin::pack_panels(W, K, n, n, 1, out); }
// lin::gemm's loop with more rows per sweep of the panels: the last layer is wide (1280 columns, 0.65 MB of packed
// weights in fp64 on OMAT-0 medium) and has few inputs (64), so 48 rows of X stay in L1 beside one panel and the
// weights are read once per 48 rows instead of once per 24. The same tiles, so the same sums as lin::gemm.
void rex_gemm(const real* P, int64_t K, const real* X, int64_t ldx, int64_t m, int64_t n, real* C, int64_t ldc) {
  const lin::Src s{X, ldx, P, K};
  constexpr int64_t kRows = 8 * lin::kMR;
  const int64_t np = lin::n_panels(n);
  for (int64_t m0 = 0; m0 < m; m0 += kRows) {
    const int64_t m1 = std::min(m, m0 + kRows);
    for (int64_t g = 0; g < np; ++g) {
      const int64_t nj = std::min<int64_t>(lin::kPW, n - g * lin::kPW);
      int64_t r = m0;
      for (; r + lin::kMR <= m1; r += lin::kMR) lin::tile_rows<lin::kMR>(&s, 1, r, g, nj, nullptr, C, ldc, false);
      if (r < m1)
        lin::tail(int(m1 - r), &s, 1, r, g, nj, nullptr, C, ldc, false,
                  std::make_integer_sequence<int, lin::kMR - 1>{});
    }
  }
}
// RadialOp::rex_layer_v: rex_layer (bias, LayerNorm, activation and its derivative per row) with the activation of
// whole rows through act_eval. Defined here, not in the shared header, so that the GPU hosts compile the same
// inline code as the CPU sources.
void rex_act_layer(const Layer& L, int64_t n, real* zv, int64_t ldv, real* zd, int64_t ldd) {
  const int64_t wo = L.n_out;
  const real* b = L.b.empty() ? nullptr : RadialOp::tp_<real>(L.b, L.bf);
  const bool ln = !L.ln_g.empty();
  const real* lg = ln ? RadialOp::tp_<real>(L.ln_g, L.ln_gf) : nullptr;
  const real* lb = ln ? RadialOp::tp_<real>(L.ln_b, L.ln_bf) : nullptr;
  const real cst = real(L.cst), eps = real(L.ln_eps);
  real df[ACT_BLOCK];
  for (int64_t i = 0; i < n; ++i) {
    real* z = zv + i * ldv;
    real* dz = zd ? zd + i * ldd : nullptr;
    if (b)
      for (int64_t o = 0; o < wo; ++o) z[o] += b[o];
    if (ln) {
      real mu = 0, dmu = 0;
      for (int64_t o = 0; o < wo; ++o) mu += z[o];
      mu /= real(wo);
      if (dz) {
        for (int64_t o = 0; o < wo; ++o) dmu += dz[o];
        dmu /= real(wo);
      }
      real var = 0, cov = 0;
      for (int64_t o = 0; o < wo; ++o) var += (z[o] - mu) * (z[o] - mu);
      if (dz)
        for (int64_t o = 0; o < wo; ++o) cov += (z[o] - mu) * (dz[o] - dmu);
      var /= real(wo);
      cov /= real(wo);
      const real inv = real(1) / std::sqrt(var + eps);
      for (int64_t o = 0; o < wo; ++o) {
        const real xh = (z[o] - mu) * inv;
        if (dz) dz[o] = ((dz[o] - dmu) * inv - xh * cov * inv * inv) * lg[o];
        z[o] = xh * lg[o] + lb[o];
      }
    }
    for (int64_t o = 0; o < wo; o += ACT_BLOCK) {
      const int64_t m = std::min<int64_t>(ACT_BLOCK, wo - o);
      act_eval<real>(L.act, cst, z + o, z + o, dz ? df : nullptr, m);
      if (dz)
        for (int64_t k = 0; k < m; ++k) dz[o + k] = df[k] * dz[o + k];
    }
  }
}
const bool rex_kernel_registered = [] {
  RexKernel& k = rex_kernel();
  k.pack = rex_pack;
  k.gemm = rex_gemm;
  k.act_layer = rex_act_layer;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
  k.dflt = true;  // v3 and v4 builds
#else
  k.dflt = false;
#endif
  return true;
}();
}  // namespace

TM_PREC_END

}  // namespace turbomace

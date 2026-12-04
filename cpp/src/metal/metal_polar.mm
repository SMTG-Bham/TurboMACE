// Metal backend, long-range (polar) ops of mace-torch's PolarMACE (MACE-POLAR): fukui, dot_uvu, scale_uvu,
// node_mlp, lr_feat, lr_energy (semantics in cpu/polar.cpp and python/turbomace/export/polar.py), and the latent Ewald
// op lr_les of MACELES (#544; cpu/polar.cpp LesOp), which runs the same way.
//
// Apple GPUs have no float64, and the CPU (float32 build included) and CUDA engines run the whole electrostatic
// stage in float64: the k-space and real-space sums, and also the field-update MLP and tensor products, because
// the charge equilibration (fukui) amplifies their rounding. So, as for the edge geometry, forces and virial of
// this engine, the polar ops run on the host in float64 (unified memory: the value buffers are read and written
// in place). Each op is the CPU engine's own op (cpu/polar.cpp, float64 build), driven on a host Engine that
// holds float64 copies of the polar values, the positions in internal order, the per-system inputs (cells, pbc,
// charge, spin, field) and the position / strain gradients the long-range ops add (g_pos, g_strain), which
// compute() adds to the forces and the virial. The numerics are therefore those of the CPU engine.
//
// Every op submits the work encoded so far and waits for it (flush) before it reads the float32 buffers, in the
// forward and the backward pass: the gradient arena is cleared and the upstream backward ops are only encoded. A
// polar op that follows another one with no GPU work encoded in between finds nothing to wait for, so the ops run
// in an order that groups them (#478, polar_order): from the first polar op on, every GPU op that is ready runs,
// then every polar op that is ready, and so on; the backward pass runs the reverse of that order. The element
// tables (embed) and the field-update linears that do not depend on the latest charges move ahead of the polar ops,
// and lr_energy joins the local-electron-energy group. Two-step model with the local electron energy (15 polar ops,
// tests/support/synthetic_polar.py): 9 -> 6 GPU waits in the forward pass and 7 -> 6 in the backward pass
// (TM_TIMING=1 / TM_PROFILE=1 print "metal polar syncs"). TM_METAL_POLAR_GROUP=0 keeps the program order (read at
// every call; for A/B). Only GPU ops without hidden state move (embed, linear, elem_linear, add, act, gate, energy); any
// other op after the first polar op keeps the whole program order. The GPU runs the same kernels on the same inputs;
// only the float32 summation order of a gradient with several consumers may change (forces, stress).
// Fewer waits need the linear / add / act ops between the groups on the host float64 engine too. Running dot_uvu /
// scale_uvu / node_mlp in float32 on the GPU is not an option: the CPU fp32 build breached the 2e-5 eV/atom gate
// that way (charge normalisation amplifies their rounding; docs/accuracy.md). The lr_feat / lr_energy k-space sums
// could use host float64 phase tables with GPU GEMMs.

#include "metal_engine_impl.h"

namespace turbomace {

std::unique_ptr<Op> make_polar_op(const std::string& kind, const Params& p);  // cpu/polar.cpp (float64 build)

// The host float64 engine the polar ops run in (one per Metal engine, created by the first polar op).
struct MPolarHost {
  Engine host;
  MPolarHost(int n_values, int n_elements, int sh_lmax, double r_max) : host(n_values, n_elements, sh_lmax, r_max) {}
};

namespace {

using namespace metal_impl;

// float32 value buffer (data or gradient) of N rows -> the host value (float64), or back. Under a halo whose ghosts
// skip the later layers (E.NA < N: the owned rows, #641), only the first NA rows of each column are live: the host
// copy zero-fills the others (stale ghost rows never enter a host op, so no NaN or stale value reaches the owned rows
// or the halo exchange) and the copy back writes the live rows only.
void columns(const Eng& E, const MValue& m, std::vector<int64_t>& base, std::vector<int64_t>& stride) {
  node_columns(m.kind == Kind::NodeFeat ? &m.ir : nullptr, m.width(), E.g.N, {}, base, stride);
}
void copy_to_host(Eng& E, int id, bool grad) {
  MValue& m = E.val(id);
  Value& h = E.polar->host.val(id);
  h.kind = m.kind;
  h.ir = m.ir;
  h.cols = m.cols;
  h.needs_grad = m.needs_grad;
  const int64_t N = E.g.N, n = N * m.width();
  Buf& b = grad ? h.grad : h.data;
  b.resize(size_t(n));
  const float* s = (grad ? m.grad : m.data).p();
  double* d = b.data();
  if (!s) fail("polar: value " + std::to_string(id) + " has no buffer");
  const int64_t NA = E.NA > 0 && E.NA < N && m.kind != Kind::Edge ? E.NA : N;
  if (NA == N) {
    par_for(n, [&](int64_t i) { d[i] = double(s[i]); });
    return;
  }
  std::vector<int64_t> base, stride;
  columns(E, m, base, stride);
  std::fill(d, d + n, 0.0);
  const int64_t nc = int64_t(base.size());
  par_for(NA, [&](int64_t j) {
    for (int64_t c = 0; c < nc; ++c) {
      const int64_t at = base[size_t(c)] + j * stride[size_t(c)];
      d[at] = double(s[at]);
    }
  });
}
void copy_to_device(Eng& E, int id, bool grad) {
  MValue& m = E.val(id);
  const Value& h = E.polar->host.val(id);
  const int64_t N = E.g.N, n = N * m.width();
  const Buf& b = grad ? h.grad : h.data;
  if (int64_t(b.size()) != n) fail("polar: host value " + std::to_string(id) + " has the wrong size");
  float* d = (grad ? m.grad : m.data).p();
  const double* s = b.data();
  const int64_t NA = E.NA > 0 && E.NA < N && m.kind != Kind::Edge ? E.NA : N;
  if (NA == N) {
    par_for(n, [&](int64_t i) { d[i] = float(s[i]); });
    return;
  }
  std::vector<int64_t> base, stride;
  columns(E, m, base, stride);
  const int64_t nc = int64_t(base.size());
  par_for(NA, [&](int64_t j) {
    for (int64_t c = 0; c < nc; ++c) {
      const int64_t at = base[size_t(c)] + j * stride[size_t(c)];
      d[at] = float(s[at]);
    }
  });
}

struct MPolarOp : MOp {
  std::unique_ptr<Op> op;  // the CPU engine's op (float64)
  explicit MPolarOp(std::unique_ptr<Op> o) : op(std::move(o)) {}
  void declare(Eng& E) override {
    polar_host_ensure(E);
    Engine& H = E.polar->host;
    op->in = in;
    op->out = out;
    for (int i : in) {  // the CPU ops' declare() may read their inputs' shapes
      H.val(i).kind = E.val(i).kind;
      H.val(i).ir = E.val(i).ir;
      H.val(i).cols = E.val(i).cols;
    }
    op->declare(H);
    const Value& h = H.val(out);
    MValue& v = E.val(out);
    v.kind = h.kind;
    v.ir = h.ir;
    v.cols = h.cols;
    v.needs_grad = v.needs_grad || h.needs_grad;  // lr_feat / lr_energy / lr_les depend on the positions
    // lr_les (#544) runs its backward also for charges that do not depend on the positions (the CPU op sets its
    // input's needs_grad, as the CUDA op does): the device value gets a gradient buffer for the host op to fill
    if (op->name() == "lr_les")
      for (int i : in) E.val(i).needs_grad = E.val(i).needs_grad || H.val(i).needs_grad;
  }
  static void sync(Eng& E, int pass) {
    if (E.gpu_since_host) ++E.polar_syncs[pass];
    E.gpu_since_host = false;
    E.flush();
  }
  void forward(Eng& E) override {
    sync(E, 0);  // the inputs are written by encoded GPU work
    Engine& H = E.polar->host;
    for (int i : in) copy_to_host(E, i, false);
    MValue& v = E.val(out);
    H.val(out).data.resize(size_t(E.g.N * v.width()));
    op->forward(H, E.hg);
    copy_to_device(E, out, false);
  }
  void backward(Eng& E) override {
    sync(E, 1);  // the gradient arena clear and the downstream backward ops are only encoded
    Engine& H = E.polar->host;
    copy_to_host(E, out, true);
    for (int i : in) {
      copy_to_host(E, i, false);
      if (E.val(i).needs_grad) copy_to_host(E, i, true);  // the CPU ops accumulate into it
    }
    op->backward(H, E.hg);
    for (size_t k = 0; k < in.size(); ++k) {
      const int i = in[k];
      bool seen = false;
      for (size_t q = 0; q < k; ++q) seen = seen || in[q] == i;
      if (E.val(i).needs_grad && !seen) copy_to_device(E, i, true);
    }
  }
};

}  // namespace

namespace metal_impl {

bool polar_metal_kind(const std::string& kind) {
  return kind == "fukui" || kind == "dot_uvu" || kind == "scale_uvu" || kind == "node_mlp" || kind == "lr_feat" ||
         kind == "lr_energy" || kind == "lr_les";
}

std::unique_ptr<MOp> make_polar_metal_op(const std::string& kind, const Params& p) {
  if (!polar_metal_kind(kind)) return nullptr;
  auto op = make_polar_op(kind, p);
  if (!op) fail("polar op '" + kind + "' is not available");
  return std::make_unique<MPolarOp>(std::move(op));
}

const std::vector<MOp*>& polar_order(MetalEngineImpl& E) {
  const int group = E.polar && env_on("TM_METAL_POLAR_GROUP") ? 1 : 0;
  if (E.order_ops == E.ops.size() && E.order_group == group) return E.order;
  E.order_ops = E.ops.size();
  E.order_group = group;
  E.order_fallback.clear();
  std::vector<MOp*>& order = E.order;
  order.clear();
  for (auto& op : E.ops) order.push_back(op.get());
  if (!group) return order;
  const size_t n = E.ops.size();
  size_t first = n;
  for (size_t i = 0; i < n && first == n; ++i)
    if (polar_metal_kind(E.ops[i]->tag)) first = i;
  std::vector<int> producer(E.values.size(), -1);
  std::vector<char> host(n, 0);
  for (size_t i = first; i < n; ++i) {
    const std::string& t = E.ops[i]->tag;
    host[i] = polar_metal_kind(t);
    // GPU ops that only read their inputs and write their output (no shared scratch state, no host writes)
    if (!host[i] && t != "embed" && t != "linear" && t != "elem_linear" && t != "add" && t != "act" && t != "gate" &&
        t != "energy") {
      E.order_fallback = "op '" + t + "' after the first polar op";
      return order;
    }
    int& p = producer[size_t(E.ops[i]->out)];
    if (p >= 0) {
      E.order_fallback = "a value written twice";
      return order;
    }
    p = int(i);
  }
  std::vector<char> done(n, 0);
  auto ready = [&](size_t i) {
    for (int v : E.ops[i]->in)
      if (producer[size_t(v)] >= 0 && !done[size_t(producer[size_t(v)])]) return false;
    return true;
  };
  order.resize(first);
  while (order.size() < n) {
    const size_t before = order.size();
    for (char h = 0; h < 2; ++h)  // every ready GPU op, then every ready polar op (lowest program index first)
      for (bool more = true; more;) {
        more = false;
        for (size_t i = first; i < n && !more; ++i)
          if (!done[i] && host[i] == h && ready(i)) {
            done[i] = 1;
            order.push_back(E.ops[i].get());
            more = true;
          }
      }
    if (order.size() == before) fail("polar: the ops are not in a valid order");
  }
  return order;
}

void polar_begin_call(MetalEngineImpl& E, const double* positions) {
  if (!E.polar) return;
  Engine& H = E.polar->host;
  ++H.call_id;  // the polar ops rebuild their shared k-space geometry once per call
  if (!H.need_positions) return;
  const int64_t N = E.g.N, S = E.g.S;
  H.pos.resize(size_t(3 * N));
  const int64_t* nperm = E.node_perm.data();
  par_for(N, [&](int64_t j) {
    for (int k = 0; k < 3; ++k) H.pos[size_t(3 * j + k)] = positions[3 * nperm[j] + k];
  });
  H.g_pos.assign(size_t(3 * N), 0.0);
  H.g_strain.assign(size_t(9 * S), 0.0);
}

void polar_notices(MetalEngineImpl& E) {
  if (E.polar)
    for (const auto& m : E.polar->host.notices) E.notify(m);
}

void polar_end_call(MetalEngineImpl& E, double* forces, double* virial) {
  if (!E.polar || !E.polar->host.need_positions) return;
  Engine& H = E.polar->host;
  const int64_t N = E.g.N, S = E.g.S;
  if (forces)
    for (int64_t j = 0; j < N; ++j) {
      const int64_t u = E.node_perm[size_t(j)];
      for (int k = 0; k < 3; ++k) forces[3 * u + k] -= H.g_pos[size_t(3 * j + k)];
    }
  if (virial)
    for (int64_t s = 0; s < S; ++s)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          virial[9 * s + 3 * a + b] +=
              0.5 * (H.g_strain[size_t(9 * s + 3 * a + b)] + H.g_strain[size_t(9 * s + 3 * b + a)]);
}

void polar_set_system_inputs(MetalEngineImpl& E, int64_t S, const double* cells, const double* pbc,
                             const double* charge, const double* spin, const double* field) {
  if (!E.polar) fail("set_system_inputs: the model has no long-range (polar) ops");
  E.polar->host.set_system_inputs(S, cells, pbc, charge, spin, field);
}

void polar_host_ensure(MetalEngineImpl& E) {
  if (!E.polar) E.polar = std::make_shared<MPolarHost>(int(E.values.size()), E.n_elements, E.sh_lmax, E.r_max);
}

const double* polar_field(const MetalEngineImpl& E) { return E.polar ? E.polar->host.systems.field : nullptr; }

bool polar_long_range(const MetalEngineImpl& E) { return E.polar && E.polar->host.need_positions; }

// Over a domain decomposition (#641, with a halo and set_halo_allreduce): the host engine's long-range ops sum this
// rank's owned atoms (the halo's ghost rows masked, internal order as the host graph) over the ranks, the per-k terms
// on the first rank (Engine::lr_domain, as the CPU engine's halo); without a halo, the whole structure.
void polar_domain(MetalEngineImpl& E, bool halo) {
  if (!E.polar) return;
  Engine::LrDomain& D = E.polar->host.lr_domain;
  if (!halo || !E.lr_reduce) {
    D.ghost.clear();
    return;
  }
  D.ghost.assign(size_t(E.g.N), 0);
  for (int64_t r : E.halo.ghost_rows) D.ghost[size_t(r)] = 1;
  D.reduce = E.lr_reduce;
  D.first = E.lr_first;
}

}  // namespace metal_impl

}  // namespace turbomace

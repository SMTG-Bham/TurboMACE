// CUDA engine, node ops: species embedding, (element-dependent) linear maps, add, activations, gates, the
// NonLinear block's nl_gate, energy readout and node inputs (see cuda_engine_impl.cuh).

#include "cuda_engine_impl.cuh"
#include "cuda_kernels_common.cuh"

namespace turbomace {
namespace TM_NS {
namespace {

// ============================================================================ kernels

// ---------------------------------------------------------------- simple node ops
__global__ void k_embed(int64_t N, int64_t D, const int32_t* species, const fp* table, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t n = i / D, d = i % D;
  o[i] = table[int64_t(species[n]) * D + d];
}
__global__ void k_bias(int64_t N, int mul, const fp* b, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N * mul) y[i] += b[i % mul];
}
__global__ void k_axpy(int64_t n, fp a, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void k_add(int64_t n, const fp* a, const fp* b, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i] + b[i];
}
__global__ void k_act(int64_t n, int fn, fp cst, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = cst * d_act(fn, x[i]);
}
__global__ void k_act_bwd(int64_t n, int fn, fp cst, const fp* x, const fp* gy,
                          fp* gx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) gx[i] += gy[i] * cst * d_dact(fn, x[i]);
}

// gate: thread per (node, gated channel); scalars handled by thread u < ns
struct GateDev {
  int ns, S0, n_g, fs, fg;
  fp cs, cg;
  const int64_t *in_off, *out_off;
  const int32_t *d, *mul, *goff;
};
__global__ void k_gate(int64_t N, GateDev G, const fp* x, const fp* gy, fp* y,
                       fp* gx) {
  const int64_t n = blockIdx.x;
  const fp* s = x + n * G.S0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    if (!gy) y[n * G.ns + u] = G.cs * d_act(G.fs, s[u]);
    else gx[n * G.S0 + u] += gy[n * G.ns + u] * G.cs * d_dact(G.fs, s[u]);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = x + N * G.in_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const fp z = s[G.ns + G.goff[k] + u];
      const fp a = G.cg * d_act(G.fg, z);
      if (!gy) {
        fp* yb = y + N * G.out_off[k] + n * d * mul;
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = xb[m * mul + u] * a;
      } else {
        const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
        fp* gxb = gx + N * G.in_off[k] + n * d * mul;
        fp acc = 0;
        for (int64_t m = 0; m < d; ++m) {
          gxb[m * mul + u] += gyb[m * mul + u] * a;
          acc += gyb[m * mul + u] * xb[m * mul + u];
        }
        gx[n * G.S0 + G.ns + G.goff[k] + u] += acc * G.cg * d_dact(G.fg, z);
      }
    }
  }
}

// nl_gate (#23): the NonLinear block's node_div -> add -> gate in one pass, y = gate(x) with
// x = m1 / (a rho + b) + res; res holds only some of x's blocks (r_off: its block offset per gated block, -1 none;
// r0: for x's scalar block 0). One thread block per node, threads over channels as k_gate.
struct NlGateDev {
  int64_t r0;
  const int64_t* r_off;
  fp a, b;
};
__global__ void k_nl_gate(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res, fp* y) {
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp x = s_r ? s[u] * inv + s_r[u] : s[u] * inv;
    y[n * G.ns + u] = G.cs * d_act(G.fs, x);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    fp* yb = y + N * G.out_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp z = s_r ? s[q] * inv + s_r[q] : s[q] * inv;
      const fp a = G.cg * d_act(G.fg, z);
      if (qb)
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv + qb[m * mul + u]) * a;
      else
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv) * a;
    }
  }
}
// backward: dE/dm1 = dE/dx / (a rho + b), dE/dres = dE/dx, dE/drho = -a / (a rho + b) sum dE/dx m1 / (a rho + b);
// set_*: the first writer overwrites instead of accumulating (every element is written exactly once)
__global__ void k_nl_gate_bwd(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res,
                              const fp* gy, fp* gm, fp* gr, fp* grho, bool set_m, bool set_r, bool set_rho) {
  __shared__ fp wsum[32];
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  fp* gs = gm ? gm + n * G.S0 : nullptr;
  fp* gs_r = s_r && gr ? gr + N * R.r0 + n * G.S0 : nullptr;
  fp racc = 0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp xm = s[u] * inv;
    const fp gx = gy[n * G.ns + u] * G.cs * d_dact(G.fs, s_r ? xm + s_r[u] : xm);
    racc += gx * xm;
    if (gs) gs[u] = (set_m ? fp(0) : gs[u]) + gx * inv;
    if (gs_r) gs_r[u] = (set_r ? fp(0) : gs_r[u]) + gx;
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
    fp* gmb = gm ? gm + N * G.in_off[k] + n * d * mul : nullptr;
    fp* grb = qb && gr ? gr + N * R.r_off[k] + n * d * mul : nullptr;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp zm = s[q] * inv;
      const fp z = s_r ? zm + s_r[q] : zm;
      const fp a = G.cg * d_act(G.fg, z);
      fp acc = 0;
      for (int64_t m = 0; m < d; ++m) {
        const int64_t i = m * mul + u;
        const fp xm = xb[i] * inv;
        const fp gx = gyb[i] * a;
        acc += gyb[i] * (qb ? xm + qb[i] : xm);
        racc += gx * xm;
        if (gmb) gmb[i] = (set_m ? fp(0) : gmb[i]) + gx * inv;
        if (grb) grb[i] = (set_r ? fp(0) : grb[i]) + gx;
      }
      const fp gz = acc * G.cg * d_dact(G.fg, z);
      racc += gz * zm;
      if (gs) gs[q] = (set_m ? fp(0) : gs[q]) + gz * inv;
      if (gs_r) gs_r[q] = (set_r ? fp(0) : gs_r[q]) + gz;
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) racc += __shfl_down_sync(0xffffffffu, racc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = racc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] = (set_rho ? fp(0) : grho[n]) + -R.a * t * inv;
  }
}

__global__ void k_energy_final(int64_t N, double scale, double shift, const double* e0,
                               const int32_t* species, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] = e0[species[n]] + scale * double(o[n]) + shift;
    o[n] = fp(final[n]);
  }
}
__global__ void k_energy_add(int64_t N, const fp* x, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] += double(x[n]);
    o[n] = fp(final[n]);
  }
}
__global__ void k_node_input(int64_t N, int64_t D, const int64_t* node_perm, const double* src,
                             fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = src[node_perm[j] * D + k];
}
// one row per system (the joint embedding of per-system features, #23): row of node j is src[system[j]]
__global__ void k_node_input_sys(int64_t N, int64_t D, const int32_t* system, const double* src, fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = fp(src[int64_t(system[j]) * D + k]);
}

// ============================================================================ ops
struct CEmbed : COp {
  Irreps ir;
  DBuf<fp> table;
  explicit CEmbed(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {
    table.upload(p.reals("table"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * ir.dim;
    if (n)
      k_embed<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.species.p, table.p,
                                                     E.val(out).data.p);
  }
};

struct CLinear : COp {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<DBuf<fp>> W;
  std::vector<std::pair<int, DBuf<fp>>> bias;
  bool per_elem;
  CLinear(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      DBuf<fp> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) {
        DBuf<fp> b;
        b.upload(p.reals("b" + std::to_string(bo)));
        bias.push_back({int(bo), std::move(b)});
      }
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    // the first path into an output block overwrites it (beta 0); blocks no path writes are zeroed
    std::vector<char> written(ir_out.b.size(), 0);
    for (size_t k = 0; k < paths.size(); ++k) written[size_t(paths[k].second)] = 1;  // (element ranges cover all rows)
    for (size_t b = 0; b < ir_out.b.size(); ++b)
      if (!written[b])
        CK(cudaMemsetAsync(y + N * ir_out.b[b].off, 0, sizeof(fp) * N * ir_out.block_dim(int(b)), E.stream));
    std::vector<char> first(ir_out.b.size(), 1);
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bo)] ? 0.0 : 1.0;
      first[size_t(bo)] = 0;
      if (!per_elem) {
        E.gemm(false, false, N * d, Bo.mul, Bi.mul, 1.0, x + N * Bi.off, Bi.mul, W[k].p, Bo.mul,
               beta, y + N * Bo.off, Bo.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow, #40)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, false, (b - a) * d, Bo.mul, Bi.mul, 1.0, x + N * Bi.off + a * d * Bi.mul,
                 Bi.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 y + N * Bo.off + a * d * Bo.mul, Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      k_bias<<<nblocks(N * Bo.mul, 256), 256, 0, E.stream>>>(N, Bo.mul, bb.second.p,
                                                             y + N * Bo.off);
    }
  }
  void backward(CudaEngineImpl& E) override {
    DValue& X = E.val(in[0]);
    if (!X.needs_grad) return;
    const int64_t N = E.gv.N;
    const fp* gy = E.val(out).grad.p;
    fp* gx = X.grad.p;
    std::vector<char> first(ir_in.b.size(), ovw(0) ? 1 : 0);  // overwrite: the first path into a block sets it
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bi)] ? 0.0 : 1.0;
      first[size_t(bi)] = 0;
      if (!per_elem) {
        E.gemm(false, true, N * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off, Bo.mul, W[k].p, Bo.mul,
               beta, gx + N * Bi.off, Bi.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow, #40)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, true, (b - a) * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off + a * d * Bo.mul,
                 Bo.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 gx + N * Bi.off + a * d * Bi.mul, Bi.mul);
        }
      }
    }
  }
  bool may_overwrite(int q) const override {  // every input block is the source of some path
    if (q != 0) return false;
    std::vector<char> hit(ir_in.b.size(), 0);
    for (const auto& pq : paths) hit[size_t(pq.first)] = 1;
    return std::all_of(hit.begin(), hit.end(), [](char c) { return c != 0; });
  }
};

struct CAdd : COp {
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = E.val(in[0]).kind;
    E.val(out).ir = E.val(in[0]).ir;
    E.val(out).cols = E.val(in[0]).cols;
  }
  int64_t size(CudaEngineImpl& E) { return E.gv.N * E.val(out).width(); }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    k_add<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                 E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    for (int k = 0; k < 2; ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy<<<nblocks(n, 256), 256, 0, E.stream>>>(n, 1.0, E.val(out).grad.p,
                                                      E.val(in[k]).grad.p);
  }
};

struct CAct : COp {
  int fn;
  fp cst;
  explicit CAct(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * E.val(out).width();
    k_act<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    if (!E.val(in[0]).needs_grad) return;
    const int64_t n = E.gv.N * E.val(out).width();
    k_act_bwd<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p,
                                                     E.val(out).grad.p, E.val(in[0]).grad.p);
  }
};

struct CGate : COp {
  Irreps ir_in, ir_out;
  GateDev G{};
  DBuf<int64_t> in_off, out_off;
  DBuf<int32_t> d, mul, goff;
  explicit CGate(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = ir_in.b[0].mul;
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = p.reals("csts")[0];
    G.cg = p.reals("csts")[1];
    std::vector<int64_t> io, oo;
    std::vector<int32_t> vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      io.push_back(ir_in.b[gg[k]].off);
      oo.push_back(ir_out.b[gg[k + 1]].off);
      vd.push_back(2 * ir_in.b[gg[k]].l + 1);
      vm.push_back(ir_in.b[gg[k]].mul);
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
    G.in_off = in_off.p; G.out_off = out_off.p; G.d = d.p; G.mul = mul.p; G.goff = goff.p;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p, nullptr,
                                                    E.val(out).data.p, nullptr);
  }
  void backward(CudaEngineImpl& E) override {
    if (E.gv.N && E.val(in[0]).needs_grad)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p,
                                                    E.val(out).grad.p, nullptr, E.val(in[0]).grad.p);
  }
};

struct CNlGate : CGate {
  NlGateDev R{};
  std::vector<int64_t> res_blocks;
  DBuf<int64_t> r_off;
  std::vector<int> gated_in;  // x block of each gated entry
  explicit CNlGate(const Params& p) : CGate(p), res_blocks(p.ints("res_blocks")) {
    R.a = p.f("a");
    R.b = p.f("b");
    const auto& gg = p.ints("gated");
    std::vector<char> cov(ir_in.b.size(), 0);
    cov[0] = 1;
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      gated_in.push_back(int(gg[k]));
      cov[size_t(gg[k])] = 1;
    }
    for (int64_t rb : res_blocks)
      if (rb < 0 || rb >= int64_t(ir_in.b.size())) throw std::runtime_error("nl_gate: res block out of range");
    if (ir_in.b[0].l != 0 || !std::all_of(cov.begin(), cov.end(), [](char c) { return c != 0; }))
      throw std::runtime_error("nl_gate: every non-scalar input block must be gated");
  }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  bool may_overwrite(int) const override { return in[0] != in[1] && in[0] != in[2] && in[1] != in[2]; }
  void declare(CudaEngineImpl& E) override {
    CGate::declare(E);
    const Irreps& im = E.val(in[0]).ir;
    const Irreps& ir = E.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) throw std::runtime_error("nl_gate: input irreps do not match the gate");
    std::vector<int64_t> roff_of(ir_in.b.size(), -1);  // x block -> res block offset
    for (size_t j = 0; j < res_blocks.size(); ++j) roff_of[size_t(res_blocks[j])] = ir.b[j].off;
    R.r0 = roff_of[0];
    std::vector<int64_t> ro;
    for (int bi : gated_in) ro.push_back(roff_of[size_t(bi)]);
    r_off.upload(ro);
    R.r_off = r_off.p;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_nl_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, R, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                       E.val(in[2]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    DValue &M = E.val(in[0]), &Rh = E.val(in[1]), &Rs = E.val(in[2]);
    if (!E.gv.N || !(M.needs_grad || Rh.needs_grad || Rs.needs_grad)) return;
    k_nl_gate_bwd<<<unsigned(E.gv.N), 128, 0, E.stream>>>(
        E.gv.N, G, R, M.data.p, Rh.data.p, Rs.data.p, E.val(out).grad.p, M.needs_grad ? M.grad.p : nullptr,
        Rs.needs_grad ? Rs.grad.p : nullptr, Rh.needs_grad ? Rh.grad.p : nullptr, ovw(0), ovw(2), ovw(1));
  }
};

struct CEnergy : COp {
  double scale, shift;
  int64_t n_scaled;
  DBuf<double> e0;
  explicit CEnergy(const Params& p)
      : scale(p.f("scale")), shift(p.f("shift")), n_scaled(p.i("n_scaled")) {
    e0.upload(p.reals("e0"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    fp* o = E.val(out).data.p;
    CK(cudaMemsetAsync(o, 0, sizeof(fp) * N, E.stream));
    for (int64_t k = 0; k < n_scaled; ++k)
      k_axpy<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.val(in[k]).data.p, o);
    if (N) k_energy_final<<<nblocks(N, 256), 256, 0, E.stream>>>(
        N, scale, shift, e0.p, E.gv.species.p, o, E.final_node_energy.p + E.gv.n0);
    for (size_t k = size_t(n_scaled); k < in.size(); ++k)
      if (N) k_energy_add<<<nblocks(N, 256), 256, 0, E.stream>>>(
          N, E.val(in[k]).data.p, o, E.final_node_energy.p + E.gv.n0);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    for (size_t k = 0; k < in.size(); ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy<<<nblocks(N, 256), 256, 0, E.stream>>>(
            N, int64_t(k) < n_scaled ? scale : 1.0, E.val(out).grad.p, E.val(in[k]).grad.p);
  }
};

struct CNodeInput : COp {
  Irreps ir;
  explicit CNodeInput(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    auto it = E.inputs.find(out);
    const bool per_sys = it != E.inputs.end() && it->second.per_system;
    // per-atom rows cover the graph's nodes (NH; the view's rows when untiled), per-system rows its systems
    if (it == E.inputs.end() || it->second.n != (per_sys ? E.g.S : E.gv.NH) * ir.dim)
      throw std::runtime_error("node_input: missing or wrong-size input");
    const int64_t n = E.gv.N * ir.dim;
    if (n && per_sys)
      k_node_input_sys<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.g.system.p + E.gv.n0,
                                                              it->second.p, E.val(out).data.p);
    else if (n)
      k_node_input<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.node_perm.p,
                                                          it->second.p, E.val(out).data.p);
  }
};

}  // namespace

void launch_act(int64_t n, int fn, fp cst, const fp* x, fp* y, cudaStream_t st) {
  k_act<<<nblocks(n, 256), 256, 0, st>>>(n, fn, cst, x, y);
}

std::unique_ptr<COp> make_cuda_node_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<CEmbed>(p);
  if (kind == "linear") return std::make_unique<CLinear>(p, false);
  if (kind == "elem_linear") return std::make_unique<CLinear>(p, true);
  if (kind == "add") return std::make_unique<CAdd>();
  if (kind == "act") return std::make_unique<CAct>(p);
  if (kind == "gate") return std::make_unique<CGate>(p);
  if (kind == "nl_gate") return std::make_unique<CNlGate>(p);
  if (kind == "energy") return std::make_unique<CEnergy>(p);
  if (kind == "node_input") return std::make_unique<CNodeInput>(p);
  return nullptr;
}

}  // namespace TM_NS
}  // namespace turbomace

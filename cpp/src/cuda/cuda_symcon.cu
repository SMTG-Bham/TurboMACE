// CUDA engine, symmetric contraction: generic per-block and depth-first walk kernels and the NVRTC-specialised
// ones (gen_src; see cuda_engine_impl.cuh).

#include "cuda_nvrtc_helper.hpp"  // (before cuda_engine_impl.cuh: the HIP generic transform drops it)
#include "cuda_symcon_tree.hpp"    // (likewise: host-side coupling trees of the NVRTC kernels)
#include "cuda_engine_impl.cuh"

namespace turbomace {
namespace TM_NS {
bool linear_readout_bind(COp& op, std::function<bool(CudaEngineImpl&, bool)> hook);
bool linear_readout_args(CudaEngineImpl& E, COp& op, const fp** weights);

namespace {

// ============================================================================ kernels

// ---------------------------------------------------------------- symmetric contraction
struct SymBlockDev {
  int L, n_mono, n_store;
  int64_t P, out_off;
  const int32_t *parent, *last, *pM, *pmono;
  const fp* coef;  // [n_slots][P][C]
};
struct SymDev {
  int C, n_comp, agnostic;
  const int64_t* comp_off;  // per-node offset of the component's block
  const int32_t *comp_d, *comp_m, *el_slot;
};

__device__ __forceinline__ void sym_gather(const SymDev& d, const fp* in, int64_t N, int64_t n,
                                           int u, fp* X) {
  for (int i = 0; i < d.n_comp; ++i)
    X[i] = in[N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u];
}

__global__ void k_symcon_fwd(int64_t N, SymDev d, SymBlockDev b, const int32_t* species,
                             const fp* __restrict__ in, fp* __restrict__ O) {
  const int64_t n = blockIdx.x;
  const int u = threadIdx.x;
  if (u >= d.C) return;
  fp X[kMaxComp], V[kMaxStore], acc[2 * kMaxL + 1];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) V[i] = b.parent[i] < 0 ? X[b.last[i]] : V[b.parent[i]] * X[b.last[i]];
  const int dd = 2 * b.L + 1;
  for (int M = 0; M < dd; ++M) acc[M] = 0;
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = b.coef + int64_t(slot) * b.P * d.C + u;
  for (int64_t q = 0; q < b.P; ++q) {
    const int mo = b.pmono[q];
    fp v;
    if (mo < b.n_store) v = V[mo];
    else v = b.parent[mo] < 0 ? X[b.last[mo]] : V[b.parent[mo]] * X[b.last[mo]];
    acc[b.pM[q]] += cf[q * d.C] * v;
  }
  fp* o = O + N * b.out_off + n * dd * int64_t(d.C) + u;
  for (int M = 0; M < dd; ++M) o[M * int64_t(d.C)] = acc[M];
}

__global__ void k_symcon_bwd(int64_t N, SymDev d, SymBlockDev b, const int32_t* species,
                             const fp* __restrict__ in, const fp* __restrict__ GO,
                             fp* __restrict__ GX) {
  const int64_t n = blockIdx.x;
  const int u = threadIdx.x;
  if (u >= d.C) return;
  fp X[kMaxComp], V[kMaxStore], GV[kMaxStore], gx[kMaxComp], go[2 * kMaxL + 1];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) {
    V[i] = b.parent[i] < 0 ? X[b.last[i]] : V[b.parent[i]] * X[b.last[i]];
    GV[i] = 0;
  }
  for (int i = 0; i < d.n_comp; ++i) gx[i] = 0;
  const int dd = 2 * b.L + 1;
  const fp* gob = GO + N * b.out_off + n * dd * int64_t(d.C) + u;
  for (int M = 0; M < dd; ++M) go[M] = gob[M * int64_t(d.C)];
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = b.coef + int64_t(slot) * b.P * d.C + u;
  for (int64_t q = 0; q < b.P; ++q) {
    const int mo = b.pmono[q];
    const fp gv = cf[q * d.C] * go[b.pM[q]];
    if (mo < b.n_store) {
      GV[mo] += gv;
    } else if (b.parent[mo] < 0) {
      gx[b.last[mo]] += gv;
    } else {
      gx[b.last[mo]] += gv * V[b.parent[mo]];
      GV[b.parent[mo]] += gv * X[b.last[mo]];
    }
  }
  for (int i = b.n_store - 1; i >= 0; --i) {
    if (b.parent[i] < 0) {
      gx[b.last[i]] += GV[i];
    } else {
      gx[b.last[i]] += GV[i] * V[b.parent[i]];
      GV[b.parent[i]] += GV[i] * X[b.last[i]];
    }
  }
  for (int i = 0; i < d.n_comp; ++i)
    GX[N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u] += gx[i];
}

// Depth-first walk of the union monomial forest of every output block (TM_SYMCON_DFS): one thread per
// (node, channel), one launch for all blocks. A monomial's value and gradient live only while its subtree is walked,
// so per-thread state is the walk depth (<= correlation) instead of every stored monomial (the kernels above keep
// up to kMaxStore values and gradients per thread in local memory). walk[4 i] = {last component, depth, first pair,
// end pair} in preorder; pair p = {output slot, coefficient row in the concatenated table [n_slots][P_total][C]}.
constexpr int kWalkDepth = 8;
constexpr int kWalkOut = 64;  // output components of all blocks
struct SymWalkDev {
  int n_walk, n_out, P_total, ovw;
  const int32_t *walk, *pairs;
  const fp* coef;
  const int64_t* out_off;     // per output slot: block offset (times N)
  const int32_t *out_d, *out_m;
};
__global__ void k_symcon_fwd_walk(int64_t N, SymDev d, SymWalkDev w, const int32_t* species,
                                  const fp* __restrict__ in, fp* __restrict__ O) {
  const int64_t gid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= N * d.C) return;
  const int64_t n = gid / d.C;
  const int u = int(gid % d.C);
  fp X[kMaxComp], val[kWalkDepth], acc[kWalkOut];
  sym_gather(d, in, N, n, u, X);
  for (int s = 0; s < w.n_out; ++s) acc[s] = 0;
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = w.coef + int64_t(slot) * w.P_total * d.C + u;
  for (int i = 0; i < w.n_walk; ++i) {
    const int4 t = reinterpret_cast<const int4*>(w.walk)[i];
    const fp v = t.y == 0 ? X[t.x] : val[t.y - 1] * X[t.x];
    val[t.y] = v;
    for (int p = t.z; p < t.w; ++p) {
      const int2 pr = reinterpret_cast<const int2*>(w.pairs)[p];
      acc[pr.x] += cf[int64_t(pr.y) * d.C] * v;
    }
  }
  for (int s = 0; s < w.n_out; ++s)
    O[N * w.out_off[s] + (n * w.out_d[s] + w.out_m[s]) * int64_t(d.C) + u] = acc[s];
}
__global__ void k_symcon_bwd_walk(int64_t N, SymDev d, SymWalkDev w, const int32_t* species,
                                  const fp* __restrict__ in, const fp* __restrict__ GO,
                                  fp* __restrict__ GX) {
  const int64_t gid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= N * d.C) return;
  const int64_t n = gid / d.C;
  const int u = int(gid % d.C);
  fp X[kMaxComp], gx[kMaxComp], go[kWalkOut], val[kWalkDepth], g[kWalkDepth];
  int lst[kWalkDepth];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < d.n_comp; ++i) gx[i] = 0;
  for (int s = 0; s < w.n_out; ++s)
    go[s] = GO[N * w.out_off[s] + (n * w.out_d[s] + w.out_m[s]) * int64_t(d.C) + u];
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = w.coef + int64_t(slot) * w.P_total * d.C + u;
  int top = -1;
  auto finish = [&](int k) {
    if (k == 0) {
      gx[lst[0]] += g[0];
    } else {
      gx[lst[k]] += g[k] * val[k - 1];
      g[k - 1] += g[k] * X[lst[k]];
    }
  };
  for (int i = 0; i < w.n_walk; ++i) {
    const int4 t = reinterpret_cast<const int4*>(w.walk)[i];
    for (; top >= t.y; --top) finish(top);
    val[t.y] = t.y == 0 ? X[t.x] : val[t.y - 1] * X[t.x];
    lst[t.y] = t.x;
    fp gg = 0;
    for (int p = t.z; p < t.w; ++p) {
      const int2 pr = reinterpret_cast<const int2*>(w.pairs)[p];
      gg += cf[int64_t(pr.y) * d.C] * go[pr.x];
    }
    g[t.y] = gg;
    top = t.y;
  }
  for (; top >= 0; --top) finish(top);
  for (int i = 0; i < d.n_comp; ++i) {
    fp* dst = GX + N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u;
    *dst = (w.ovw ? fp(0) : *dst) + gx[i];
  }
}

// ============================================================================ ops

// Compile `src` with NVRTC for the engine's device (or take the cached cubin) and load it with the functions
// `fn` (null-terminated list); returns false (after logging) on failure.
bool nvrtc_load(const std::string& src, const char* name, int device, cuda_detail::DriverModule& mod,
                const char* const* fn) {
  return cuda_detail::compile_and_load(src, name, nvrtc_architecture(device), name, nullptr,
                                       [&](const std::vector<char>& cubin) {
                                         cudaFree(nullptr);  // the primary context current for the driver API
                                         if (mod.load(cubin.data()) != CUDA_SUCCESS) return false;
                                         CUfunction f = nullptr;
                                         for (const char* const* p = fn; *p; ++p)
                                           if (cuModuleGetFunction(&f, mod, *p) != CUDA_SUCCESS) {
                                             mod.reset();
                                             return false;
                                           }
                                         return true;
                                       });
}

struct CSymcon : COp {
  void bwd_reads(std::vector<int>& v) const override {
    v.push_back(in[0]);
    if (nd_op) v.push_back(nd_op->div_fold()->rho);  // (TM_SYMCON_DIV)
    if (ro_op) {  // (TM_SYMLIN: the fused readout's backward reads x and U)
      v.push_back(out);
      v.push_back(ro_op->in[1]);
      // The joint terminal kernel reads the additional energy before
      // it writes X's gradient. Those ranges must stay disjoint.
      if (joint_fb()) v.push_back(ro_op->in[2]);
    }
  }
  void bwd_grad_reads(std::vector<int>& v) const override {
    if (ro_op) v.push_back(ro_op->out);  // (TM_SYMLIN: and dE/dE_node)
  }
  COp* ro_op = nullptr;  // TM_SYMLIN: the fused readout whose passes this op's tree kernels do (ro_find), else null
  int bwd_grad_extra() const override { return nd_op ? nd_op->div_fold()->rho : -1; }
  SymconOp host;
  SymDev d{};
  DBuf<int64_t> comp_off;
  DBuf<int32_t> comp_d, comp_m, el_slot;
  struct Blk {
    SymBlockDev dev{};
    DBuf<int32_t> parent, last, pM, pmono;
    DBuf<fp> coef;
  };
  std::vector<Blk> blks;
  int threads = 32;
  cuda_detail::DriverModule jit_mod;  // NVRTC-specialised kernels (monomials, entries and indices baked in)
  CUfunction jit_fwd = nullptr, jit_bwd = nullptr;  // the (first) forward and backward kernels
  // Coupling trees (TM_SYMCON_TREE=0: the depth-first monomial walk below, A/B; cuda_symcon_tree.hpp): the NVRTC
  // kernels evaluate equivariant products with their Clebsch-Gordan coefficients in the code and weight them with
  // tree_w = R W_z, a few weights per (element, channel) instead of one folded coefficient per (output component,
  // monomial). One forward and one backward kernel (one node per thread); the depth-first walk kernels are kept for
  // models the trees do not cover. tree_state: 0 not built yet, 1 built, 2 not used.
  const bool tree_env = env_on("TM_SYMCON_TREE");
  int tree_state = 0;
  bool tree_live = false;  // the NVRTC kernels are the tree kernels
  symcon_tree::Tree tree;
  std::string tree_why;
  DBuf<fp> tree_w;  // [n_slots][tree.basis.size()][C]
  // TM_SYMCON_DIV (#746; 0 off): this op's input y = x / (a rho + b) is the output of a linear with a folded node_div
  // (fold_node_divs) and this op is its only reader. The tree backward then does the node_div's backward too
  // (symcon_bwd_tree_nd): it writes dE/dy / (a rho + b), the dE/dx the linear reads, and sets or adds dE/drho =
  // -a sum(dE/dy y) / (a rho + b), the sum over the node's channels in a fixed order (per thread, warp shuffle,
  // warps in order), from values it holds in registers. That saves the node_div backward's pass over y and dE/dy
  // (k_node_div_bwd_v; MACE-MPA-0, both layers); rho's edge_sum then runs its own backward kernel. Untiled calls,
  // C dividing 128 (a node's threads in one block), the input gradient overwritten (this op its first writer).
  COp* nd_op = nullptr;  // the linear
  bool angular_tail = false;
  bool sm80_tree = false;
  bool nd_full_block = false;  // one 128-thread block per density row
  bool nd_gen = false;   // the backward source has the kernel
  CUfunction jit_bwd_nd = nullptr;
  // TM_SYMCON_DIVF (#746; default on in fp32 engines, 1 all, 0 off): with TM_SYMCON_DIV's conditions, the forward
  // does the node_div too: the linear writes x = y (a rho + b) unscaled (no pass over y after a cuBLAS product, no
  // scale in its kernel's output) and the tree kernels read y = x * (1 / (a rho + b)) as they load it, forward
  // (symcon_fwd_tree_nd) and backward (symcon_bwd_tree_ndf), with the node_div's arithmetic: the same y, so the same
  // bits. Decided per call by the linear (NodeDivFold::consumer_fwd) before it runs: the backward then must be this
  // op's (nd_now), else no fold.
  // (fp64: the dmma linear scales its output in its epilogue for little, and the tree kernels' scale costs more)
  bool ndf_gen = false;  // the sources have the two kernels
  CUfunction jit_fwd_nd = nullptr, jit_bwd_ndf = nullptr;
  bool fwd_div_now = false;  // this call's forward read x and scaled it (the backward must too)
  void fwd_reads(std::vector<int>& v) const override {  // (rho, for that scale)
    if (nd_op && ndf_gen && nd_op->div_fold()) v.push_back(nd_op->div_fold()->rho);
  }
  bool ndf_ok(CudaEngineImpl& E) const {
    if (!ndf_gen || !jit_fwd_nd || !jit_bwd_ndf || !jit_bwd_nd || !tree_live || !jit_fwd || !nd_op || !E.tsegs.empty() ||
        E.checkpoint || E.gv.N == 0)
      return false;
    // Only the joint readout can consume unscaled rows in both passes.
    if (ro_ok(E, false))
      return jit_joint_div && E.grads_now && E.single_schedules() && E.g.N >= 64 && E.g.N <= 768 &&
             !E.gv.n0 && !E.g.counts_only && !E.geo_tiled && !E.y_tiled && joint_ok(E);
    return !E.grads_now || (E.val(in[0]).needs_grad && nd_now(E));
  }
  void nd_find(CudaEngineImpl& E) {
    static const bool on = env_int("TM_SYMCON_DIV", 1) != 0;
    static const int fv = env_int("TM_SYMCON_DIVF", -1);
    const bool fon = fv < 0 ? sizeof(fp) == 4 : fv != 0;
    if (nd_op && nd_op->div_fold()) nd_op->div_fold()->consumer_fwd_ok = nullptr;
    nd_op = nullptr;
    // The JIT is shared by graph sizes. Specialise only the channel
    // layout here and check the readout crossover on every call.
    static const bool enabled = env_on("TM_SM80_TREE") && !env_flag("TM_DETERMINISTIC") &&
                                !std::getenv("TM_CONV_ATOMIC") && !std::getenv("TM_SYMLIN") &&
                                !std::getenv("TM_SYMLIN_MAXN") && !std::getenv("TM_RO_FB") &&
                                !std::getenv("TM_SYMCON_DIV") && !std::getenv("TM_SYMCON_DIVF");
    sm80_tree = enabled && E.sm80 && E.n_sm == 108 && sizeof(fp) == 4 && host.C == 128 && !E.tf32;
    nd_full_block = (E.sm100 || sm80_tree) && host.C == 128;
    angular_tail = false;
    if (sizeof(fp) == 4 && nd_full_block && host.n_comp == 16 && host.ir_in.b.size() == 4 &&
        host.ir_in.b[0].l == 0 && host.ir_in.b[1].l == 1 && host.ir_in.b[2].l == 2 && host.ir_in.b[3].l == 3)
      for (const auto& op : E.ops)
        if (op->out == in[0]) angular_tail = linear_trim40(*op);
    nd_gen = false;
    ndf_gen = false;
    if (!on || host.C <= 0 || host.C % 32 != 0 || 128 % host.C != 0) return;
    int readers = 0;
    COp* p = nullptr;
    for (auto& op : E.ops) {
      for (int v : op->in) readers += v == in[0];
      if (op->out == in[0]) p = op.get();
    }
    if (readers != 1 || !p || !p->div_fold()) return;
    int rho_readers = 0;  // (rho read by the linear alone: its gradient's first writer stays the first)
    for (auto& op : E.ops)
      for (int v : op->in) rho_readers += v == p->div_fold()->rho;
    if (rho_readers != 1) return;
    nd_op = p;
    nd_gen = true;
    if (fon) {
      ndf_gen = true;
      p->div_fold()->consumer_fwd_ok = [this](CudaEngineImpl& E) { return ndf_ok(E); };
    }
  }
  // TM_SYMLIN (#746; 0 off, 1 small graphs (ro_ok), 2 always): the last layer's contraction (C x 0e out, C a multiple of 32 dividing 128) whose output x
  // is read by the fused readout (CReadout, TM_FUSE bit 0) alone. Its tree kernels then do the readout's passes too
  // (symcon_fwd_tree_ro, symcon_bwd_tree[_nd]_ro): the forward still writes x, stages each node's x in shared memory
  // and the node's first warp runs the readout forward on it (k_readout's ro_node: the same operations in the same
  // order, so the same bits); the backward's first warp per node recomputes z from x, writes dE/dU (and dE/d of
  // the energy's other inputs) and dz, from which each (node, channel) thread takes its dE/dx = sum_h A[x, h] dz_h in
  // registers instead of reading it back. One launch and the pass over dE/dx saved each way (two launches per call),
  // most of it on small graphs, where both kernels are latency-bound. Untiled calls (as TM_SYMCON_DIV). The dot
  // product is spread over the node's warps (ro_zpart), each lane's chain and the lanes' butterfly as ro_node's.
  SymRoShape ro_sh;
  bool ro_precision_ok = false;
  CUfunction jit_fwd_ro = nullptr, jit_bwd_ro = nullptr, jit_bwd_nd_ro = nullptr;
  // A scalar polynomial followed by the terminal readout can do both
  // passes in one warp. Keep explicit TM_SYMLIN controls on the existing
  // kernels. The scalar path also respects the TM_RO_FB opt-out.
  // One block can also own the preceding 2 x 128 -> 128 projection.
  // Its two input rows may alias their own gradients, so each block
  // stages both rows before writing either gradient. No row may alias
  // a different node or the readout's other inputs and gradients.
  CUfunction jit_fbl = nullptr;
  COp* fbl_op = nullptr;
  const fp* fbl_w[4] = {};
  bool fbl_did = false;
  bool check_fbl(CudaEngineImpl& E) {
    if (!jit_fbl || !fbl_op || !scalar_ok(E) || E.ops.size() < 3 || !fbl_op->ovw(0) || E.gv.N <= 0 || E.gv.N > 128 ||
        fbl_op->in.size() != 1 || E.ops[E.ops.size() - 3].get() != fbl_op ||
        !linear_readout_args(E, *fbl_op, fbl_w)) return false;
    const auto& R = E.val(fbl_op->in[0]);
    const auto& U = E.val(ro_op->in[1]);
    const int64_t n = E.gv.N;
    const size_t idx = E.ops.size() - 3;
    if (!R.data.p || !R.grad.p || !R.needs_grad || R.width() != 256 || !E.zero_before[idx].empty() ||
        (idx < E.replay_before.size() && !E.replay_before[idx].empty())) return false;
    const fp* g = R.grad.p;
    auto overlaps = [&](const fp* p, int64_t count) { return g < p + count && p < g + n * 256; };
    if ((g != R.data.p && overlaps(R.data.p, n * 256)) || overlaps(U.data.p, n * U.width()) ||
        overlaps(U.grad.p, n * U.width()) || overlaps(E.val(E.E_id).grad.p, n)) return false;
    if (R.data.p < U.grad.p + n * U.width() && U.grad.p < R.data.p + n * 256) return false;
    for (const auto& [p, count] : E.zero_init)
      if (overlaps(p, count)) return false;
    return true;
  }
  void find_fbl(CudaEngineImpl& E, int me) {
    if (!scalar_fb() || sizeof(fp) != 4 || me < 2 || E.ops[me - 1]->out != in[0] ||
        E.ops[me - 1]->tag != "linear" || E.ops[me - 1]->in.size() != 1 || E.ops[me - 2]->tag != "conv" ||
        E.ops[me - 2]->out != E.ops[me - 1]->in[0]) return;
    COp* p = E.ops[me - 1].get();
    if (p == fbl_op) return;
    if (!linear_readout_bind(*p, [this](CudaEngineImpl& Ex, bool bwd) {
          if (!bwd) fbl_did = check_fbl(Ex);
          return fbl_did;
        })) return;
    fbl_op = p;
  }
  CUfunction jit_fb = nullptr;
  // A density-normalized contraction can finish the last readout
  // and return both gradients in one block per 128-channel row.
  CUfunction jit_joint = nullptr, jit_joint_div = nullptr;
  bool joint_fb() const {
    static const bool on = env_on("TM_RO_FB") && !env_flag("TM_DETERMINISTIC") &&
                           !std::getenv("TM_SYMLIN_MAXN") && !std::getenv("TM_SYMLIN");
    return on && ro_op && nd_op && nd_gen && sizeof(fp) == 4 && host.C == 128 && host.n_comp == 16 &&
           ro_sh.HB == 16 && ro_sh.n_in == 3 && ro_sh.kind[0] == 2 && ro_sh.kind[1] == 0 &&
           ro_sh.kind[2] == 1 && ro_op->in.size() == 3;
  }
  // Only extend the readout crossover for the joint density kernel.
  // ndf_ok and both readout passes must agree on who scales the input.
  bool short_joint(const CudaEngineImpl& E) const {
    return E.sm80 && E.n_sm == 108 && (!E.mixed || sm80_tree) && jit_joint && joint_fb() && !std::getenv("TM_RO_FB") &&
           E.g.N <= 768 && E.single_schedules() && E.gv.N == E.g.N && !E.gv.n0 && E.last_grads &&
           !E.checkpoint && !E.energy_tiled && !E.halo.on && !E.lr && !E.alch && !E.repeated_weights &&
           !E.active_tile_rows && E.out_values.empty() && E.grad_out_values.empty();
  }
  bool joint_ok(CudaEngineImpl& E) const {
    const size_t k = E.ops.size();
    if (!jit_joint || !joint_fb() || !E.last_grads || E.replaying || E.checkpoint || E.energy_tiled || E.halo.on ||
        E.lr || E.alch || E.repeated_weights || E.active_tile_rows || !E.tsegs.empty() || !E.out_values.empty() ||
        !E.grad_out_values.empty() || E.gv.n0 != 0 || E.gv.N != E.g.N || (E.gv.N > 256 && !short_joint(E)) || k < 2 ||
        E.ops[k - 2].get() != this || E.ops.back().get() != ro_op || ro_op->out != E.E_id || E.zero_before.size() < k)
      return false;
    NodeDivFold* f = nd_now(E);
    if (!f || !ro_ok(E, true) || !ro_ok(E, false)) return false;
    const DValue& X = E.val(in[0]);
    const DValue& U = E.val(ro_op->in[1]);
    const DValue& Z = E.val(ro_op->in[2]);
    const DValue& R = E.val(f->rho);
    const DValue& Y = E.val(E.E_id);
    const int64_t n = E.gv.N;
    for (auto x : {&X, &U, &Z, &R})
      if (!x->needs_grad || !x->data.p || !x->grad.p || x->grad.p == x->grad.own.p) return false;
    if (!ovw(0) || !ro_op->ovw(1) || !ro_op->ovw(2) || !extra_ovw || !E.val(out).needs_grad || !Y.grad.p) return false;
    auto safe = [&](const DValue& x) {
      const fp* b = x.grad.p;
      const fp* e = b + n * x.width();
      auto overlaps = [&](const fp* p, int64_t len) { return p < e && b < p + len; };
      if (overlaps(Y.grad.p, n)) return false;
      for (auto y : {&X, &U, &Z, &R})
        if (overlaps(y->data.p, n * y->width()) || (&x != y && overlaps(y->grad.p, n * y->width()))) return false;
      for (const auto& [p, count] : E.zero_init)
        if (overlaps(p, count)) return false;
      return true;
    };
    for (size_t i = k - 2; i < k; ++i)
      if (!E.zero_before[i].empty() || (i < E.replay_before.size() && !E.replay_before[i].empty())) return false;
    return safe(X) && safe(U) && safe(Z) && safe(R);
  }
  bool scalar_fb() const {
    static const bool on = env_on("TM_RO_FB") && !std::getenv("TM_SYMLIN_MAXN") && !std::getenv("TM_SYMLIN");
    return on && ro_op && !nd_op && host.n_comp == 1 && host.C == 128 &&
           ro_sh.HB == 16 && ro_sh.n_in == 2 && ro_sh.kind[0] != 2 && ro_sh.kind[1] != 2 &&
           ro_op->in.size() == 2;
  }
  // Same unit energy seed as CReadout::fb_ok. The last two ops end in
  // final_node_energy and consume no external per-node energy terms.
  bool scalar_ok(CudaEngineImpl& E) const {
    const size_t k = E.ops.size();
    if (!ro_precision_ok) return false;
    if (!jit_fb || !scalar_fb() || !E.last_grads || E.replaying || E.checkpoint || E.energy_tiled || E.halo.on ||
        E.lr || E.alch || E.repeated_weights || E.active_tile_rows || !E.tsegs.empty() || !E.out_values.empty() ||
        !E.grad_out_values.empty() || E.gv.n0 != 0 || E.gv.N != E.g.N || E.gv.N > 2048 || k < 2 ||
        E.ops[k - 2].get() != this || E.ops.back().get() != ro_op || ro_op->out != E.E_id || E.zero_before.size() < k)
      return false;
    for (size_t i = k - 2; i < k; ++i)
      if (!E.zero_before[i].empty() || (i < E.replay_before.size() && !E.replay_before[i].empty())) return false;
    const DValue& X = E.val(in[0]);
    const DValue& U = E.val(ro_op->in[1]);
    const DValue& Y = E.val(E.E_id);
    const int64_t n = E.gv.N;
    if (!ovw(0) || !ro_op->ovw(1) || !E.val(out).needs_grad || !Y.grad.p) return false;
    // Two forward inputs stay live in this kernel. Their gradients must
    // survive the gradient resets and unit seed between the passes.
    auto safe = [&](const DValue& x) {
      const fp* b = x.grad.p;
      if (!x.needs_grad || !b || b == x.grad.own.p) return false;
      const fp* e = b + n * x.width();
      auto overlaps = [&](const fp* p, int64_t len) { return p < e && b < p + len; };
      if (overlaps(X.data.p, n * X.width()) || overlaps(U.data.p, n * U.width()) || overlaps(Y.grad.p, n))
        return false;
      for (const auto& [p, count] : E.zero_init)
        if (overlaps(p, count)) return false;
      return true;
    };
    return safe(X) && safe(U) && (X.grad.p + n * X.width() <= U.grad.p || U.grad.p + n * U.width() <= X.grad.p);
  }
  void ro_find(CudaEngineImpl& E) {
    static const bool on = env_int("TM_SYMLIN", 1) != 0;
    if (ro_op) ro_op->ro_by = nullptr;
    ro_op = nullptr;
    if (!on || host.C <= 0 || host.C % 32 != 0 || 128 % host.C != 0 || host.n_out != 1 || host.ir_out.b.size() != 1 ||
        host.ir_out.b[0].l != 0 || host.ir_out.b[0].mul != host.C)
      return;
    auto listed = [&](int v) {
      const auto& a = E.out_values;
      const auto& b = E.grad_out_values;
      return std::find(a.begin(), a.end(), v) != a.end() || std::find(b.begin(), b.end(), v) != b.end();
    };
    if (listed(out)) return;
    int readers = 0, me = -1, ri = -1;
    COp* r = nullptr;
    for (int i = 0; i < int(E.ops.size()); ++i) {
      COp* op = E.ops[size_t(i)].get();
      if (op == this) me = i;
      for (int v : op->in)
        if (v == out) {
          ++readers;
          r = op;
          ri = i;
        }
    }
    SymRoShape sh;
    if (readers != 1 || !r || r->in.empty() || r->in[0] != out || ri < me || !r->ro_shape(E, sh) || sh.K != host.C ||
        (sh.HB != 16 && sh.HB != 32))
      return;
    // the readout's other inputs come before this op (the kernel reads them; untiled calls run in program order)
    for (size_t q = 1; q < r->in.size(); ++q)
      for (int i = me; i < int(E.ops.size()); ++i)
        if (E.ops[size_t(i)]->out == r->in[q]) return;
    ro_op = r;
    r->ro_by = this;
    ro_sh = sh;
    find_fbl(E, me);
  }
  bool ro_ok(CudaEngineImpl& E, bool bwd) const {
    // (TM_SYMLIN=1, the default: graphs of up to TM_SYMLIN_MAXN nodes, 256 by default; past ~512 the per-node
    // block's read of A (K x HB) and its barriers cost more than the round trip saved; 2: every size)
    static const int mode = env_int("TM_SYMLIN", 1);
    static const long long maxn = env_int("TM_SYMLIN_MAXN", 256);
    if (!ro_precision_ok) return false;
    if (!ro_op || !tree_live || !E.tsegs.empty() || E.last_rows || E.replaying) return false;
    if (mode == 1 && E.gv.N > maxn && !short_joint(E)) return false;
    if (!bwd) return jit_fwd_ro != nullptr;
    // A standalone normalized forward needs the matching standalone backward.
    if (fwd_div_now) return false;
    return E.val(in[0]).needs_grad && (nd_now(E) ? jit_bwd_nd_ro : jit_bwd_ro) != nullptr;
  }
  // the forward: whether this call's forward did it (not in a replay: the energy's other inputs may be gone then)
  bool ro_did = false, fb_did = false, fb_reported = false;
  bool ro_fused(CudaEngineImpl& E, bool bwd) const override {
    return bwd ? fb_did || ro_ok(E, true) : ro_did && !E.replaying;
  }
  // FB takes the preactivation and returns its derivative in registers.
  // Only final_node_energy is live. The temporary energy slot can alias
  // the gradient of the scalar input and must not be written here.
  // the readout's device code (from k_readout's ro_node, its activation from d_act / d_dact) for the tree programs
  std::string ro_text() const {
    const SymRoShape& r = ro_sh;
    std::ostringstream o;
    const char* act[] = {"x", "x / (1.0 + exp(-x))", "tanh(x)", "fabs(x)", "1.0 / (1.0 + exp(-x))"};
    const char* dact[] = {"1.0", "s * (1.0 + x * (1.0 - s))", "1.0 - t * t", "x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0)",
                          "s * (1.0 - s)"};
    const int fn = r.fn >= 1 && r.fn <= 4 ? r.fn : 0;
    o << "struct SymRoArgs {\n  const fp *A, *b1, *w2, *U;\n  fp* o;\n  double* fin;\n  const double* e0;\n"
      << "  const fp* gE;\n  fp* gU;\n  const fp* ex[4];\n  fp* gx[4];\n  fp a[4];\n  fp b2, cst;\n"
      << "  double scale, shift;\n  int ow[4];\n  int owU, pad;\n};\n"
      << "__device__ __forceinline__ fp ro_act(fp x) { return " << act[fn] << "; }\n"
      << "__device__ __forceinline__ fp ro_dact(fp x) {\n"
      << (fn == 1 || fn == 4 ? "  const fp s = 1.0 / (1.0 + exp(-x));\n" : fn == 2 ? "  const fp t = tanh(x);\n" : "")
      << "  return " << dact[fn] << ";\n}\n"
      << "#define RO_K " << r.K << "\n#define RO_H " << r.H << "\n#define RO_UW " << r.UW << "\n#define RO_HB " << r.HB
      << "\n#define RO_NIN " << r.n_in << "\n#define RO_NSC " << r.n_scaled << "\n"
      << "#define ro_kind(k) ((k) == 0 ? " << r.kind[0] << " : (k) == 1 ? " << r.kind[1] << " : (k) == 2 ? " << r.kind[2]
      << " : " << r.kind[3] << ")\n"
      << "typedef " << (r.e64 ? "double" : "fp") << " ro_T;\n"
      << "#define RO_NW (RO_K / 32)\n#define RO_QW (RO_HB / RO_NW)\n"
      // the node's z (before U and b1) over its RO_NW warps, warp wl the h in [wl * QW, (wl + 1) * QW): each lane the
      // fma chain over k = l, l + 32, ... and the butterfly over the lanes, the same additions as ro_node's exchange
      << R"(__device__ __forceinline__ void ro_zpart(int wl, int l, const SymRoArgs& a, const fp* xs, fp* zs) {
  fp v[RO_QW];
#pragma unroll
  for (int q = 0; q < RO_QW; ++q) v[q] = 0;
#pragma unroll
  for (int k = l; k < RO_K; k += 32) {
    const fp x = xs[k];
    const fp* ar = a.A + (long long)k * RO_HB + wl * RO_QW;
#pragma unroll
    for (int q = 0; q < RO_QW; ++q) v[q] = fma(x, ar[q], v[q]);
  }
#pragma unroll
  for (int q = 0; q < RO_QW; ++q) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
    if (l == q) zs[wl * RO_QW + q] = v[q];
  }
}
// z_h of node n in lane l (lane h * 32 / HB; 0 past H), zs the node's sums from ro_zpart
template <bool FB = false>
__device__ __forceinline__ fp ro_z(long long n, int l, const SymRoArgs& a, const fp* zs, int& h, bool& mine) {
  const int o_rest = RO_HB == 32 ? 0 : 32 / RO_HB;
  h = l / (32 / RO_HB);
  mine = h < RO_H && (l & (o_rest ? o_rest - 1 : 0)) == 0;
  fp z = 0;
  if (h < RO_H) {
    z = zs[FB ? 0 : h] + a.U[n * RO_UW + h];
    if (a.b1) z += a.b1[h];
  }
  return z;
}
template <bool FB = false, bool Joint = false>
__device__ __forceinline__ void ro_fwd(long long n, int l, const SymRoArgs& a, const fp* zs, const int* species) {
  int h;
  bool mine;
  const fp z = ro_z<FB>(n, l, a, zs, h, mine);
  ro_T t = mine ? ro_T(a.cst) * ro_T(ro_act(z)) * ro_T(a.w2[h]) : ro_T(0);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  if (l == 0) {
    const ro_T e1 = t + ro_T(a.b2);
    const ro_T el = a.U[n * RO_UW + RO_H];
    ro_T acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k < RO_NSC) acc += ro_T(1) * (ro_kind(k) == 0 ? el : ro_kind(k) == 1 ? e1 : ro_T(a.ex[k][n]));
    double f = a.e0[species[n]] + a.scale * double(acc) + a.shift;
    fp ov = fp(f);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k >= RO_NSC && k < RO_NIN) {
        f += double(ro_kind(k) == 0 ? el : ro_kind(k) == 1 ? e1 : ro_T(a.ex[k][n]));
        ov = fp(f);
      }
    a.fin[n] = f;
    if (!FB && !Joint) a.o[n] = ov;
  }
}
// the backward's first part (one warp per node): dE/dU, dE/d the energy's other inputs, and dz into dzs[0, HB)
template <bool FB = false, bool Joint = false>
__device__ __forceinline__ void ro_bwd(long long n, int l, const SymRoArgs& a, const fp* zs, fp* dzs) {
  int h;
  bool mine;
  const fp z = ro_z<FB>(n, l, a, zs, h, mine);
  fp a1 = 0, a0 = 0;
  const fp g = FB || Joint ? fp(1) : a.gE[n];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (k < RO_NIN) {
      if (ro_kind(k) == 1) a1 = a.a[k];
      if (ro_kind(k) == 0) a0 = a.a[k];
      if (ro_kind(k) == 2 && a.gx[k] && l == k) {
        fp* y = a.gx[k] + n;
        *y = (a.ow[k] ? fp(0) : *y) + a.a[k] * g;
      }
    }
  const fp ge = a1 * g;
  const fp dzl = h < RO_H ? ge * a.w2[h] * a.cst * ro_dact(z) : fp(0);
  if (mine) {
    fp* gg = a.gU + n * RO_UW + h;
    *gg = a.owU ? dzl : *gg + dzl;
  }
  if (l >= RO_H && l < RO_UW) {
    const fp e = l == RO_H ? a0 * g : fp(0);
    fp* gg = a.gU + n * RO_UW + l;
    *gg = a.owU ? e : *gg + e;
  }
  const fp d = __shfl_sync(0xffffffffu, dzl, (l % RO_HB) * (32 / RO_HB));
  if (FB) *dzs = d;
  else if (l < RO_HB) dzs[l] = d;
}
)";
    return o.str();
  }
  // depth-first walk split into parts (one module per kernel, launched in order)
  std::vector<std::unique_ptr<cuda_detail::DriverModule>> part_mods;
  std::vector<CUfunction> part_fwd, part_bwd;
  std::vector<CUfunction> part_fwd_r, part_bwd_r;  // the multi-node-per-thread kernels (sym_r, sym_rb), when built
  bool jit_tried = false;
  // the multi-node kernels (sym_r nodes per thread, used from sym_min_n nodes) are the largest programs (4 to 6 times
  // the source of the one-node set, several seconds of NVRTC each when the cache is cold) and give the same bits as
  // the one-node kernels, so they are compiled on background threads when a call first reaches sym_min_n nodes,
  // and taken up by a later call (`poll_jit`) once finished; until then the one-node kernels run.
  // multi_state: 0 not asked for, 1 compiling, 2 in use, 3 given up
  std::vector<std::string> multi_srcs;
  std::vector<cuda_detail::kernel_cache::Key> multi_keys;
  // part_sources of the first call, generated by prefetch_jit and taken by build_parts (with the one-node keys), so
  // the sources are generated and hashed once (twice cost a warm first call from 8192 nodes 0.02-0.03 s)
  std::vector<std::string> kept_srcs;
  std::vector<cuda_detail::kernel_cache::Key> kept_keys;
  size_t kept_np = 0;
  std::string kept_arch;
  void drop_kept() {
    std::vector<std::string>().swap(kept_srcs);
    kept_keys.clear();
    kept_np = 0;
  }
  bool multi_on_disk = false;
  int multi_calls = 0;
  int multi_state = 0;
  // the helper process compiling the multi-node set (TM_NVRTC_HELPER, cuda_nvrtc_helper.hpp), while it runs
  std::shared_ptr<cuda_detail::nvrtc_helper::Run> multi_helper;
  ~CSymcon() override { cuda_detail::NvrtcPrefetch::get().drop(this); }
  // depth-first walk of the union monomial forest: NVRTC code generation and the generic walk kernels.
  // TM_SYMCON_DFS=0 restores the per-block kernels with every stored monomial live (A/B).
  const bool dfs = symcon_dfs_env();  // symcon_host.hpp
  bool walk_ok = false;  // the generic walk kernels can run this model
  // nodes per thread of the NVRTC depth-first kernels, forward (TM_SYMCON_ATOMS) and backward (TM_SYMCON_ATOMS_BWD); 1 = one
  // node per thread as before (A/B). Defaults 4, and 4 backward in fp32, 2 in fp64 (the 4-node fp64 backward spills: 8.1 -> 18.5 ms at 102k atoms)
  static int env_atoms(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && *e ? std::max(1, std::min(8, std::atoi(e))) : dflt;
  }
  const int sym_r = env_atoms("TM_SYMCON_ATOMS", 4);
  const int sym_rb = env_atoms("TM_SYMCON_ATOMS_BWD", sizeof(fp) == 4 ? env_atoms("TM_SYMCON_ATOMS", 4) : 2);
  // graphs below this many nodes keep one node per thread (the multi-node grid would not fill the GPU; TM_SYMCON_ATOMS_N)
  const long long sym_min_n = env_int("TM_SYMCON_ATOMS_N", 8192);
  SymWalkDev wd{};
  DBuf<int32_t> w_walk, w_pairs, w_out_d, w_out_m;
  DBuf<int64_t> w_out_off;
  DBuf<fp> w_coef;  // [n_slots][P_total][C]
  explicit CSymcon(const Params& p) : host(p) {
    std::vector<int64_t> co;
    std::vector<int32_t> cd;
    for (int i = 0; i < host.n_comp; ++i) {
      co.push_back(host.ir_in.b[host.comp_block[i]].off);
      cd.push_back(2 * host.ir_in.b[host.comp_block[i]].l + 1);
    }
    comp_off.upload(co);
    comp_d.upload(cd);
    comp_m.upload(host.comp_m);
    d.C = int(host.C);
    d.n_comp = int(host.n_comp);
    d.agnostic = host.agnostic;
    d.comp_off = comp_off.p;
    d.comp_d = comp_d.p;
    d.comp_m = comp_m.p;
    if (host.n_comp > kMaxComp) throw std::runtime_error("symcon: too many input components");
    threads = pow2_at_least(d.C);
    blks.resize(host.blocks.size());
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  void prepare(CudaEngineImpl& E) override {
    host.prepare_coefs(E.n_elements, E.present);
    el_slot.upload(host.el_slot);
    d.el_slot = el_slot.p;
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      Blk& K = blks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      if (n_store > kMaxStore) throw std::runtime_error("symcon: too many stored monomials");
      if (B.L > kMaxL) throw std::runtime_error("symcon: output l too large");
      K.parent.upload(B.parent);
      K.last.upload(B.last);
      K.pM.upload(B.pM);
      K.pmono.upload(B.pmono);
      K.coef.upload(B.coef);
      K.dev.L = B.L;
      K.dev.n_mono = int(B.n_mono);
      K.dev.n_store = n_store;
      K.dev.P = int64_t(B.pM.size());
      K.dev.out_off = host.ir_out.b[b].off;
      K.dev.parent = K.parent.p;
      K.dev.last = K.last.p;
      K.dev.pM = K.pM.p;
      K.dev.pmono = K.pmono.p;
      K.dev.coef = K.coef.p;
    }
    if (dfs) build_walk();
    if (!jit_tried) {
      jit_tried = true;
      build_jit(E);
      drop_kept();  // (build_jit may stop before build_parts)
    }
    if (tree_live) {
      // set_mixed re-prepares the engine but keeps the JIT. Use the
      // standalone readout until its accumulator matches the tree again.
      SymRoShape current;
      ro_precision_ok = ro_op && ro_op->ro_shape(E, current) && current.e64 == ro_sh.e64;
      upload_tree_w();
    }
    if (dfs && walk_ok && !jit_fwd) upload_walk();
  }

  // the union monomial forest is built by the host op (SymconOp::build_walk)
  void build_walk() { walk_ok = host.n_out <= kWalkOut && host.max_depth <= kWalkDepth; }

  // device tables of the generic walk kernels (only when the NVRTC kernels are not used)
  void upload_walk() {
    std::vector<int32_t> wk, pr, od, om;
    std::vector<int64_t> oo;
    for (const auto& w : host.walk) wk.insert(wk.end(), {w.last, w.depth, w.pb, w.pe});
    for (const auto& p : host.wpairs) pr.insert(pr.end(), {p.slot, p.qg});
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const int dd = 2 * host.blocks[b].L + 1;
      for (int m = 0; m < dd; ++m) {
        oo.push_back(host.ir_out.b[b].off);
        od.push_back(dd);
        om.push_back(m);
      }
    }
    w_walk.upload(wk);
    w_pairs.upload(pr);
    w_out_d.upload(od);
    w_out_m.upload(om);
    w_out_off.upload(oo);
    w_coef.upload(host.coef_all);
    wd.n_walk = int(host.walk.size());
    wd.n_out = host.n_out;
    wd.P_total = int(host.P_total);
    wd.walk = w_walk.p;
    wd.pairs = w_pairs.p;
    wd.coef = w_coef.p;
    wd.out_off = w_out_off.p;
    wd.out_d = w_out_d.p;
    wd.out_m = w_out_m.p;
  }

  // NVRTC source of the depth-first walk over preorder nodes [i0, i1) (one part; large walks are split so each
  // kernel stays small: NVVM compile time grows faster than linearly with the kernel size). One scope per monomial
  // holds its value w<depth> (backward: also its gradient g<depth>), so the live state is the walk depth plus the
  // accumulators. The ancestors of i0 outside the part are reopened (values recomputed, no pairs). Part 0 writes
  // every output (and honours ovw for every input gradient); later parts add what they touch, launched in order.
  std::string gen_part_dfs(int i0, int i1, bool fwd, int R = 1) const {
    const auto& W = host.walk;
    const auto& WP = host.wpairs;
    const bool first = i0 == 0;
    std::ostringstream o;
    o.precision(17);
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    std::string params;
    for (size_t b = 0; b < host.blocks.size(); ++b) params += ", const fp* __restrict__ cf" + std::to_string(b);
    if (fwd)
      o << "extern \"C\" __global__ void symcon_fwd_jit(long long N, int C, const int* __restrict__ species, "
           "const int* __restrict__ el_slot, const fp* __restrict__ in, fp* __restrict__ O"
        << params << ") {\n";
    else
      o << "extern \"C\" __global__ void symcon_bwd_jit(long long N, int C, const int* __restrict__ species, "
           "const int* __restrict__ el_slot, const fp* __restrict__ in, const fp* __restrict__ GO, "
           "fp* __restrict__ GX"
        << params << ", int ovw) {\n";
    // ancestors of i0 (the nearest earlier node of each smaller depth)
    std::vector<int> anc(size_t(W[size_t(i0)].depth), -1);
    for (int j = i0 - 1, need = W[size_t(i0)].depth - 1; j >= 0 && need >= 0; --j)
      if (W[size_t(j)].depth == need) anc[size_t(need--)] = j;
    std::vector<char> comp_used(size_t(host.n_comp), 0), slot_used(size_t(host.n_out), 0), blk_used(host.blocks.size(), 0);
    for (int a : anc) comp_used[size_t(W[size_t(a)].last)] = 1;
    for (int i = i0; i < i1; ++i) {
      comp_used[size_t(W[size_t(i)].last)] = 1;
      for (int p = W[size_t(i)].pb; p < W[size_t(i)].pe; ++p) {
        slot_used[size_t(WP[size_t(p)].slot)] = 1;
        blk_used[size_t(WP[size_t(p)].blk)] = 1;
      }
    }
    auto wexpr = [](const SymconOp::WalkNode& w, const std::string& s) {
      return w.depth == 0 ? "x" + std::to_string(w.last) + s
                          : "w" + std::to_string(w.depth - 1) + s + " * x" + std::to_string(w.last) + s;
    };
    auto out_at = [&](int b, int m, const char* arr, const std::string& n) {
      const int dd = 2 * host.blocks[size_t(b)].L + 1;
      return std::string(arr) + "[N * " + std::to_string(host.ir_out.b[size_t(b)].off) + "LL + (" + n + " * " +
             std::to_string(dd) + "LL + " + std::to_string(m) + ") * C + u]";
    };
    // the walk for K atoms n[0..K) (K == 1: node `n`, plain names; K > 1: R atoms sharing one slot, names suffixed
    // _<r>, each coefficient loaded once for all of them). `ok` gives the store predicate of atom r ("" = none).
    auto body = [&](int K, const std::vector<std::string>& nn, const std::vector<std::string>& ok,
                    const std::string& slot_expr) {
      auto sf = [&](int r) { return K == 1 ? std::string() : "_" + std::to_string(r); };
      auto pre = [&](int r) { return ok[size_t(r)].empty() ? std::string("  ") : "  if (" + ok[size_t(r)] + ") "; };
      for (int i = 0; i < host.n_comp; ++i) {
        if (!comp_used[size_t(i)]) continue;
        const auto& B = host.ir_in.b[host.comp_block[i]];
        for (int r = 0; r < K; ++r)
          o << "  const fp x" << i << sf(r) << " = in[N * " << B.off << "LL + (" << nn[size_t(r)] << " * "
            << 2 * B.l + 1 << "LL + " << host.comp_m[i] << ") * C + u];\n";
      }
      o << "  const int slot = " << slot_expr << ";\n";
      for (size_t b = 0; b < host.blocks.size(); ++b)
        if (blk_used[b])
          o << "  const fp* c" << b << " = cf" << b << " + (long long)slot * " << host.blocks[b].pM.size()
            << "LL * C + u;\n";
      std::vector<int32_t> lasts;  // last component of each open scope
      if (fwd) {
        for (int sl = 0; sl < host.n_out; ++sl)
          if (first || slot_used[size_t(sl)])
            for (int r = 0; r < K; ++r) o << "  fp a" << sl << sf(r) << " = 0;\n";
        auto openw = [&](const SymconOp::WalkNode& w) {
          for (int r = 0; r < K; ++r)
            o << "const fp w" << w.depth << sf(r) << " = " << wexpr(w, sf(r)) << ";\n";
        };
        for (int a : anc) {
          o << "{ ";
          openw(W[size_t(a)]);
        }
        int open = int(anc.size());
        for (int i = i0; i < i1; ++i) {
          const auto& w = W[size_t(i)];
          for (; open > w.depth; --open) o << "}\n";
          o << "{ ";
          openw(w);
          for (int p = w.pb; p < w.pe; ++p) {
            const std::string cq = "c" + std::to_string(WP[size_t(p)].blk) + "[" + std::to_string(WP[size_t(p)].q) + "LL * C]";
            if (K == 1) {
              o << "a" << WP[size_t(p)].slot << " += " << cq << " * w" << w.depth << ";\n";
            } else {
              o << "{ const fp cq = " << cq << ";";
              for (int r = 0; r < K; ++r)
                o << " a" << WP[size_t(p)].slot << sf(r) << " += cq * w" << w.depth << sf(r) << ";";
              o << " }\n";
            }
          }
          open = w.depth + 1;
        }
        for (; open > 0; --open) o << "}\n";
        for (size_t b = 0; b < host.blocks.size(); ++b)
          for (int m = 0; m < 2 * host.blocks[b].L + 1; ++m) {
            const int sl = host.slot_base[b] + m;
            for (int r = 0; r < K; ++r) {
              if (first) o << pre(r) << out_at(int(b), m, "O", nn[size_t(r)]) << " = a" << sl << sf(r) << ";\n";
              else if (slot_used[size_t(sl)])
                o << pre(r) << out_at(int(b), m, "O", nn[size_t(r)]) << " += a" << sl << sf(r) << ";\n";
            }
          }
      } else {
        for (int i = 0; i < host.n_comp; ++i)
          if (comp_used[size_t(i)])
            for (int r = 0; r < K; ++r) o << "  fp gx" << i << sf(r) << " = 0;\n";
        for (size_t b = 0; b < host.blocks.size(); ++b)
          for (int m = 0; m < 2 * host.blocks[b].L + 1; ++m)
            if (slot_used[size_t(host.slot_base[b] + m)])
              for (int r = 0; r < K; ++r)
                o << "  const fp go" << host.slot_base[b] + m << sf(r) << " = "
                  << out_at(int(b), m, "GO", nn[size_t(r)]) << ";\n";
        auto close = [&]() {
          const int k = int(lasts.size()) - 1;
          const int l = lasts.back();
          for (int r = 0; r < K; ++r) {
            if (k == 0) o << "gx" << l << sf(r) << " += g0" << sf(r) << "; ";
            else
              o << "gx" << l << sf(r) << " += g" << k << sf(r) << " * w" << k - 1 << sf(r) << "; g" << k - 1 << sf(r)
                << " += g" << k << sf(r) << " * x" << l << sf(r) << "; ";
          }
          o << "}\n";
          lasts.pop_back();
        };
        auto openw = [&](const SymconOp::WalkNode& w) {
          for (int r = 0; r < K; ++r)
            o << "const fp w" << w.depth << sf(r) << " = " << wexpr(w, sf(r)) << "; fp g" << w.depth << sf(r) << " = 0;\n";
        };
        for (int a : anc) {
          o << "{ ";
          openw(W[size_t(a)]);
          lasts.push_back(W[size_t(a)].last);
        }
        for (int i = i0; i < i1; ++i) {
          const auto& w = W[size_t(i)];
          while (int(lasts.size()) > w.depth) close();
          o << "{ ";
          openw(w);
          for (int p = w.pb; p < w.pe; ++p) {
            const std::string cq = "c" + std::to_string(WP[size_t(p)].blk) + "[" + std::to_string(WP[size_t(p)].q) + "LL * C]";
            if (K == 1) {
              o << "g" << w.depth << " += " << cq << " * go" << WP[size_t(p)].slot << ";\n";
            } else {
              o << "{ const fp cq = " << cq << ";";
              for (int r = 0; r < K; ++r)
                o << " g" << w.depth << sf(r) << " += cq * go" << WP[size_t(p)].slot << sf(r) << ";";
              o << " }\n";
            }
          }
          lasts.push_back(w.last);
        }
        while (!lasts.empty()) close();
        for (int i = 0; i < host.n_comp; ++i) {
          const auto& B = host.ir_in.b[host.comp_block[i]];
          for (int r = 0; r < K; ++r) {
            const std::string at = "GX[N * " + std::to_string(B.off) + "LL + (" + nn[size_t(r)] + " * " +
                                   std::to_string(2 * B.l + 1) + "LL + " + std::to_string(host.comp_m[i]) + ") * C + u]";
            if (first)
              o << pre(r) << at << " = (ovw ? (fp)0 : " << at << ") + "
                << (comp_used[size_t(i)] ? "gx" + std::to_string(i) + sf(r) : "(fp)0") << ";\n";
            else if (comp_used[size_t(i)])
              o << pre(r) << at << " += gx" << i << sf(r) << ";\n";
          }
        }
      }
    };
    if (R <= 1) {
      o << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= N * C) return;\n"
        << "  const long long n = gid / C;\n  const int u = (int)(gid % C);\n";
      body(1, {"n"}, {""}, std::string("el_slot[") + (host.agnostic ? "0" : "species[n]") + "]");
    } else {
      // R consecutive nodes per thread (consecutive nodes mostly share an element, so one coefficient load serves R
      // multiply-adds: the one-node kernel issues one load per FMA). A node past the end or of another element than
      // the first is not stored by the group; those of another element are run alone afterwards.
      o << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        << "  const long long n0 = (gid / C) * " << R << "LL;\n  if (n0 >= N) return;\n  const int u = (int)(gid % C);\n";
      std::vector<std::string> nn, ok;
      o << "  const int sl0 = " << (host.agnostic ? "el_slot[0]" : "el_slot[species[n0]]") << ";\n";
      for (int r = 0; r < R; ++r) {
        o << "  const long long m" << r << " = n0 + " << r << "LL < N ? n0 + " << r << "LL : N - 1;\n";
        o << "  const bool ok" << r << " = n0 + " << r << "LL < N" << (host.agnostic || r == 0 ? "" : " && el_slot[species[m" + std::to_string(r) + "]] == sl0")
          << ";\n";
        nn.push_back("m" + std::to_string(r));
        ok.push_back("ok" + std::to_string(r));
      }
      o << "  {\n";
      body(R, nn, ok, "sl0");
      o << "  }\n";
      if (!host.agnostic) {
        o << "  if (";
        for (int r = 1; r < R; ++r) o << (r > 1 ? " || " : "") << "(n0 + " << r << "LL < N && !ok" << r << ")";
        o << ") {\n";
        for (int r = 1; r < R; ++r) {
          o << "  if (n0 + " << r << "LL < N && !ok" << r << ") {\n  const long long n = n0 + " << r << "LL;\n";
          body(1, {"n"}, {""}, "el_slot[species[n]]");
          o << "  }\n";
        }
        o << "  }\n";
      }
    }
    o << "}\n";
    return o.str();
  }


  // ---- coupling trees (TM_SYMCON_TREE)
  // build the trees once (element-independent); false: the depth-first walk kernels run
  bool tree_ok() {
    if (tree_state) return tree_state == 1;
    tree_state = 2;
    if (!tree_env || !dfs) return false;
    const auto t0 = std::chrono::steady_clock::now();
    symcon_tree::Input in;
    for (const auto& b : host.ir_in.b) in.in_lp.push_back({b.l, b.p});
    for (const auto& b : host.ir_out.b) in.out_lp.push_back({b.l, b.p});
    for (const auto& B : host.blocks) {
      symcon_tree::Input::Blk k;
      k.mono.resize(size_t(B.n_mono));
      for (int64_t i = 0; i < B.n_mono; ++i) {
        for (int32_t c = int32_t(i); c >= 0; c = B.parent[size_t(c)]) k.mono[size_t(i)].push_back(B.last[size_t(c)]);
        std::sort(k.mono[size_t(i)].begin(), k.mono[size_t(i)].end());
      }
      k.uM = B.uM;
      k.umono = B.umono;
      k.uk = B.uk;
      k.uval = B.uval;
      k.K = B.K;
      in.blk.push_back(std::move(k));
    }
    // (TM_SYMCON_TREE_MAX: the largest tree kernel, in product terms; larger trees keep the depth-first walk, which
    // is compiled in parts)
    const long long lim = env_int("TM_SYMCON_TREE_MAX", 4000);
    if (symcon_tree::build(in, tree, &tree_why) && tree.n_terms <= lim) tree_state = 1;
    else if (tree_why.empty()) tree_why = "more than TM_SYMCON_TREE_MAX product terms";
    if (env_flag("TM_DEBUG")) {
      int nv = 0;
      for (const auto& nd : tree.nodes) nv += 2 * nd.l + 1;
      fprintf(stderr, "symcon: coupling trees %s (%zu products, %d values, %d terms, %zu weights per element and channel, "
              "max residual %.1e, max |R| %.2g, %.1f ms)%s%s\n", tree_state == 1 ? "in use" : "not used", tree.nodes.size(), nv,
              tree.n_terms, tree.basis.size(), tree.max_res, tree.max_r,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
              tree_state == 1 ? "" : ": ", tree_state == 1 ? "" : tree_why.c_str());
    }
    return tree_state == 1;
  }
  // the weights of the present elements: tree_w[slot][e][u] = sum_k r_e[k] W_el[k][u] (float64, stored as fp)
  void upload_tree_w() {
    const size_t nw = tree.basis.size(), C = size_t(host.C);
    std::vector<int32_t> el_of(size_t(host.n_slots), 0);
    for (size_t el = 0; el < host.el_slot.size(); ++el)
      if (host.el_slot[el] >= 0 && host.el_slot[el] < host.n_slots) el_of[size_t(host.el_slot[el])] = int32_t(el);
    std::vector<fp> w(size_t(host.n_slots) * nw * C);
    std::vector<double> acc(C);
    for (int s = 0; s < host.n_slots; ++s) {
      const size_t el = size_t(host.agnostic ? 0 : el_of[size_t(s)]);
      for (size_t e = 0; e < nw; ++e) {
        const auto& be = tree.basis[e];
        const auto& B = host.blocks[size_t(be.blk)];
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t k = 0; k < B.K; ++k) {
          const double r = be.r[size_t(k)];
          if (r == 0.0) continue;
          const double* Wk = B.W.data() + (int64_t(el) * B.K + k) * int64_t(C);
          for (size_t u = 0; u < C; ++u) acc[u] += r * Wk[u];
        }
        for (size_t u = 0; u < C; ++u) w[(size_t(s) * nw + e) * C + u] = fp(acc[u]);
      }
    }
    tree_w.upload(w);
  }
  // NVRTC source of the tree kernels (one thread per (node, channel)). The products are walked depth first, one
  // scope per product holding its values v<depth>_<M> (backward: and its gradients g<depth>_<M>), so the live state is
  // the inputs (and their gradients), the outputs and one product per depth; each weight is read once.
  // divf (TM_SYMCON_DIVF): nd kernels that read x and scale it (forward symcon_fwd_tree_nd, backward symcon_bwd_tree_ndf)
  // ro (TM_SYMLIN): the variant that does the fused readout's pass too (symcon_*_ro; one 0e output slot; never divf:
  // ndf_ok leaves the calls that fuse the readout to the nd kernels)
  // (the backward's `in` and `GX` may be the same array, COp::grad_in_place: no __restrict__)
  std::string gen_tree(bool fwd, bool nd = false, bool plain = false, bool divf = false, bool ro = false,
                       bool fb = false, bool pair = false, bool joint = false) const {
    auto body = [](const std::string& k) { return k.substr(k.find('\n') + 1); };  // (without the typedef)
    if (!nd && !plain && !divf && !ro) {  // the program: one typedef, then its kernels
      std::string s;
      if (!fwd && nd_gen) {  // (both backward kernels in one program)
        s = gen_tree(false, true) + body(gen_tree(false, false, true)) +
            (ndf_gen ? body(gen_tree(false, true, true, true)) : std::string());
      } else {
        s = gen_tree(fwd, false, true);
        if (fwd && ndf_gen) s += body(gen_tree(true, true, true, true));
      }
      if (ro_op) {  // (TM_SYMLIN) the readout's code and the fused kernels
        s += ro_text() + body(gen_tree(fwd, false, false, false, true));
        if (!fwd && nd_gen) s += body(gen_tree(false, true, false, false, true));
        if (!fwd && joint_fb()) s += body(gen_tree(false, true, false, false, true, false, false, true));
        if (!fwd && joint_fb() && ndf_gen && sm80_tree)
          s += body(gen_tree(false, true, false, true, true, false, false, true));
        if (!fwd && scalar_fb()) {
          s += body(gen_tree(false, false, false, false, true, true));
          if (fbl_op) s += body(gen_tree(false, false, false, false, true, true, true));
        }
      }
      return s;
    }
    const std::string sfx = joint ? (divf ? "_joint_div" : "_joint") : pair ? "_fbl" : fb ? "_fb" : ro ? "_ro" : "";
    std::string ro_arg = ro ? ", const SymRoArgs ra" : "";
    if (pair)
      ro_arg += ", const fp* __restrict__ w0, const fp* __restrict__ w1, "
                "const fp* __restrict__ t0, const fp* __restrict__ t1";
    const auto& T = tree;
    std::ostringstream o;
    o.precision(17);
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    const int64_t C = host.C;
    const size_t nw = T.basis.size();
    std::vector<int> offs(host.ir_in.b.size() + 1, 0);  // first component of each input block
    for (size_t j = 0; j < host.ir_in.b.size(); ++j) offs[j + 1] = offs[j] + 2 * host.ir_in.b[j].l + 1;
    // the weights of each product (-1 - j: input block j)
    std::map<int, std::vector<int>> wts;
    for (size_t e = 0; e < nw; ++e) wts[T.basis[e].node].push_back(int(e));
    auto lit = [](double c) {
      std::ostringstream s;
      s.precision(17);
      s << "(fp)" << c;
      return s.str();
    };
    auto xs = [](int i) { return "x" + std::to_string(i); };
    auto vs = [](int d, int m) { return "v" + std::to_string(d) + "_" + std::to_string(m); };
    auto gs = [](int d, int m) { return "g" + std::to_string(d) + "_" + std::to_string(m); };
    auto out_slot = [&](int e, int M) { return host.slot_base[size_t(T.basis[size_t(e)].blk)] + M; };
    auto values = [&](const symcon_tree::Node& nd) {  // const fp v<d>_<M> = sum of terms;
      for (int M = 0; M < 2 * nd.l + 1; ++M) {
        o << "const fp " << vs(nd.depth, M) << " = ";
        bool any = false;
        for (const auto& t : nd.terms) {
          if (t.M != M) continue;
          const std::string a = nd.parent < 0 ? xs(t.a) : vs(nd.depth - 1, t.a);
          o << (any ? " + " : "") << lit(t.c) << " * (" << a << " * " << xs(t.b) << ")";
          any = true;
        }
        o << (any ? "" : "(fp)0") << ";\n";
      }
    };
    o << "extern \"C\" __global__ void __launch_bounds__(" << (pair ? 512 : 128) << ") "
      << (fwd && nd ? "symcon_fwd_tree_nd(long long N, const int* __restrict__ species, const int* __restrict__ el_slot, "
                      "const fp* __restrict__ in, fp* __restrict__ O, const fp* __restrict__ wt, const fp* __restrict__ rho, "
                      "fp a, fp b) {\n"
          : fwd ? "symcon_fwd_tree" + sfx + "(long long N, const int* __restrict__ species, const int* __restrict__ el_slot, "
                "const fp* __restrict__ in, fp* __restrict__ O, const fp* __restrict__ wt" + ro_arg + ") {\n"
              : nd && divf && !joint ? "symcon_bwd_tree_ndf(long long N, const int* __restrict__ species, const int* __restrict__ el_slot, "
                     "const fp* in, const fp* __restrict__ GO, fp* GX, const fp* __restrict__ wt, "
                     "int ovw, const fp* __restrict__ rho, fp a, fp b, fp* __restrict__ grho, int set_grho) {\n"
              : nd ? "symcon_bwd_tree_nd" + sfx + "(long long N, const int* __restrict__ species, const int* __restrict__ el_slot, "
                     "const fp* in, const fp* __restrict__ GO, fp* GX, const fp* __restrict__ wt, "
                     "int ovw, const fp* __restrict__ rho, fp a, fp b, fp* __restrict__ grho, int set_grho" + ro_arg + ") {\n"
                   : "symcon_bwd_tree" + sfx + "(long long N, const int* __restrict__ species, const int* __restrict__ el_slot, " +
                     "const fp* in, const fp* __restrict__ GO, fp* GX, const fp* __restrict__ wt, "
                     "int ovw" + ro_arg + ") {\n")
      << "  const int C = " << C << ";\n"
      << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n";
    // (ro: GO is the forward's output x, the readout's input; the readout's dE/dx is computed below)
    // With 128 channels, both density launches use exactly N blocks.
    // Every thread owns a valid channel, including on the last node.
    if (fb) {
      if (pair) {
        // Match k_lin_small<4,2,...> in both directions. Each of the
        // four groups consumes 16 successive features per 64-column
        // chunk, then the partial sums are added in group order.
        o << R"(  const int n = blockIdx.x, tx = threadIdx.x, k = tx % 128, jj = tx / 128;
  constexpr int S = 4;
  __shared__ fp xx[2][128], p[S][128], gs[128];
  fp* ps = p[0];
  if (!jj) {
    xx[0][k] = in[n * 128 + k];
    xx[1][k] = in[(N + n) * 128 + k];
  }
  __syncthreads();
  fp a0x = 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const fp* w = (r < 2) ? w0 : w1;
    const int off = 64 * (r & 1) + 16 * jj;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      a0x = fma(xx[r >> 1][off + i], w[(off + i) * 128 + k], a0x);
  }
  p[jj][k] = a0x;
  __syncthreads();
  if (!jj) {
    fp v = ps[k];
#pragma unroll
    for (int j = 1; j < S; ++j) v += p[j][k];
    ps[k] = v;
  }
  __syncthreads();
  if (tx < 32) {
)";
      } else {
        o << "  const long long n = gid >> 5;\n  if (n >= N) return;\n";
      }
      o << R"(
  const bool valid = true;
  const int lane = threadIdx.x & 31;
  fp ar[4][16], v[16] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int u = lane + 32 * j;
)";
    } else if (angular_tail && !nd && !ro) {
      // Pack four eight-channel groups in a warp, leaving five whole warps
      // for the first 40 channels of each four-atom group. CUDA sectors
      // stay aligned. For a partial final group use the standard indexing.
      o << "  if (gid >= N * C) return;\n"
        << "  long long n = gid / C; int u = int(gid % C);\n"
        << "  const long long n0 = n & ~3LL;\n"
        << "  if (n0 + 3 < N) {\n"
        << "    const int k = int(gid % (4 * C));\n"
        << "    n = n0 + (k < 128 ? k / 32 : (k / 8) % 4);\n"
        << "    u = k < 128 ? k % 32 : (k / 32) * 8 + k % 8;\n"
        << "  }\n";
    } else if (nd_full_block && nd && (!ro || (sm80_tree && joint)))
      o << "  const bool valid = true; const long long n = blockIdx.x; const int u = threadIdx.x;\n";
    else if ((nd && !fwd) || ro)  // (every thread reaches the block's barrier: past the last node, the last node's values, nothing written)
      o << "  const bool valid = gid < N * C;\n  const long long n = valid ? gid / C : N - 1;\n  const int u = (int)(gid % C);\n";
    else o << "  if (gid >= N * C) return;\n  const long long n = gid / C;\n  const int u = (int)(gid % C);\n";
    auto inputs = [&]() {
      // (divf: y = x * (1 / (a rho + b)), as k_node_div_v and the linears' scaled outputs compute it)
      // (the scale is not kept through the walk: the backward recomputes it, the same value, for its outputs)
      if (divf) {
        for (int i = 0; i < int(host.n_comp); ++i) o << "  fp " << xs(i) << ";\n";
        o << "  {\n    const fp inv0 = (fp)1 / (a * rho[n] + b);\n";
      }
      for (int i = 0; i < int(host.n_comp); ++i) {
        const auto& B = host.ir_in.b[size_t(host.comp_block[size_t(i)])];
        if (pair) {
          o << "  const fp " << xs(i) << " = ps[u];\n";
          continue;
        }
        o << (divf ? "    " : "  const fp ") << xs(i) << " = in[N * " << B.off << "LL + (n * " << 2 * B.l + 1 << "LL + "
          << host.comp_m[size_t(i)] << ") * C + u]" << (divf ? " * inv0" : "") << ";\n";
      }
      if (divf) o << "  }\n";
      // One prepared weight slot always has index zero. The nullable
      // slot table keeps this program valid across changes of species.
      if (sm80_tree)
        o << "  const fp* w = wt + (el_slot ? (long long)el_slot[" << (host.agnostic ? "0" : "species[n]") << "] * "
          << nw * size_t(C) << "LL : 0LL) + u;\n";
      else
        o << "  const fp* w = wt + (long long)el_slot[" << (host.agnostic ? "0" : "species[n]") << "] * " << nw * size_t(C)
          << "LL + u;\n";
    };
    inputs();
    auto out_at = [&](int s, const char* arr) {
      int b = 0;
      while (b + 1 < int(host.slot_base.size()) && host.slot_base[size_t(b + 1)] <= s) ++b;
      const int dd = 2 * host.blocks[size_t(b)].L + 1;
      return std::string(arr) + "[N * " + std::to_string(host.ir_out.b[size_t(b)].off) + "LL + (n * " +
             std::to_string(dd) + "LL + " + std::to_string(s - host.slot_base[size_t(b)]) + ") * C + u]";
    };
    // A product of two angular inputs and all its first derivatives vanish when
    // those inputs vanish. Keep one-angular terms backward, including their
    // contribution to dE/dx. Test the actual values for the active kernel.
    const bool packed = angular_tail && !ro && !nd;
    std::vector<int> angular;
    if (packed) {
      for (const auto& node : T.nodes) {
        int parent = node.parent < 0 ? int(node.parent != -1) : angular[size_t(node.parent)];
        angular.push_back(parent + int(node.j != 0));
      }
      o << "  const bool zeros = (u >= 40)";
      for (int j = 1; j < 16; ++j) o << " & (" << xs(j) << " == (fp)0)";
      o << ";\n";
    }
    bool sparse = false;
    auto emit_roots = [&](auto& visit) {
      if (packed) {
        o << "  if (zeros) {\n";
        sparse = true;
        for (int r : T.roots) visit(r);
        sparse = false;
        o << "  } else {\n";
      }
      for (int r : T.roots) visit(r);
      if (packed) o << "  }\n";
    };
    auto input_weights = [&](bool f) {  // degree-1 weights: the input blocks themselves
      for (const auto& [node, es] : wts) {
        if (node >= 0) continue;
        const int j = -1 - node, l = host.ir_in.b[size_t(j)].l;
        for (int e : es) {
          o << "  { const fp we = w[" << e << "LL * C];";
          for (int M = 0; M < 2 * l + 1; ++M)
            if (f) o << " a" << out_slot(e, M) << " += we * " << xs(offs[size_t(j)] + M) << ";";
            else o << " gx" << offs[size_t(j)] + M << " += we * go" << out_slot(e, M) << ";";
          o << " }\n";
        }
      }
    };
    // (TM_SYMLIN) every warp of the node its share of the readout's z, from x in ro_x
    const char* zpart = "  ro_zpart((threadIdx.x % C) >> 5, threadIdx.x & 31, ra, ro_x + (threadIdx.x / C) * C, ro_zs + (threadIdx.x / C) * RO_HB);\n  __syncthreads();\n";
    if (fwd || fb || joint) {
      for (int s = 0; s < host.n_out; ++s) o << "  fp a" << s << " = 0;\n";
      input_weights(true);
      std::function<void(int)> walk = [&](int i) {
        if (sparse && angular[size_t(i)] > int(!fwd)) return;
        const auto& nd = T.nodes[size_t(i)];
        o << "{\n";
        values(nd);
        auto it = wts.find(i);
        if (it != wts.end())
          for (int e : it->second) {
            o << "{ const fp we = w[" << e << "LL * C];";
            for (int M = 0; M < 2 * nd.l + 1; ++M) o << " a" << out_slot(e, M) << " += we * " << vs(nd.depth, M) << ";";
            o << " }\n";
          }
        for (int k : nd.kids) walk(k);
        o << "}\n";
      };
      emit_roots(walk);
      if (fb) {
        // One warp per node. Keep the 4 channel rows of A in registers
        // for the reverse. Fold pairs of hidden columns while exchanging
        // partial sums so lane 2*h receives column h in the usual order.
        if constexpr (std::is_same_v<fp, double>)
          o << R"(
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const double2 q = reinterpret_cast<const double2*>(ra.A + u * 16)[k];
      ar[j][2 * k] = q.x; ar[j][2 * k + 1] = q.y;
    }
)";
        else
          o << R"(
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 q = reinterpret_cast<const float4*>(ra.A + u * 16)[k];
      ar[j][4 * k] = q.x; ar[j][4 * k + 1] = q.y;
      ar[j][4 * k + 2] = q.z; ar[j][4 * k + 3] = q.w;
    }
)";
        o << R"(#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = fma(a0, ar[j][k], v[k]);
  }
#pragma unroll
  for (int d = 16; d > 1; d >>= 1) {
    const bool hi = (lane & d) != 0;
#pragma unroll
    for (int k = 0; k < d / 2; ++k) {
      const fp a = hi ? v[k] : v[k + d / 2], b = hi ? v[k + d / 2] : v[k];
      v[k] = b + __shfl_xor_sync(0xffffffffu, a, d);
    }
  }
  v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
  ro_fwd<true>(n, lane, ra, v, species);
  fp dz;
  ro_bwd<true>(n, lane, ra, v, &dz);
  fp da[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) da[k] = __shfl_sync(0xffffffffu, dz, k);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int u = lane + 32 * j;
    fp go0 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) go0 = fma(ar[j][k], da[k], go0);
)";
        inputs();
      } else if (!joint) {
        for (int s = 0; s < host.n_out; ++s) o << "  " << (ro ? "if (valid) " : "") << out_at(s, "O") << " = a" << s << ";\n";
        if (ro)  // (TM_SYMLIN) the node's x in shared memory, the readout forward by the node's first warp
          o << "  __shared__ fp ro_x[128];\n  __shared__ fp ro_zs[(128 / C) * RO_HB];\n  ro_x[threadIdx.x] = a0;\n"
            << "  __syncthreads();\n" << zpart
            << "  if (((threadIdx.x >> 5) * 32) % C == 0) {\n    const int j = (threadIdx.x >> 5) * 32 / C;\n"
            << "    const long long nn = (long long)blockIdx.x * (128 / C) + j;\n"
            << "    if (nn < N) ro_fwd(nn, threadIdx.x & 31, ra, ro_zs + j * RO_HB, species);\n  }\n";
      }
    }
    if (!fwd && !fb && ro) {  // (TM_SYMLIN) the readout backward's dE/dx of this (node, channel), from x and dz
      // The four warps share the readout weights in both directions.
      // Pad the inner dimension to avoid bank conflicts down a column.
      const bool staged = joint && sm80_tree && ro_sh.HB == 16 && C == 128;
      if (staged) {
        o << R"(  __shared__ fp ro_tile[128][17];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int k = threadIdx.x + 128 * j;
    ro_tile[k / 16][k % 16] = ra.A[k];
  }
)";
        zpart = R"(  {
    const int wl = threadIdx.x / 32, l = threadIdx.x % 32;
    fp v[4] = {};
#pragma unroll
    for (int k = l; k < 128; k += 32) {
      fp x0 = ro_x[k];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = fma(x0, ro_tile[k][4 * wl + q], v[q]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int r = 16; r; r >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], r);
      if (q == l) ro_zs[4 * wl + q] = v[q];
    }
    __syncthreads();
  }
)";
      }
      o << "  __shared__ fp ro_x[128];\n  __shared__ fp ro_zs[(128 / C) * RO_HB];\n  __shared__ fp ro_dz[(128 / C) * RO_HB];\n"
        << "  ro_x[threadIdx.x] = " << (joint ? "a0" : out_at(0, "GO")) << ";\n  __syncthreads();\n" << zpart
        << "  if (((threadIdx.x >> 5) * 32) % C == 0) {\n    const int j = (threadIdx.x >> 5) * 32 / C;\n"
        << "    const long long nn = (long long)blockIdx.x * (128 / C) + j;\n"
        << (joint ? "    if (nn < N) ro_fwd<false, true>(nn, threadIdx.x & 31, ra, ro_zs + j * RO_HB, species);\n" : "")
        << "    if (nn < N) ro_bwd" << (joint ? "<false, true>" : "")
        << "(nn, threadIdx.x & 31, ra, ro_zs + j * RO_HB, ro_dz + j * RO_HB);\n  }\n  __syncthreads();\n"
        << "  fp go0 = 0;\n  {\n    const fp* dz = ro_dz + (threadIdx.x / C) * RO_HB;\n"
        << (staged ? "    const fp* ar = ro_tile[threadIdx.x];\n" :
                         "    const fp* ar = ra.A + (long long)u * RO_HB;\n")
        << "#pragma unroll\n"
        << "    for (int q = 0; q < RO_HB; ++q) go0 = fma(ar[q], dz[q], go0);\n  }\n";
    }
    if (!fwd) {
      if (!ro)
        for (int s = 0; s < host.n_out; ++s) o << "  const fp go" << s << " = " << out_at(s, "GO") << ";\n";
      for (int i = 0; i < int(host.n_comp); ++i) o << "  fp gx" << i << " = 0;\n";
      input_weights(false);
      std::function<void(int)> walk = [&](int i) {
        if (sparse && angular[size_t(i)] > int(!fwd)) return;
        const auto& nd = T.nodes[size_t(i)];
        const int d = nd.depth;
        o << "{\n";
        if (!nd.kids.empty()) values(nd);
        for (int M = 0; M < 2 * nd.l + 1; ++M) o << "fp " << gs(d, M) << " = 0;\n";
        auto it = wts.find(i);
        if (it != wts.end())
          for (int e : it->second) {
            o << "{ const fp we = w[" << e << "LL * C];";
            for (int M = 0; M < 2 * nd.l + 1; ++M) o << " " << gs(d, M) << " += we * go" << out_slot(e, M) << ";";
            o << " }\n";
          }
        for (int k : nd.kids) walk(k);
        for (const auto& t : nd.terms) {  // into the parent's gradient (or dE/dx) and dE/dx
          o << "{ const fp s = " << lit(t.c) << " * " << gs(d, t.M) << "; ";
          if (nd.parent < 0) o << "gx" << t.a << " += s * " << xs(t.b) << "; gx" << t.b << " += s * " << xs(t.a) << "; }\n";
          else
            o << gs(d - 1, t.a) << " += s * " << xs(t.b) << "; gx" << t.b << " += s * " << vs(d - 1, t.a) << "; }\n";
        }
        o << "}\n";
      };
      emit_roots(walk);
      if (nd) {  // the node_div's backward: dE/dx = dE/dy inv, dE/drho = -a inv sum(dE/dy y) over the node
        o << "  const fp inv = (fp)1 / (a * rho[n] + b);\n  fp dot = 0;\n";
        for (int i = 0; i < int(host.n_comp); ++i) o << "  dot += gx" << i << " * " << xs(i) << ";\n";
      }
      for (int i = 0; i < int(host.n_comp); ++i) {
        const auto& B = host.ir_in.b[size_t(host.comp_block[size_t(i)])];
        const std::string at = "GX[N * " + std::to_string(B.off) + "LL + (n * " + std::to_string(2 * B.l + 1) + "LL + " +
                               std::to_string(host.comp_m[size_t(i)]) + ") * C + u]";
        if (pair) o << "  gs[u] = fp(0) + gx" << i << ";\n";
        else if (nd) o << "  if (valid) " << at << " = gx" << i << " * inv;\n";
        else o << "  " << (ro ? "if (valid) " : "") << at << " = (ovw ? (fp)0 : " << at << ") + gx" << i << ";\n";
      }
      if (nd)
        o << "  for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);\n"
          << "  __shared__ fp ws[32];\n  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = dot;\n  __syncthreads();\n"
          << "  if (valid && u == 0" << (divf ? " && grho" : "") << ") {\n    fp t = 0;\n"
          << "    for (int wi = 0; wi < C / 32; ++wi) t += ws[(threadIdx.x >> 5) + wi];\n"
          << "    grho[n] = (set_grho ? (fp)0 : grho[n]) + -a * t * inv;\n  }\n";
    }
    if (fb) o << "  }\n";
    if (pair) o << R"(  }
  __syncthreads();
  fp ga = 0, gb = 0;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int off = 64 * r + 16 * jj;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      fp g = gs[off + i];
      ga = fma(g, t0[(off + i) * 128 + k], ga);
      gb = fma(g, t1[(off + i) * 128 + k], gb);
    }
  }
  __shared__ fp h[S][128];
  p[jj][k] = ga;
  h[jj][k] = gb;
  __syncthreads();
  if (!jj) {
#pragma unroll
    for (int i = 1; i < S; ++i) {
      ga += p[i][k];
      gb += h[i][k];
    }
    GX[n * 128 + k] = ga;
    GX[(N + n) * 128 + k] = gb;
  }
)";
    o << "}\n";
    return o.str();
  }

  // preorder ranges of at most `budget` lines (walk nodes plus pairs) each
  std::vector<std::pair<int, int>> dfs_parts(size_t budget) const {
    std::vector<std::pair<int, int>> parts;
    int start = 0;
    size_t acc = 0;
    for (int i = 0; i < int(host.walk.size()); ++i) {
      const size_t c = 1 + size_t(host.walk[size_t(i)].pe - host.walk[size_t(i)].pb);
      if (acc && acc + c > budget) {
        parts.push_back({start, i});
        start = i;
        acc = 0;
      }
      acc += c;
    }
    if (start < int(host.walk.size())) parts.push_back({start, int(host.walk.size())});
    return parts;
  }

  // monomial value expression of block B, monomial index `mo` (stored ones are v<i>, leaves are computed)
  static std::string sym_val(const Block& B, int n_store, int mo) {
    if (mo < n_store) return "v" + std::to_string(mo);
    const std::string x = "x" + std::to_string(B.last[mo]);
    return B.parent[mo] < 0 ? x : "v" + std::to_string(B.parent[mo]) + " * " + x;
  }
  std::string gen_src() const {
    std::ostringstream o;
    o.precision(17);
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    std::string params, args_cf;
    for (size_t b = 0; b < host.blocks.size(); ++b) params += ", const fp* __restrict__ cf" + std::to_string(b);
    auto gather = [&](bool grad_out) {
      std::ostringstream g;
      g << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= N * C) return;\n"
        << "  const long long n = gid / C;\n  const int u = (int)(gid % C);\n";
      for (int i = 0; i < host.n_comp; ++i) {
        const auto& B = host.ir_in.b[host.comp_block[i]];
        g << "  const fp x" << i << " = in[N * " << B.off << "LL + (n * " << 2 * B.l + 1 << "LL + " << host.comp_m[i]
          << ") * C + u];\n";
      }
      g << "  const int slot = el_slot[" << (host.agnostic ? "0" : "species[n]") << "];\n";
      (void)grad_out;
      return g.str();
    };
    auto vdefs = [&](const Block& B, int n_store, const char* ind) {
      std::ostringstream v;
      for (int i = 0; i < n_store; ++i)
        v << ind << "const fp v" << i << " = "
          << (B.parent[i] < 0 ? "x" + std::to_string(B.last[i])
                              : "v" + std::to_string(B.parent[i]) + " * x" + std::to_string(B.last[i]))
          << ";\n";
      return v.str();
    };
    // ---- forward
    o << "extern \"C\" __global__ void symcon_fwd_jit(long long N, int C, const int* __restrict__ species, "
         "const int* __restrict__ el_slot, const fp* __restrict__ in, fp* __restrict__ O"
      << params << ") {\n"
      << gather(false);
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      const int dd = 2 * B.L + 1, P = int(B.pM.size());
      o << "  {\n    const fp* cf = cf" << b << " + (long long)slot * " << P << "LL * C + u;\n"
        << vdefs(B, n_store, "    ");
      for (int m = 0; m < dd; ++m) o << "    fp a" << m << " = 0;\n";
      for (int q = 0; q < P; ++q)
        o << "    a" << B.pM[q] << " += cf[" << q << "LL * C] * (" << sym_val(B, n_store, B.pmono[q]) << ");\n";
      for (int m = 0; m < dd; ++m)
        o << "    O[N * " << host.ir_out.b[b].off << "LL + (n * " << dd << "LL + " << m << ") * C + u] = a" << m << ";\n";
      o << "  }\n";
    }
    o << "}\n";
    // ---- backward
    o << "extern \"C\" __global__ void symcon_bwd_jit(long long N, int C, const int* __restrict__ species, "
         "const int* __restrict__ el_slot, const fp* __restrict__ in, const fp* __restrict__ GO, fp* __restrict__ GX"
      << params << ", int ovw) {\n"
      << gather(true);
    for (int i = 0; i < host.n_comp; ++i) o << "  fp gx" << i << " = 0;\n";
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      const int dd = 2 * B.L + 1, P = int(B.pM.size());
      o << "  {\n    const fp* cf = cf" << b << " + (long long)slot * " << P << "LL * C + u;\n"
        << vdefs(B, n_store, "    ");
      for (int m = 0; m < dd; ++m)
        o << "    const fp go" << m << " = GO[N * " << host.ir_out.b[b].off << "LL + (n * " << dd << "LL + " << m
          << ") * C + u];\n";
      for (int i = 0; i < n_store; ++i) o << "    fp gv" << i << " = 0;\n";
      for (int q = 0; q < P; ++q) {
        const int mo = B.pmono[q];
        o << "    { const fp g = cf[" << q << "LL * C] * go" << B.pM[q] << "; ";
        if (mo < n_store) o << "gv" << mo << " += g;";
        else if (B.parent[mo] < 0) o << "gx" << B.last[mo] << " += g;";
        else
          o << "gx" << B.last[mo] << " += g * v" << B.parent[mo] << "; gv" << B.parent[mo] << " += g * x"
            << B.last[mo] << ";";
        o << " }\n";
      }
      for (int i = n_store - 1; i >= 0; --i) {
        if (B.parent[i] < 0) o << "    gx" << B.last[i] << " += gv" << i << ";\n";
        else
          o << "    gx" << B.last[i] << " += gv" << i << " * v" << B.parent[i] << "; gv" << B.parent[i] << " += gv" << i
            << " * x" << B.last[i] << ";\n";
      }
      o << "  }\n";
    }
    for (int i = 0; i < host.n_comp; ++i) {
      const auto& B = host.ir_in.b[host.comp_block[i]];
      const std::string at = "GX[N * " + std::to_string(B.off) + "LL + (n * " + std::to_string(2 * B.l + 1) + "LL + " +
                             std::to_string(host.comp_m[i]) + ") * C + u]";
      o << "  " << at << " = (ovw ? (fp)0 : " << at << ") + gx" << i << ";\n";
    }
    o << "}\n";
    return o.str();
  }
  // compile every part's forward and backward kernel (NVRTC programs in parallel threads), then load them
  // the sources of every part's forward and backward kernel, then (several nodes per thread: for graphs of at
  // least sym_min_n nodes) the same for the multi-node kernels; `np` = number of parts
  std::vector<std::string> part_sources(size_t& np) {
    if (tree_ok()) {  // the tree kernels: one forward and one backward program, no multi-node set
      np = 1;
      return {gen_tree(true), gen_tree(false)};
    }
    const char* pe = std::getenv("TM_SYMCON_JIT_PART");
    const size_t budget = pe && *pe ? std::max<size_t>(1, size_t(std::atoll(pe))) : size_t(2000);
    const auto parts = dfs_parts(budget);
    np = parts.size();
    const bool multi = sym_r > 1 || sym_rb > 1;
    std::vector<std::string> srcs((multi ? 4 : 2) * np);
    for (size_t k = 0; k < np; ++k) {
      srcs[2 * k] = gen_part_dfs(parts[k].first, parts[k].second, true, 1);
      srcs[2 * k + 1] = gen_part_dfs(parts[k].first, parts[k].second, false, 1);
      if (multi) {
        srcs[2 * np + 2 * k] = gen_part_dfs(parts[k].first, parts[k].second, true, sym_r);
        srcs[2 * np + 2 * k + 1] = gen_part_dfs(parts[k].first, parts[k].second, false, sym_rb);
      }
    }
    return srcs;
  }
  // first call: queue the programs build_jit will compile (the limits of its depth-first branch)
  void prefetch_jit(CudaEngineImpl& E, int64_t) override {
    const char* en = std::getenv("TM_JIT");
    if ((en && std::string(en) == "0") || jit_tried || !dfs) return;
    const char* lim_env = std::getenv("TM_SYMCON_JIT_MAX");
    const size_t lim = lim_env && *lim_env ? size_t(std::atoll(lim_env)) : size_t(20000);
    if (host.n_comp > 64 || host.n_out > 64 || host.walk.size() + host.wpairs.size() > lim) return;
    host.prepare_structure();  // the sources are built from the (element-independent) pair tables
    nd_find(E);
    ro_find(E);
    // kept for build_parts (the same sources: generated and hashed once per first call)
    kept_srcs = part_sources(kept_np);
    const std::string arch = nvrtc_architecture(E.device);
    kept_keys.clear();
    for (size_t j = 0; j < 2 * kept_np; ++j) {
      kept_keys.push_back(cuda_detail::nvrtc_cache_key(kept_srcs[j], "symcon.cu", arch, nullptr));
      cuda_detail::NvrtcPrefetch::get().submit(&E, kept_srcs[j], "symcon.cu", arch, nullptr, "symcon.cu", 0,
                                               &kept_keys.back());
    }
    kept_arch = arch;
  }
  void poll_jit(CudaEngineImpl& E, int64_t nodes) override {
    if (!jit_fwd || multi_state >= 2 || multi_srcs.empty() || nodes < sym_min_n) return;
    auto& pf = cuda_detail::NvrtcPrefetch::get();
    const std::string arch = nvrtc_architecture(E.device);
    if (multi_keys.empty()) {  // the hashes of the large sources once
      for (const auto& s : multi_srcs) multi_keys.push_back(cuda_detail::nvrtc_cache_key(s, "symcon.cu", arch, nullptr));
      multi_on_disk = true;
      for (const auto& k : multi_keys) multi_on_disk = multi_on_disk && cuda_detail::kernel_cache::exists(k);
    }
    const auto& keys = multi_keys;
    // a process that makes one large call (a script computing a single structure) does not start the compile; the
    // second large call does (without the helper, a compile still running when the process exits has to be waited for)
    if (multi_state == 0 && !multi_on_disk && ++multi_calls < 2) return;
    auto compile_here = [&] {  // on this process's background threads (a program already on disk is not queued)
      for (size_t j = 0; j < multi_srcs.size(); ++j)
        pf.submit(this, multi_srcs[j], "symcon.cu", arch, nullptr, "symcon.cu", 1, &keys[j]);
      pf.flush();
    };
    if (multi_state == 0) {  // (only now, after the first preparation: they would compete with the table build)
      if (!multi_on_disk) {  // in a helper process (TM_NVRTC_HELPER), so this one can exit without waiting for them
        std::vector<cuda_detail::nvrtc_helper::Program> progs(multi_srcs.size());
        for (size_t j = 0; j < multi_srcs.size(); ++j) {
          progs[j].name = "symcon.cu";
          progs[j].source = multi_srcs[j];
          progs[j].architecture = arch;
          progs[j].key = keys[j];
        }
        multi_helper = cuda_detail::nvrtc_helper::start(progs);
      }
      if (!multi_helper) compile_here();
      multi_state = 1;
    }
    if (multi_helper) {
      const int h = multi_helper->poll();  // (a read of a pipe: no file system access while the helper runs)
      if (h == 0) return;  // still compiling: the one-node kernels run
      multi_helper.reset();
      if (h < 0) {  // the helper failed: compile the missing programs here, in the background, as without it
        compile_here();
        return;
      }
    }
    for (const auto& k : keys)
      if (pf.busy(this, k)) return;  // still compiling: the one-node kernels run
    // finished, or on disk (a read of milliseconds, so a warm cache does not depend on timing)
    std::vector<std::vector<char>> cubins(keys.size());
    for (size_t j = 0; j < keys.size(); ++j) {
      if (!cuda_detail::compile_nvrtc(multi_srcs[j], "symcon.cu", arch, cubins[j], "symcon.cu", nullptr, nullptr, false,
                                      this, &keys[j])) {
        multi_state = 3;
        return;
      }
    }
    cudaFree(nullptr);
    std::vector<std::unique_ptr<cuda_detail::DriverModule>> mods;
    std::vector<CUfunction> fwr, bwr;
    for (size_t j = 0; j < cubins.size(); ++j) {
      mods.push_back(std::make_unique<cuda_detail::DriverModule>());
      CUfunction f = nullptr;
      if (mods.back()->load(cubins[j].data()) != CUDA_SUCCESS ||
          cuModuleGetFunction(&f, *mods.back(), kernel_name(j % 2 == 0)) != CUDA_SUCCESS) {
        multi_state = 3;  // keep the one-node kernels
        return;
      }
      (j % 2 ? bwr : fwr).push_back(f);
    }
    for (auto& m : mods) part_mods.push_back(std::move(m));
    part_fwd_r = std::move(fwr);
    part_bwd_r = std::move(bwr);
    multi_state = 2;
    prof_mark("symcon: multi-node kernels adopted");
    E.stale_graph();  // a captured graph holds the one-node kernels
  }
  const char* kernel_name(bool fwd) const {
    return tree_state == 1 ? (fwd ? "symcon_fwd_tree" : "symcon_bwd_tree") : (fwd ? "symcon_fwd_jit" : "symcon_bwd_jit");
  }
  bool build_parts(CudaEngineImpl& E) {
    const std::string arch = nvrtc_architecture(E.device);
    size_t np = 0;
    std::vector<std::string> srcs;
    std::vector<cuda_detail::kernel_cache::Key> keys;  // of the one-node sources, when kept from prefetch_jit
    if (!kept_srcs.empty() && kept_arch == arch) {  // the sources prefetch_jit generated (and their keys)
      srcs = std::move(kept_srcs);
      keys = std::move(kept_keys);
      np = kept_np;
    } else {
      srcs = part_sources(np);
    }
    drop_kept();
    if (srcs.size() > 2 * np && cuda_detail::NvrtcPrefetch::threads() > 1) {  // TM_NVRTC_THREADS<=1: all at once, as before
      multi_srcs.assign(std::make_move_iterator(srcs.begin() + 2 * np), std::make_move_iterator(srcs.end()));
      srcs.resize(2 * np);
    }
    const void* owner = cuda_detail::NvrtcPrefetch::current_owner();  // the compile threads below have none set
    std::vector<std::vector<char>> cubins(srcs.size());
    std::vector<char> ok(srcs.size(), 0), cached(srcs.size(), 0);
    auto compile = [&](size_t j) {
      bool hit = false;
      ok[j] = cuda_detail::compile_nvrtc(srcs[j], "symcon.cu", arch, cubins[j], "symcon.cu", nullptr, &hit, false, owner,
                                         j < keys.size() ? &keys[j] : nullptr)
                  ? 1
                  : 0;
      cached[j] = hit ? 1 : 0;
    };
    const size_t nthr = std::min<size_t>(srcs.size(), std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    if (nthr <= 1) {
      for (size_t j = 0; j < srcs.size(); ++j) compile(j);
    } else {
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      for (size_t t = 0; t < nthr; ++t)
        pool.emplace_back([&] {
          for (size_t j; (j = next.fetch_add(1)) < srcs.size();) compile(j);
        });
      for (auto& th : pool) th.join();
    }
    for (char c : ok)
      if (!c) return false;
    cudaFree(nullptr);  // make sure the primary context is current for the driver API
    std::vector<std::unique_ptr<cuda_detail::DriverModule>> mods;
    std::vector<CUfunction> fw, bw, fwr, bwr;
    for (size_t j = 0; j < srcs.size(); ++j) {
      mods.push_back(std::make_unique<cuda_detail::DriverModule>());
      CUfunction f = nullptr;
      auto load = [&] {
        return mods.back()->load(cubins[j].data()) == CUDA_SUCCESS &&
               cuModuleGetFunction(&f, *mods.back(), kernel_name(j % 2 == 0)) == CUDA_SUCCESS;
      };
      if (!load()) {
        // a cached cubin that does not load: compile this part again (overwriting the entry) and retry once
        if (!cached[j]) return false;
        cuda_detail::kernel_cache_counter(cuda_detail::kc_reloads)++;
        if (!cuda_detail::compile_nvrtc(srcs[j], "symcon.cu", arch, cubins[j], "symcon.cu", nullptr, nullptr, true) ||
            !load())
          return false;
      }
      (j < 2 * np ? (j % 2 ? bw : fw) : (j % 2 ? bwr : fwr)).push_back(f);
    }
    part_mods = std::move(mods);
    jit_bwd_nd = nullptr;  // (the tree backward's module also holds the node_div kernel, when generated)
    if (tree_state == 1 && nd_gen && part_mods.size() >= 2 &&
        cuModuleGetFunction(&jit_bwd_nd, *part_mods[1], "symcon_bwd_tree_nd") != CUDA_SUCCESS)
      jit_bwd_nd = nullptr;
    jit_fwd_nd = jit_bwd_ndf = nullptr;  // (TM_SYMCON_DIVF: in the forward and backward modules, when generated)
    if (tree_state == 1 && ndf_gen && jit_bwd_nd &&
        (cuModuleGetFunction(&jit_fwd_nd, *part_mods[0], "symcon_fwd_tree_nd") != CUDA_SUCCESS ||
         cuModuleGetFunction(&jit_bwd_ndf, *part_mods[1], "symcon_bwd_tree_ndf") != CUDA_SUCCESS))
      jit_fwd_nd = jit_bwd_ndf = nullptr;
    jit_fb = jit_fwd_ro = jit_bwd_ro = jit_bwd_nd_ro = nullptr;  // (TM_SYMLIN: the fused readout's kernels, when generated)
    if (tree_state == 1 && ro_op && part_mods.size() >= 2) {
      jit_joint = nullptr;
      if (joint_fb() && cuModuleGetFunction(&jit_joint, *part_mods[1], "symcon_bwd_tree_nd_joint") != CUDA_SUCCESS)
        jit_joint = nullptr;
      jit_joint_div = nullptr;
      if (sm80_tree && jit_joint && ndf_gen &&
          cuModuleGetFunction(&jit_joint_div, *part_mods[1], "symcon_bwd_tree_nd_joint_div") != CUDA_SUCCESS)
        jit_joint_div = nullptr;
      jit_fbl = nullptr;
      if (fbl_op && cuModuleGetFunction(&jit_fbl, *part_mods[1], "symcon_bwd_tree_fbl") != CUDA_SUCCESS)
        jit_fbl = nullptr;
      if (scalar_fb() && cuModuleGetFunction(&jit_fb, *part_mods[1], "symcon_bwd_tree_fb") != CUDA_SUCCESS)
        jit_fb = nullptr;
      if (cuModuleGetFunction(&jit_fwd_ro, *part_mods[0], "symcon_fwd_tree_ro") != CUDA_SUCCESS ||
          cuModuleGetFunction(&jit_bwd_ro, *part_mods[1], "symcon_bwd_tree_ro") != CUDA_SUCCESS)
        jit_fwd_ro = jit_bwd_ro = nullptr;
      if (nd_gen && cuModuleGetFunction(&jit_bwd_nd_ro, *part_mods[1], "symcon_bwd_tree_nd_ro") != CUDA_SUCCESS)
        jit_bwd_nd_ro = nullptr;
      if (env_flag("TM_DEBUG")) {
        auto regs = [](CUfunction f) {
          int r = -1;
          if (f) cuFuncGetAttribute(&r, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
          return r;
        };
        fprintf(stderr, "symcon: the fused readout's passes in the tree kernels (TM_SYMLIN; forward %d, backward %d, "
                "with node_div %d; registers fwd %d/%d, bwd %d/%d, nd %d/%d)\n", jit_fwd_ro != nullptr,
                jit_bwd_ro != nullptr, jit_bwd_nd_ro != nullptr, regs(fw[0]), regs(jit_fwd_ro), regs(bw[0]),
                regs(jit_bwd_ro), regs(jit_bwd_nd), regs(jit_bwd_nd_ro));
      }
    }
    part_fwd = std::move(fw);
    part_bwd = std::move(bw);
    part_fwd_r = std::move(fwr);
    part_bwd_r = std::move(bwr);
    jit_fwd = part_fwd[0];
    jit_bwd = part_bwd[0];
    tree_live = tree_state == 1;
    return true;
  }

  void build_jit(CudaEngineImpl& E) {
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    nd_find(E);
    ro_find(E);
    // keep the generated code small: very large monomial sets fall back to the generic kernels
    const char* symcon_size_notice =
        "the symmetric contraction of this model is too large for the NVRTC-specialised kernels "
        "(limits: 160 stored monomials, 1500 entries per block, 64 input components, 4000 in total): "
        "using the generic CUDA kernels, which are much slower";
    const char* symcon_fail_notice =
        "the symmetric contraction could not use the NVRTC-specialised kernels (see the NVRTC "
        "message on standard error, if any; check that libnvrtc is available): using the generic "
        "CUDA kernels, which are much slower";
    // depth-first walk: the generated code has one line per monomial and per pair, and its live state is the
    // walk depth, so only the code size is limited (TM_SYMCON_JIT_MAX, default 20000 lines, compiled in parts of
    // TM_SYMCON_JIT_PART = 2000 lines per kernel)
    const char* symcon_dfs_notice =
        "the symmetric contraction of this model is too large for the NVRTC-specialised kernels "
        "(limit: TM_SYMCON_JIT_MAX monomials plus coefficient entries, default 20000, and 64 input components): "
        "using the generic depth-first CUDA kernels, which are slower";
    if (dfs) {
      const char* lim_env = std::getenv("TM_SYMCON_JIT_MAX");
      const size_t lim = lim_env && *lim_env ? size_t(std::atoll(lim_env)) : size_t(20000);
      if (host.n_comp > 64 || host.n_out > 64 || host.walk.size() + host.wpairs.size() > lim) {
        E.notify(walk_ok ? symcon_dfs_notice : symcon_size_notice);
        return;
      }
    } else {
      size_t total = 0;
      for (const auto& B : host.blocks) {
        int n_store = 0;
        for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
        if (n_store > 160 || B.pM.size() > 1500) {
          E.notify(symcon_size_notice);
          return;
        }
        total += B.pM.size() + size_t(n_store);
      }
      if (host.n_comp > 64 || total > 4000) {
        E.notify(symcon_size_notice);
        return;
      }
    }
    if (dfs) {
      bool ok = build_parts(E);
      if (!ok && tree_state == 1) {  // the tree kernels did not build: the depth-first walk kernels
        tree_state = 2;
        drop_kept();
        ok = build_parts(E);
      }
      if (!ok) E.notify(symcon_fail_notice);
    } else {
      static const char* const fns[] = {"symcon_fwd_jit", "symcon_bwd_jit", nullptr};
      if (!nvrtc_load(gen_src(), "symcon.cu", E.device, jit_mod, fns)) {
        E.notify(symcon_fail_notice);
        return;
      }
      if (cuModuleGetFunction(&jit_fwd, jit_mod, "symcon_fwd_jit") != CUDA_SUCCESS ||
          cuModuleGetFunction(&jit_bwd, jit_mod, "symcon_bwd_jit") != CUDA_SUCCESS) {
        jit_fwd = jit_bwd = nullptr;
        jit_mod.reset();
        E.notify(symcon_fail_notice);
      }
      part_fwd = {jit_fwd};
      part_bwd = {jit_bwd};
    }
    if (env_flag("TM_DEBUG") && jit_fwd) {
      if (tree_live && nd_full_block && jit_bwd_nd)
        fprintf(stderr, "symcon: SM%d density tree with one block per 128-channel row\n", sm80_tree ? 80 : 100);
      int rf = 0, lf = 0, rb = 0, lb = 0;
      cuFuncGetAttribute(&rf, CU_FUNC_ATTRIBUTE_NUM_REGS, jit_fwd);
      cuFuncGetAttribute(&lf, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, jit_fwd);
      cuFuncGetAttribute(&rb, CU_FUNC_ATTRIBUTE_NUM_REGS, jit_bwd);
      cuFuncGetAttribute(&lb, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, jit_bwd);
      fprintf(stderr, "symcon: NVRTC kernels ready (%s; %zu walk nodes, %zu pairs, %zu part(s); registers/local "
              "bytes of the first fwd %d/%d, bwd %d/%d)\n", tree_live ? "coupling trees" : dfs ? "depth-first" : "stored monomials", host.walk.size(),
              host.wpairs.size(), part_fwd.size(), rf, lf, rb, lb);
    }
  }
  void forward(CudaEngineImpl& E) override {
    fwd_div_now = false;
    if (E.gv.N == 0) return;
    if (nd_op && nd_op->div_fold() && nd_op->div_fold()->fwd_by_consumer) {  // (TM_SYMCON_DIVF)
      if (!(jit_fwd && tree_live && jit_fwd_nd))
        throw std::runtime_error("symcon: the linear left the node_div (TM_SYMCON_DIVF) to a forward that cannot do it");
    }
    if (jit_fwd) {
      long long Nn = E.gv.N;
      int Ci = d.C;
      if (!E.replaying) ro_did = fb_did = false;
      if (tree_live) {
        const void* a_sp = E.gv.species.p;
        const void* a_el = sm80_tree && host.n_slots == 1 ? nullptr : el_slot.p;
        const void* a_in = E.val(in[0]).data.p;
        void* a_O = E.val(out).data.p; const void* a_w = tree_w.p;
        NodeDivFold* f = nd_op ? nd_op->div_fold() : nullptr;
        const bool scale_here = f && f->fwd_by_consumer;
        const bool joint = (!scale_here || jit_joint_div) && joint_ok(E);
        if (scale_here && !joint) {
          const void* a_rho = E.val(f->rho).data.p;
          fp a_a = f->a, a_b = f->b;
          void* nargs[] = {&Nn, &a_sp, &a_el, &a_in, &a_O, &a_w, &a_rho, &a_a, &a_b};
          if (cuLaunchKernel(jit_fwd_nd, unsigned((Nn * Ci + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, nargs, nullptr) !=
              CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC symcon forward launch failed");
          fwd_div_now = true;
          if (f->consumer_fwd_calls++ == 0 && env_flag("TM_DEBUG"))
            fprintf(stderr, "symcon: the node_div forward in the tree kernel (TM_SYMCON_DIVF)\n");
          return;
        }
        if (joint) {
          const void* a_rho = E.val(f->rho).data.p; void* a_grho = E.val(f->rho).grad.p;
          fp a_a = f->a, a_b = f->b;
          int set_i = 1, ovw_i = 1;
          void* a_GX = E.val(in[0]).grad.p;
          const void* a_GO = nullptr;
          SymRoArgs ra{};
          ro_op->ro_args(E, true, ra);
          ra.fin = E.final_node_energy.p + E.gv.n0;
          void* nargs[] = {&Nn, &a_sp, &a_el, &a_in, &a_GO, &a_GX, &a_w, &ovw_i, &a_rho, &a_a, &a_b, &a_grho, &set_i, &ra};
          if (sm80_tree && env_flag("TM_DEBUG"))
            fprintf(stderr, "symcon: SM80 terminal tree, scale=%d single=%d N=%lld\n", scale_here, !a_el, Nn);
          const auto kernel = scale_here ? jit_joint_div : jit_joint;
          if (cuLaunchKernel(kernel, unsigned(Nn), 1, 1, 128, 1, 1, 0, E.stream, nargs, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC symcon joint launch failed");
          f->by_consumer = true;
          if (f->consumer_calls++ == 0 && env_flag("TM_DEBUG"))
            fprintf(stderr, "symcon: both readout passes and density gradient in a single block\n");
          ro_did = fb_did = true;
          return;
        }
        if (scalar_ok(E)) {
          SymRoArgs ra{};
          ro_op->ro_args(E, true, ra);
          ra.fin = E.final_node_energy.p + E.gv.n0;
          int ow = 1;
          void* gx = E.val(in[0]).grad.p;
          if (fbl_did) {
            const void* v = E.val(fbl_op->in[0]).data.p;
            void* gv = E.val(fbl_op->in[0]).grad.p;
            void* args[] = {&Nn, &a_sp, &a_el, &v, &a_O, &gv, &a_w, &ow, &ra,
                            &fbl_w[0], &fbl_w[1], &fbl_w[2], &fbl_w[3]};
            if (cuLaunchKernel(jit_fbl, unsigned(Nn), 1, 1, 512, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
              throw cuda_detail::RuntimeError("NVRTC projected scalar readout launch failed");
            if (!fb_reported && env_flag("TM_DEBUG")) {
              fprintf(stderr, "symcon: scalar polynomial and readout in one forward-backward pass with two projections\n");
              fb_reported = true;
            }
            ro_did = fb_did = true;
            return;
          }
          void* args[] = {&Nn, &a_sp, &a_el, &a_in, &a_O, &gx, &a_w, &ow, &ra};
          if (cuLaunchKernel(jit_fb, unsigned((Nn + 3) / 4), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC scalar readout launch failed");
          if (!fb_reported && env_flag("TM_DEBUG")) {
            fprintf(stderr, "symcon: scalar polynomial and readout in one forward-backward pass (TM_SYMLIN, TM_RO_FB)\n");
            fb_reported = true;
          }
          ro_did = fb_did = true;
          return;
        }
        if (ro_ok(E, false)) {  // (TM_SYMLIN: and the readout's forward)
          ro_did = true;
          SymRoArgs ra{};
          ro_op->ro_args(E, false, ra);
          void* rargs[] = {&Nn, &a_sp, &a_el, &a_in, &a_O, &a_w, &ra};
          if (cuLaunchKernel(jit_fwd_ro, unsigned((Nn * Ci + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, rargs, nullptr) !=
              CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC symcon forward launch failed");
          return;
        }
        void* args[] = {&Nn, &a_sp, &a_el, &a_in, &a_O, &a_w};
        if (cuLaunchKernel(jit_fwd, unsigned((Nn * Ci + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon forward launch failed");
        return;
      }
      const void* a_sp = E.gv.species.p; const void* a_el = el_slot.p;
      const void* a_in = E.val(in[0]).data.p; void* a_O = E.val(out).data.p;
      std::vector<const void*> cfs;
      for (auto& K : blks) cfs.push_back(K.coef.p);
      std::vector<void*> args = {&Nn, &Ci, &a_sp, &a_el, &a_in, &a_O};
      for (auto& c_ : cfs) args.push_back(&c_);
      const bool rr = !part_fwd_r.empty() && Nn >= sym_min_n;
      const long long thr = (rr ? (Nn + sym_r - 1) / sym_r : Nn) * Ci;
      for (CUfunction f : rr ? part_fwd_r : part_fwd)
        if (cuLaunchKernel(f, unsigned((thr + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args.data(), nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon forward launch failed");
      return;
    }
    if (use_walk()) {
      const int64_t thr = E.gv.N * d.C;
      k_symcon_fwd_walk<<<nblocks(thr, 128), 128, 0, E.stream>>>(E.gv.N, d, wd, E.gv.species.p,
                                                                 E.val(in[0]).data.p, E.val(out).data.p);
      return;
    }
    for (auto& K : blks)
      k_symcon_fwd<<<unsigned(E.gv.N), threads, 0, E.stream>>>(E.gv.N, d, K.dev, E.gv.species.p,
                                                              E.val(in[0]).data.p, E.val(out).data.p);
  }
  bool use_walk() const { return dfs && walk_ok && !jit_fwd; }
  // the folded node_div whose backward this call's tree backward does (TM_SYMCON_DIV), else null
  NodeDivFold* nd_now(CudaEngineImpl& E) const {
    if (!jit_bwd || !tree_live || !jit_bwd_nd || !nd_op || !ovw(0) || !E.tsegs.empty()) return nullptr;
    NodeDivFold* f = nd_op->div_fold();
    return f && E.val(f->rho).needs_grad && E.val(f->rho).grad.p ? f : nullptr;
  }
  // (the plan makes ovw(0) true: this op is its input's only reader and may overwrite its gradient)
  NodeDivFold* takes_div(CudaEngineImpl& E) const override {
    if (!jit_bwd || !tree_live || !jit_bwd_nd || !nd_op || !may_overwrite(0)) return nullptr;
    NodeDivFold* f = nd_op->div_fold();
    return f && E.val(in[0]).needs_grad && E.val(f->rho).needs_grad ? f : nullptr;
  }
  void backward(CudaEngineImpl& E) override {
    if (fb_did) return;
    if (fwd_div_now) {  // (TM_SYMCON_DIVF; ndf_ok: never; the linear's node_div backward would read x as y)
      if (!nd_now(E)) throw std::runtime_error("symcon: the forward did the node_div (TM_SYMCON_DIVF) but this backward cannot");
    }
    if (E.gv.N == 0 || !E.val(in[0]).needs_grad) return;
    if (extra_ovw && !nd_now(E)) {  // (the planner left rho's gradient to this op: zero it for the linear to add)
      DValue& R = E.val(nd_op->div_fold()->rho);
      if (R.grad.p) CK(cudaMemsetAsync(R.grad.p, 0, sizeof(fp) * size_t(E.gv.N * R.width()), E.stream));
    }
    if (jit_bwd) {
      long long Nn = E.gv.N;
      int Ci = d.C;
      if (tree_live) {
        const void* a_sp = E.gv.species.p;
        const void* a_el = sm80_tree && host.n_slots == 1 ? nullptr : el_slot.p;
        const void* a_in = E.val(in[0]).data.p;
        const void* a_GO = E.val(out).grad.p; void* a_GX = E.val(in[0]).grad.p; const void* a_w = tree_w.p;
        int ovw_i = ovw(0) ? 1 : 0;  // every (node, channel) thread writes every input component
        // (TM_SYMLIN: the readout's backward first, from x (in place of dE/dx) and its arguments)
        const bool rf = ro_fused(E, true);
        SymRoArgs ra{};
        if (rf) {
          ro_op->ro_args(E, true, ra);
          a_GO = E.val(out).data.p;
        }
        if (NodeDivFold* f = nd_now(E)) {  // (TM_SYMCON_DIV)
          const void* a_rho = E.val(f->rho).data.p; void* a_grho = E.val(f->rho).grad.p;
          fp a_a = f->a, a_b = f->b;
          int set_i = extra_ovw ? 1 : 0;  // (the planner: this op is rho's gradient's first writer)
          void* nargs[] = {&Nn, &a_sp, &a_el, &a_in, &a_GO, &a_GX, &a_w, &ovw_i, &a_rho, &a_a, &a_b, &a_grho, &set_i, &ra};
          if (cuLaunchKernel(rf ? jit_bwd_nd_ro : fwd_div_now ? jit_bwd_ndf : jit_bwd_nd, unsigned((Nn * Ci + 127) / 128), 1, 1,
                             128, 1, 1, 0, E.stream, nargs, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC symcon backward launch failed");
          f->by_consumer = true;
          if (f->consumer_calls++ == 0 && env_flag("TM_DEBUG"))
            fprintf(stderr, "symcon: the node_div backward in the tree kernel (TM_SYMCON_DIV)\n");
          return;
        }
        void* args[] = {&Nn, &a_sp, &a_el, &a_in, &a_GO, &a_GX, &a_w, &ovw_i, &ra};
        if (cuLaunchKernel(rf ? jit_bwd_ro : jit_bwd, unsigned((Nn * Ci + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args,
                           nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon backward launch failed");
        return;
      }
      const void* a_sp = E.gv.species.p; const void* a_el = el_slot.p;
      const void* a_in = E.val(in[0]).data.p; const void* a_GO = E.val(out).grad.p; void* a_GX = E.val(in[0]).grad.p;
      std::vector<const void*> cfs;
      for (auto& K : blks) cfs.push_back(K.coef.p);
      std::vector<void*> args = {&Nn, &Ci, &a_sp, &a_el, &a_in, &a_GO, &a_GX};
      for (auto& c_ : cfs) args.push_back(&c_);
      int ovw_i = ovw(0) ? 1 : 0;  // every (node, channel) thread writes every input component
      args.push_back(&ovw_i);
      const bool rr = !part_bwd_r.empty() && Nn >= sym_min_n;
      const long long thr = (rr ? (Nn + sym_rb - 1) / sym_rb : Nn) * Ci;
      for (CUfunction f : rr ? part_bwd_r : part_bwd)
        if (cuLaunchKernel(f, unsigned((thr + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args.data(), nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon backward launch failed");
      return;
    }
    if (use_walk()) {
      SymWalkDev w = wd;
      w.ovw = ovw(0) ? 1 : 0;
      const int64_t thr = E.gv.N * d.C;
      k_symcon_bwd_walk<<<nblocks(thr, 128), 128, 0, E.stream>>>(E.gv.N, d, w, E.gv.species.p, E.val(in[0]).data.p,
                                                                 E.val(out).grad.p, E.val(in[0]).grad.p);
      return;
    }
    for (auto& K : blks)
      k_symcon_bwd<<<unsigned(E.gv.N), threads, 0, E.stream>>>(
          E.gv.N, d, K.dev, E.gv.species.p, E.val(in[0]).data.p, E.val(out).grad.p,
          E.val(in[0]).grad.p);
  }
  // the NVRTC and the walk kernels write every component of every row once; the per-block generic kernels accumulate
  bool may_overwrite(int q) const override { return q == 0 && (jit_bwd != nullptr || use_walk()); }
  // (the tree kernels load the components of their node and channel first and write their gradients last)
  bool grad_in_place(int q) const override { return q == 0 && jit_bwd && tree_live; }
};

}  // namespace

std::unique_ptr<COp> make_cuda_symcon_op(const std::string& kind, const Params& p) {
  if (kind == "symcon") return std::make_unique<CSymcon>(p);
  return nullptr;
}

}  // namespace TM_NS
}  // namespace turbomace

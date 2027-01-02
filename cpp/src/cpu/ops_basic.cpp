// Node-level ops of the CPU backend: embed, linear, element linear, add, act,
// edge_sum, node_div, zbl, energy.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "linear_kernel.hpp"
#include "ops_common.hpp"
#include "polar_gemm.hpp"

namespace turbomace {

TM_PREC_BEGIN
namespace {

// ---------------------------------------------------------------- embed
struct EmbedOp : Op {
  Irreps ir;
  std::vector<real> table;  // [n_el, D]
  EmbedOp(const Params& p)
      : ir(Irreps::from(p.ints("irreps_out"))), table(cvt<real>(p.reals("table"))) {}
  std::string name() const override { return "embed"; }
  bool reads_edges(const Graph&) const override { return false; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  bool element_row(const Engine&, int64_t z, std::vector<double>& x) const override {
    x.assign(table.begin() + z * ir.dim, table.begin() + (z + 1) * ir.dim);
    return true;
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir;
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    const int64_t D = ir.dim;  // single scalar block
    TM_PARALLEL_FOR_IF(tm_bytes_ns(sizeof(real) * D * g.N))
    for (int64_t n = 0; n < g.N; ++n)
      std::memcpy(o + n * D, table.data() + int64_t(g.species[n]) * D, D * sizeof(real));
  }
};

// ---------------------------------------------------------------- linear
struct NlGateOp;

struct LinearOp : Op {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<std::vector<real>> W;     // [mi, mo]
  std::vector<std::pair<int, std::vector<real>>> bias;
  bool per_elem;
  int n_el = 0;
  LinearOp(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      W.push_back(cvt<real>(p.reals("w" + std::to_string(k))));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks"))
        bias.push_back({int(bo), cvt<real>(p.reals("b" + std::to_string(bo)))});
    if (per_elem) n_el = int(p.i("n_el"));
    std::vector<char> src(ir_in.b.size(), 0);
    for (auto& pq : paths) src[size_t(pq.first)] = 1;
    covers_input = std::all_of(src.begin(), src.end(), [](char c) { return c != 0; });
    by_out.resize(ir_out.b.size());
    by_in.resize(ir_in.b.size());
    for (size_t k = 0; k < paths.size(); ++k) {
      by_out[size_t(paths[k].second)].push_back(int(k));
      by_in[size_t(paths[k].first)].push_back(int(k));
    }
    bias_of.assign(ir_out.b.size(), -1);
    for (size_t i = 0; i < bias.size(); ++i) bias_of[size_t(bias[i].first)] = int(i);
    kern_ = kernel_on();
    for (const auto& v : by_out) kern_ = kern_ && v.size() <= size_t(lin::kMaxSrc);
    for (const auto& v : by_in) kern_ = kern_ && v.size() <= size_t(lin::kMaxSrc);
    if (kern_) {
      bias_pk_.resize(bias.size());
      for (size_t i = 0; i < bias.size(); ++i)
        lin::pack_bias(bias[i].second.data(), ir_out.b[size_t(bias[i].first)].mul, bias_pk_[i]);
    }
    gate_load_on_ = env_on("TM_NL_GATE_LOAD");
  }
  // Gate applied in the A-operand load (TM_NL_GATE_LOAD, read at load; default on). When this linear is the
  // only reader of an nl_gate's output (the NonLinear block's linear_2) and runs on the packed kernel, the engine
  // pairs them (Op::fuse_input): the nl_gate stores nothing and each task (cut at whole nodes) forms its A rows chunk
  // by chunk (whole nodes, about kMC rows, in L1) with the nl_gate's own arithmetic (load_rows) and
  // multiplies them at once. The kernel's sums do not depend on how the rows are split, so the results are the same
  // bits as the stored gate output (tests/backends/test_kernel_nonlinear_gate.py). The 2048-wide gate output of a
  // 128-channel l <= 3 model is then neither written nor read back, and has no buffer. OpenBLAS (TM_LIN_KERNEL=0,
  // the base build's default) keeps the stored output.
  NlGateOp* gate_ = nullptr;
  bool gate_load_on_ = true;
  size_t gws_need_ = 0, gws_stride_ = 0;       // per-thread workspace of the gated loads: reals needed, stride
  std::vector<real, AlignedAlloc<real>> gws_;  // [threads][stride]: the gate's node scratch, then A chunks
  bool fuse_input(Op& producer) override;
  void unfuse_input() override {
    gate_ = nullptr;
    tl_[1] = TaskList{};  // forward tasks are cut at whole nodes while paired
  }
  size_t workspace_bytes() const override { return gws_.capacity() * sizeof(real); }
  void release_workspace() override { decltype(gws_)().swap(gws_); }
  // nodes per chunk of a block with d = 2l + 1 rows per node: a whole number of kMR-row tiles, at least kMC rows
  static int64_t gate_chunk_nodes(int64_t d) {
    const int64_t step = lin::kMR / std::gcd<int64_t>(lin::kMR, d);
    int64_t n = step;
    while (n * d < lin::kMC) n += step;
    return n;
  }
  // Packed-weight kernel (linear_kernel.hpp; TM_LIN_KERNEL=0: the OpenBLAS paths below). Each task of the
  // task list writes its rows with one lin::gemm call over every path into its block: zero start, paths in order,
  // then the bias (forward), or the old gradient added last unless this op is its first writer (backward). The
  // arithmetic per output element does not depend on the row split, so the tasks are cut at any multiple of the
  // kernel's row tile and the results are the same at every thread count (rounding-level against OpenBLAS).
  // The weights of a (path, element) are packed on first use, forward and transposed, so models with many
  // elements pack only the elements their graphs hold.
  // Default per ISA build, never per size or thread count: on in the x86 builds with FMA and in Linux arm64 builds,
  // where it was measured to be faster and as accurate as OpenBLAS; off (OpenBLAS) in the baseline x86-64 build, where
  // without FMA every product is rounded on its own (fp32 stress against mace-torch 3.9e-7 -> 1.05e-6 on agnesi_zbl,
  // the 1e-6 limit); off on Apple arm64, whose Accelerate GEMMs were 8-12% faster per call than the kernel (M-series,
  // 8 threads, MP-0 and MPA-0, 1536 atoms); and off in builds that were not measured (other architectures).
  // Linux arm64 (Grace, OpenBLAS, LAMMPS c-LLZO 1536 atoms, jobs 6000122 and 6000986): never slower at 18 x 8,
  // 4 x 36 and 1 x 144 ranks x threads, 23-32% faster at 1 x 144, where the OpenBLAS path's fixed 8-thread task
  // split (TM_LIN_FIXED) leaves threads idle. TM_LIN_KERNEL=1 / 0 forces it on / off.
#if defined(__x86_64__) && defined(__AVX512F__) && defined(__FMA__)
  static constexpr bool kKernelDefault = true;   // v4 build
#elif defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
  static constexpr bool kKernelDefault = true;   // v3 build
#elif defined(__aarch64__) && defined(__linux__)
  static constexpr bool kKernelDefault = true;   // Linux arm64 (OpenBLAS)
#else
  static constexpr bool kKernelDefault = false;  // base build, other architectures
#endif
  static bool kernel_on() {
    static const bool on = [] {
      const char* v = std::getenv("TM_LIN_KERNEL");
      if (!v || !*v) return kKernelDefault;
      return std::string(v) != "0";
    }();
    return on;
  }
  bool kern_ = false;
  std::vector<lin::Packed> pk_[2];  // [0] backward (transposed), [1] forward: [path * n_el + element]
  std::vector<lin::Packed> bias_pk_;
  int n_w() const { return per_elem ? n_el : 1; }
  void pack_used(const Graph& g, bool fwd) {  // serial, before the task loop
    auto& P = pk_[fwd ? 1 : 0];
    const int ne = n_w();
    if (P.empty()) P.resize(paths.size() * size_t(ne));
    auto pack = [&](int e) {
      for (size_t k = 0; k < paths.size(); ++k) {
        lin::Packed& d = P[k * size_t(ne) + size_t(e)];
        if (!d.empty()) continue;
        const int64_t mi = ir_in.b[size_t(paths[k].first)].mul, mo = ir_out.b[size_t(paths[k].second)].mul;
        const real* Wk = W[k].data() + (per_elem ? int64_t(e) * mi * mo : 0);
        if (fwd)
          lin::pack_panels(Wk, mi, mo, mo, 1, d);
        else
          lin::pack_panels(Wk, mo, mi, 1, mo, d);
      }
    };
    if (!per_elem) return pack(0);
    for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r)
      if (std::min(g.elem_ptr[r + 1], g.NA) > g.elem_ptr[r]) pack(int(r % size_t(g.n_el)));
  }
  std::vector<std::vector<int>> by_out, by_in;  // path ids writing each output block / reading each input block
  std::vector<int> bias_of;                     // output block -> index into bias, or -1
  bool covers_input = false;  // every input block is the source of a path: backward can write all of dE/dx
  bool may_overwrite(int q) const override { return q == 0 && covers_input; }
  std::string name() const override { return per_elem ? "elem_linear" : "linear"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  bool linear_paths(LinearPaths& p) const override {
    p = {&ir_in, &ir_out, &paths, &W, per_elem ? n_el : 0};
    return in.size() == 1 && bias.empty() && W.size() == paths.size();
  }
  bool element_row(const Engine& eng, int64_t z, std::vector<double>& x) const override {
    const Op* const p = eng.producer(in[0]);
    std::vector<double> a;
    if (in.size() != 1 || per_elem || !bias.empty() || W.size() != 1 || !p || !p->element_row(eng, z, a)) return false;
    const size_t mi = a.size(), mo = W[0].size() / mi;
    x.assign(mo, 0);
    for (size_t k = 0; k < mi; ++k)
      for (size_t c = 0; c < mo; ++c) x[c] += a[k] * double(W[0][k * mo + c]);
    return true;
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir_out;
  }
  // Task-parallel path (OpenBLAS: TM_LIN_FIXED, else TM_LIN_TASKS with more than one thread; the kernel). One task = rows [r0, r1) of one written block (output block in
  // the forward pass, input block of dE/dx in the backward) within one element range: it runs every path into that
  // block in path order (forward: on its zeroed rows; backward: beta 0 on the first path when the gradient may be
  // overwritten, as before), then the bias. Each row is owned by one task and the split depends only on the
  // row layout (OpenBLAS, TM_LIN_FIXED) or on the row layout and the thread count (packed kernel, whose bits do not
  // depend on the split; OpenBLAS with TM_LIN_FIXED=0, which then repeats bit for bit only at a fixed thread count).
  // All tasks of an op run in one dynamically scheduled region, so small row counts (40-320 atoms, per-element ranges) use every thread and the output
  // is not zero-filled on one thread first. The task lists are kept until N, NA, elem_ptr or the thread count change.
  struct LinTask {
    int blk, e;
    int64_t r0, r1;
  };
  struct TaskList {  // kept while the graph's row layout and the thread count stay the same
    std::vector<LinTask> t;
    int64_t N = -1, NA = -1;
    int nt = -1;
    std::vector<int64_t> elem_ptr;
    double ns = 0;  // about the time of all tasks on one thread
  };
  TaskList tl_[2];  // [0] backward, [1] forward
  static bool tasks_on() {
    static const bool on = env_on("TM_LIN_TASKS");
    return on;
  }
  // OpenBLAS path (TM_LIN_FIXED, default on): the tasks are cut as for kSplitThreads threads whatever the thread
  // count, run at every thread count (one thread too), and with more than one thread always inside a parallel
  // region, where OpenBLAS stays single-threaded. Every row is then computed by the same GEMM call at any thread
  // count: OpenBLAS rounds a row differently depending on the call it is in, so the per-thread split (TM_LIN_FIXED=0:
  // tasks cut per thread count, one gemm_rows call per path at one thread) changed the last bits with the thread
  // count. The packed kernel's results never depend on the split; its tasks still follow the thread count.
  static constexpr int kSplitThreads = 8;  // 8 costs less than 16 at one thread
  static bool fixed_on() {
    static const bool on = env_on("TM_LIN_FIXED");
    return on;
  }
  const TaskList& tasks(const Graph& g, bool fwd) {
    TaskList& L = tl_[fwd ? 1 : 0];
    const int nt = tm_max_threads();
    if (L.N != g.N || L.NA != g.NA || L.nt != nt || L.elem_ptr != g.elem_ptr) {
      L.ns = make_tasks(g, fwd, nt, L.t) * sizeof(real) / 200.;
      L.ns += tm_bytes_ns(sizeof(real) * (ir_in.dim + ir_out.dim) * g.NA);  // one scalar per atom reads a whole row
      L.N = g.N; L.NA = g.NA; L.nt = nt; L.elem_ptr = g.elem_ptr;
    }
    return L;
  }
  // fwd: blocks of ir_out (blocks without a path get a zero/bias task); bwd: blocks of ir_in with a path
  // Returns the number of products.
  double make_tasks(const Graph& g, bool fwd, int nt, std::vector<LinTask>& tasks_) {
    const Irreps& ir = fwd ? ir_out : ir_in;
    const auto& by = fwd ? by_out : by_in;
    const int64_t NA = g.NA;
    struct Grp {
      int blk, e;
      int64_t a, b;  // block rows
      double w;      // cost per row
    };
    std::vector<Grp> grp;
    double total = 0;
    for (size_t bk = 0; bk < ir.b.size(); ++bk) {
      const int64_t d = 2 * ir.b[bk].l + 1;
      double w = 0;
      for (int k : by[bk]) w += double(ir_in.b[size_t(paths[size_t(k)].first)].mul) * ir_out.b[size_t(paths[size_t(k)].second)].mul;
      if (by[bk].empty()) {
        if (!fwd) continue;  // dE/dx block no path reads: untouched, as before
        w = ir.b[bk].mul;    // zero fill (+ bias)
      }
      if (!per_elem || by[bk].empty()) {
        if (NA > 0) grp.push_back({int(bk), 0, 0, NA * d, w});
      } else {
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {  // range r: element r % n_el
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], NA);
          if (b <= a) continue;
          grp.push_back({int(bk), int(r % size_t(g.n_el)), a * d, b * d, w});
        }
      }
    }
    for (const auto& G : grp) total += double(G.b - G.a) * G.w;
    tasks_.clear();
    // about three tasks per thread (none split at one thread), at least kMinRows rows each. OpenBLAS: with 0.3.27
    // GEMMs of 16 rows and more mostly round as the whole block (SrTiO3 40/320 atoms bit for bit; the last fp32
    // bits differ at 135/1080 atoms), so results match TM_LIN_TASKS=0 to rounding; 8-row chunks were no faster.
    // Packed kernel: any split gives the same bits, so chunks of one row tile and up, cut at whole tiles.
    const int64_t kMinRows = kern_ ? lin::kMR : 16, q = kern_ ? lin::kMR : 1;
    if (!kern_ && fixed_on()) nt = kSplitThreads;  // the cut must not depend on the thread count
    const double target = nt > 1 ? total / (3.0 * nt) : total + 1.0;
    for (const auto& G : grp) {
      const int64_t rows = G.b - G.a;
      // paired with an nl_gate: cut at whole nodes (G.a is a node's first row); each task loads its rows in
      // chunks of whole nodes from its first row
      const int64_t qg = fwd && gate_ ? 2 * ir.b[size_t(G.blk)].l + 1 : q;
      int64_t nc = target > 0 ? int64_t(std::ceil(rows * G.w / target)) : 1;
      nc = std::max<int64_t>(1, std::min(nc, rows / std::max(kMinRows, qg)));
      auto cut = [&](int64_t c) { return c == nc ? rows : rows * c / nc / qg * qg; };
      for (int64_t c = 0; c < nc; ++c) tasks_.push_back({G.blk, G.e, G.a + cut(c), G.a + cut(c + 1)});
    }
    return total;
  }
  // A plain loop with one thread, one task or little work, unless `region` (a BLAS call must not run outside a parallel
  // region: OpenBLAS would start threads of its own)
  template <class F>
  static void for_tasks(const TaskList& L, const F& f, bool region = false) {
    const int64_t n = int64_t(L.t.size());
#ifdef TURBOMACE_OPENMP
    if (region ? n > 0 && tm_max_threads() > 1 : n > 1 && tm_worth(L.ns)) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int64_t i = 0; i < n; ++i) f(i);
      return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) f(i);
  }
  void run_tasks_fwd(const TaskList& L, const real* x, real* y, int64_t N, int64_t NA) {
    for_tasks(L, [&](int64_t i) {
      const LinTask& t = L.t[size_t(i)];
      const auto& Bo = ir_out.b[size_t(t.blk)];
      const int64_t m = t.r1 - t.r0;
      real* Yb = y + N * Bo.off + t.r0 * Bo.mul;
      // the task's own rows zeroed, then every path added with beta 1: the same GEMM calls as one gemm_rows
      // call per path on a zeroed block (bit-identical where the row chunks are the same)
      std::fill(Yb, Yb + m * Bo.mul, real(0));
      for (int k : by_out[size_t(t.blk)]) {
        const auto& Bi = ir_in.b[size_t(paths[size_t(k)].first)];
        const real* Wk = W[size_t(k)].data() + (per_elem ? int64_t(t.e) * Bi.mul * Bo.mul : 0);
        blas::gemm(false, false, m, Bo.mul, Bi.mul, 1.0, x + N * Bi.off + t.r0 * Bi.mul, Bi.mul, Wk, Bo.mul,
                   1.0, Yb, Bo.mul);
      }
      const int bx = bias_of[size_t(t.blk)];
      if (bx >= 0) {  // as before: the first NA rows of the block
        const real* bv = bias[size_t(bx)].second.data();
        for (int64_t r = t.r0; r < std::min(t.r1, NA); ++r) {
          real* yr = y + N * Bo.off + r * Bo.mul;
          for (int u = 0; u < Bo.mul; ++u) yr[u] += bv[u];
        }
      }
    }, fixed_on());
  }
  void run_tasks_bwd(const TaskList& L, const real* gy, real* gx, int64_t N, bool overwrite) {
    for_tasks(L, [&](int64_t i) {
      const LinTask& t = L.t[size_t(i)];
      const auto& Bi = ir_in.b[size_t(t.blk)];
      const int64_t m = t.r1 - t.r0;
      bool first = true;
      for (int k : by_in[size_t(t.blk)]) {
        const auto& Bo = ir_out.b[size_t(paths[size_t(k)].second)];
        const real* Wk = W[size_t(k)].data() + (per_elem ? int64_t(t.e) * Bi.mul * Bo.mul : 0);
        blas::gemm(false, true, m, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off + t.r0 * Bo.mul, Bo.mul, Wk, Bo.mul,
                   overwrite && first ? 0.0 : 1.0, gx + N * Bi.off + t.r0 * Bi.mul, Bi.mul);
        first = false;
      }
    }, fixed_on());
  }
  static void blas_serial() {  // OpenBLAS single-threaded: gemm_rows sets this on first use (as radial_host.hpp)
    static const bool once = [] {
      blas::gemm_rows(false, 0, 0, 0, 1.0, static_cast<const double*>(nullptr), 1, nullptr, 1, 0.0,
                      static_cast<double*>(nullptr), 1);
      return true;
    }();
    (void)once;
  }
  bool node_rows() const override { return kern_ && !gate_; }
  void node_prepare(Engine&, const Graph& g, bool fwd) override { pack_used(g, fwd); }
  // The tasks of a block of nodes, for f(task).
  template <class F>
  void block_tasks(const Graph& g, bool fwd, const F& f) const {
    const Irreps& ir = fwd ? ir_out : ir_in;
    for (size_t bk = 0; bk < ir.b.size(); ++bk) {
      if (!fwd && by_in[bk].empty()) continue;
      const int64_t d = 2 * ir.b[bk].l + 1;
      f(LinTask{int(bk), per_elem ? int(tm_block.range % g.n_el) : 0, tm_block.lo * d, tm_block.hi * d});
    }
  }
  void kernel_fwd(const Graph& g, const NodeRows x, const NodeRows y) {
    const int ne = n_w();
    const auto run = [&](const LinTask& t) {  // (its rows are those of an irreps block's components)
      const auto& Bo = ir_out.b[size_t(t.blk)];
      const int64_t d = 2 * Bo.l + 1;
      lin::Src s[lin::kMaxSrc];
      int ns = 0;
      for (int k : by_out[size_t(t.blk)]) {
        const auto& Bi = ir_in.b[size_t(paths[size_t(k)].first)];
        s[ns++] = {x.at(Bi.off, Bi.mul, t.r0, d), Bi.mul, pk_[1][size_t(k) * size_t(ne) + size_t(t.e)].data(), Bi.mul};
      }
      const int bx = bias_of[size_t(t.blk)];
      lin::gemm(s, ns, t.r1 - t.r0, Bo.mul, bx >= 0 ? bias_pk_[size_t(bx)].data() : nullptr,
                y.at(Bo.off, Bo.mul, t.r0, d), Bo.mul, false);
    };
    if (tm_block.on()) return block_tasks(g, true, run);
    const TaskList& L = tasks(g, true);
    for_tasks(L, [&](int64_t i) { run(L.t[size_t(i)]); });
  }
  void kernel_bwd(const Graph& g, const NodeRows gy, const NodeRows gx, bool overwrite) {
    const int ne = n_w();
    const auto run = [&](const LinTask& t) {
      const auto& Bi = ir_in.b[size_t(t.blk)];
      const int64_t d = 2 * Bi.l + 1;
      lin::Src s[lin::kMaxSrc];
      int ns = 0;
      for (int k : by_in[size_t(t.blk)]) {
        const auto& Bo = ir_out.b[size_t(paths[size_t(k)].second)];
        s[ns++] = {gy.at(Bo.off, Bo.mul, t.r0, d), Bo.mul, pk_[0][size_t(k) * size_t(ne) + size_t(t.e)].data(), Bo.mul};
      }
      lin::gemm(s, ns, t.r1 - t.r0, Bi.mul, nullptr, gx.at(Bi.off, Bi.mul, t.r0, d), Bi.mul, !overwrite);
    };
    if (tm_block.on()) return block_tasks(g, false, run);
    const TaskList& L = tasks(g, false);
    for_tasks(L, [&](int64_t i) { run(L.t[size_t(i)]); });
  }
  void kernel_fwd_gate(Engine& eng, const TaskList& L, real* y, int64_t N);  // after NlGateOp
  // OpenBLAS: the fixed task split (TM_LIN_FIXED); with TM_LIN_FIXED=0, at one thread or TM_LIN_TASKS=0 the per-path
  // loop below
  void forward(Engine& eng, const Graph& g) override {
    if (kern_) {
      if (!tm_block.on()) pack_used(g, true);
      if (gate_) return kernel_fwd_gate(eng, tasks(g, true), eng.val(out).data.data(), g.N);
      return kernel_fwd(g, eng.data_rows(in[0], g), eng.data_rows(out, g));
    }
    if (!fixed_on() && (!tasks_on() || tm_max_threads() == 1)) return forward_rows(eng, g);
    blas_serial();
    run_tasks_fwd(tasks(g, true), eng.val(in[0]).data.data(), eng.val(out).data.data(), g.N, g.NA);
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    if (kern_) {
      if (!tm_block.on()) pack_used(g, false);
      return kernel_bwd(g, eng.grad_rows(out, g), eng.grad_rows(in[0], g), ovw(0));
    }
    if (!fixed_on() && (!tasks_on() || tm_max_threads() == 1)) return backward_rows(eng, g);
    blas_serial();
    run_tasks_bwd(tasks(g, false), eng.val(out).grad.data(), X.grad.data(), g.N, ovw(0));
  }
  // one thread or TM_LIN_TASKS=0: one gemm_rows call per path (and element range), output zero-filled first
  void forward_rows(Engine& eng, const Graph& g) {
    const real* x = eng.val(in[0]).data.data();
    Value& Yv = eng.val(out);
    real* y = Yv.data.data();
    const int64_t N = g.N, NA = g.NA;  // stride, rows processed
    row_segments(Yv, NA, [&](int64_t off, int64_t w, int64_t lo, int64_t n) { std::fill_n(y + N * off + lo * w, n, real(0)); });
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const real* X = x + N * Bi.off;
      real* Yb = y + N * Bo.off;
      if (!per_elem) {
        blas::gemm_rows(false, NA * d, Bo.mul, Bi.mul, 1.0, X, Bi.mul, W[k].data(), Bo.mul,
                   1.0, Yb, Bo.mul);
      } else {
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {  // range r: element r % n_el
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], NA);
          if (b <= a) continue;
          const int64_t e = int64_t(r % size_t(g.n_el));
          blas::gemm_rows(false, (b - a) * d, Bo.mul, Bi.mul, 1.0, X + a * d * Bi.mul, Bi.mul,
                     W[k].data() + e * Bi.mul * Bo.mul, Bo.mul, 1.0,
                     Yb + a * d * Bo.mul, Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      const real* bv = bb.second.data();
      real* Yb = y + N * Bo.off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < NA; ++n)
        for (int u = 0; u < Bo.mul; ++u) Yb[n * Bo.mul + u] += bv[u];
    }
  }
  void backward_rows(Engine& eng, const Graph& g) {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    const real* gy = eng.val(out).grad.data();
    real* gx = X.grad.data();
    const int64_t N = g.N, NA = g.NA;
    std::vector<char> written(ir_in.b.size(), 0);  // first-writer overwrite: beta 0 on a block's first path
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = ovw(0) && !written[size_t(bi)] ? 0.0 : 1.0;
      written[size_t(bi)] = 1;
      if (!per_elem) {
        blas::gemm_rows(true, NA * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off, Bo.mul,
                   W[k].data(), Bo.mul, beta, gx + N * Bi.off, Bi.mul);
      } else {
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {  // range r: element r % n_el
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], NA);
          if (b <= a) continue;
          const int64_t e = int64_t(r % size_t(g.n_el));
          blas::gemm_rows(true, (b - a) * d, Bi.mul, Bo.mul, 1.0,
                     gy + N * Bo.off + a * d * Bo.mul, Bo.mul,
                     W[k].data() + e * Bi.mul * Bo.mul, Bo.mul, beta,
                     gx + N * Bi.off + a * d * Bi.mul, Bi.mul);
        }
      }
    }
  }
};

#ifdef TM_CPU_F32
// Polar charge normalization can amplify the rounding of a linear source map. Keep its
// weights and sums in double, rounding only the feature/gradient values at the op boundary.
struct PolarLinearOp : LinearOp {
  std::vector<std::vector<double>> weights;
  std::vector<std::pair<int, std::vector<double>>> biases;
  std::vector<double> input, output;
  std::vector<blas::PolarGemm> mixes;
  PolarLinearOp(const Params& p, bool elem) : LinearOp(p, elem) {
    for (size_t k = 0; k < paths.size(); ++k) weights.push_back(p.reals("w" + std::to_string(k)));
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) biases.push_back({int(bo), p.reals("b" + std::to_string(bo))});
    mixes.resize(paths.size() * size_t(per_elem ? n_el : 1));
    decltype(W)().swap(W);
    decltype(bias)().swap(bias);
    // forward/backward below always run the double GEMMs: no packed-weight kernel, drop its packed bias
    kern_ = false;
    decltype(bias_pk_)().swap(bias_pk_);
  }
  size_t workspace_bytes() const override {
    size_t b = (input.capacity() + output.capacity()) * sizeof(double);
    for (const auto& mix : mixes) b += mix.workspace_bytes();
    return b;
  }
  void release_workspace() override {
    std::vector<double>().swap(input);
    std::vector<double>().swap(output);
    for (auto& mix : mixes) mix.release_workspace();
  }
  void forward(Engine& eng, const Graph& g) override {
    const auto& x = eng.val(in[0]).data;
    auto& y = eng.val(out).data;
    input.assign(x.begin(), x.end());
    output.assign(y.size(), 0.0);
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& Bi = ir_in.b[size_t(paths[k].first)];
      const auto& Bo = ir_out.b[size_t(paths[k].second)];
      const int64_t d = 2 * Bi.l + 1;
      auto run = [&](int64_t a, int64_t b, int64_t e) {
        mixes[k * size_t(per_elem ? n_el : 1) + size_t(e)].run(false, (b - a) * d, Bo.mul, Bi.mul,
                        input.data() + g.N * Bi.off + a * d * Bi.mul, Bi.mul,
                        weights[k].data() + e * Bi.mul * Bo.mul, Bo.mul, 1.0,
                        output.data() + g.N * Bo.off + a * d * Bo.mul, Bo.mul);
      };
      if (!per_elem) run(0, g.NA, 0);
      else
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], g.NA);
          if (b > a) run(a, b, int64_t(r % size_t(g.n_el)));
        }
    }
    for (const auto& bb : biases) {
      const auto& Bo = ir_out.b[size_t(bb.first)];
      for (int64_t n = 0; n < g.NA; ++n)
        for (int u = 0; u < Bo.mul; ++u) output[size_t(g.N * Bo.off + n * Bo.mul + u)] += bb.second[size_t(u)];
    }
    std::copy(output.begin(), output.end(), y.begin());
  }
  void backward(Engine& eng, const Graph& g) override {
    auto& x = eng.val(in[0]);
    if (!x.needs_grad) return;
    const auto& gy = eng.val(out).grad;
    input.assign(gy.begin(), gy.end());
    if (ovw(0)) output.assign(x.grad.size(), 0.0);
    else output.assign(x.grad.begin(), x.grad.end());
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& Bi = ir_in.b[size_t(paths[k].first)];
      const auto& Bo = ir_out.b[size_t(paths[k].second)];
      const int64_t d = 2 * Bi.l + 1;
      auto run = [&](int64_t a, int64_t b, int64_t e) {
        mixes[k * size_t(per_elem ? n_el : 1) + size_t(e)].run(true, (b - a) * d, Bi.mul, Bo.mul,
                        input.data() + g.N * Bo.off + a * d * Bo.mul, Bo.mul,
                        weights[k].data() + e * Bi.mul * Bo.mul, Bo.mul, 1.0,
                        output.data() + g.N * Bi.off + a * d * Bi.mul, Bi.mul);
      };
      if (!per_elem) run(0, g.NA, 0);
      else
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], g.NA);
          if (b > a) run(a, b, int64_t(r % size_t(g.n_el)));
        }
    }
    std::copy(output.begin(), output.end(), x.grad.begin());
  }
};
#endif

// ---------------------------------------------------------------- add
struct AddOp : Op {
  std::string name() const override { return "add"; }
  bool node_rows() const override { return true; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = eng.val(in[0]).kind;
    eng.val(out).ir = eng.val(in[0]).ir;
    eng.val(out).cols = eng.val(in[0]).cols;
  }
  void forward(Engine& eng, const Graph& g) override {
    const NodeRows A = eng.data_rows(in[0], g), B = eng.data_rows(in[1], g), O = eng.data_rows(out, g);
    row_segments(eng.val(out), g.NA, [&](int64_t off, int64_t w, int64_t lo, int64_t n) {
      const real *a = A.at(off, w, lo), *b = B.at(off, w, lo);
      real* o = O.at(off, w, lo);
      TM_PARALLEL_FOR_IF(tm_bytes_ns(3 * sizeof(real) * n))
      for (int64_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
    });
  }
  bool may_overwrite(int) const override { return in[0] != in[1]; }
  void backward(Engine& eng, const Graph& g) override {
    const NodeRows GO = eng.grad_rows(out, g);
    for (int k = 0; k < 2; ++k) {
      if (!eng.val(in[k]).needs_grad) continue;
      const NodeRows GV = eng.grad_rows(in[k], g);
      const bool set = ovw(k);
      row_segments(eng.val(out), g.NA, [&](int64_t off, int64_t w, int64_t lo, int64_t n) {
        const real* go = GO.at(off, w, lo);
        real* gv = GV.at(off, w, lo);
        TM_PARALLEL_FOR_IF(tm_bytes_ns(3 * sizeof(real) * n))
        for (int64_t i = 0; i < n; ++i) gv[i] = set ? go[i] : gv[i] + go[i];
      });
    }
  }
};

// ---------------------------------------------------------------- act
struct ActOp : Op {
  int fn;
  real cst;
  ActOp(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  std::string name() const override { return "act"; }
  bool node_rows() const override { return true; }
  bool may_overwrite(int q) const override { return q == 0; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  void forward(Engine& eng, const Graph& g) override {
    const NodeRows X = eng.data_rows(in[0], g), Y = eng.data_rows(out, g);
    row_segments(eng.val(out), g.NA, [&](int64_t off, int64_t w, int64_t lo, int64_t n) {
      const real* x = X.at(off, w, lo);
      real* y = Y.at(off, w, lo);
      const int64_t nb = (n + ACT_BLOCK - 1) / ACT_BLOCK;
      TM_PARALLEL_FOR_IF(3. * n)
      for (int64_t b = 0; b < nb; ++b) {
        const int64_t i0 = b * ACT_BLOCK;
        act_eval(fn, cst, x + i0, y + i0, (real*)nullptr, std::min(ACT_BLOCK, n - i0));
      }
    });
  }
  void backward(Engine& eng, const Graph& g) override {
    if (!eng.val(in[0]).needs_grad) return;
    const NodeRows X = eng.data_rows(in[0], g), GX = eng.grad_rows(in[0], g), GY = eng.grad_rows(out, g);
    const bool set = ovw(0);
    row_segments(eng.val(out), g.NA, [&](int64_t off, int64_t w, int64_t lo, int64_t n) {
      const real *x = X.at(off, w, lo), *gy = GY.at(off, w, lo);
      real* gx = GX.at(off, w, lo);
      const int64_t nb = (n + ACT_BLOCK - 1) / ACT_BLOCK;
      TM_PARALLEL_FOR_IF(3. * n)
      for (int64_t b = 0; b < nb; ++b) {
        const int64_t i0 = b * ACT_BLOCK, m = std::min(ACT_BLOCK, n - i0);
        real da[ACT_BLOCK];
        act_eval(fn, real(1), x + i0, (real*)nullptr, da, m);
        for (int64_t k = 0; k < m; ++k) {
          const int64_t i = i0 + k;
          const real d = gy[i] * cst * da[k];
          gx[i] = set ? d : gx[i] + d;
        }
      }
    });
  }
};

// ---------------------------------------------------------------- gate
// out scalars = act_s(x[:ns]); gated block k = x_k * act_g(gate[goff_k + u])
struct GateOp : Op {
  Irreps ir_in, ir_out;
  int ns;
  int fs, fg;
  real cs, cg;
  std::vector<std::array<int64_t, 3>> gated;  // in_block, out_block, gate offset
  double node_ns() const {  // about the time of one node
    return 3. * ir_in.b[0].mul + tm_bytes_ns(2 * sizeof(real) * ir_in.dim);
  }
  GateOp(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    ns = int(p.i("n_scalars"));
    fs = int(p.ints("acts")[0]);
    fg = int(p.ints("acts")[1]);
    cs = p.reals("csts")[0];
    cg = p.reals("csts")[1];
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) gated.push_back({gg[k], gg[k + 1], gg[k + 2]});
    // The backward writes every element of the input's gradient exactly once when the gated blocks are all
    // the non-scalar blocks, each once, and their gate channels tile the gate slots: then the first writer
    // of that gradient may store instead of accumulate (as NlGateOp does).
    const int64_t S0 = ir_in.b[0].mul, ng = S0 - ns;
    bool ok = ir_in.b[0].l == 0 && ng >= 0;
    std::vector<char> blk(ir_in.b.size(), 0), slot(size_t(ng > 0 ? ng : 0), 0);
    for (auto& gk : gated) {
      if (!ok || gk[0] <= 0 || gk[0] >= int64_t(ir_in.b.size()) || blk[size_t(gk[0])]) { ok = false; break; }
      blk[size_t(gk[0])] = 1;
      const int64_t mul = ir_in.b[size_t(gk[0])].mul;
      if (gk[2] < 0 || gk[2] + mul > ng) { ok = false; break; }
      for (int64_t u = 0; u < mul && ok; ++u) {
        if (slot[size_t(gk[2] + u)]) ok = false;
        slot[size_t(gk[2] + u)] = 1;
      }
    }
    for (size_t k = 1; ok && k < blk.size(); ++k) ok = blk[k] != 0;
    for (size_t u = 0; ok && u < slot.size(); ++u) ok = slot[u] != 0;
    full_cover = ok;
  }
  bool full_cover = false;
  // Per-thread scratch of the node loops (one slice per thread, a multiple of 16 reals apart): sized before the
  // parallel region, indexed by tm_thread_id() inside it. Freed by release_workspace, counted in workspace_bytes.
  std::vector<real> scr;
  size_t scr_stride = 0;
  real* scratch(size_t per_thread) {
    scr_stride = (per_thread + 15) & ~size_t(15);
    const size_t need = scr_stride * size_t(tm_max_threads());
    if (scr.size() < need) scr.resize(need);
    return scr.data();
  }
  real* slice(real* base) const { return base + scr_stride * size_t(tm_thread_id()); }
  size_t workspace_bytes() const override { return scr.capacity() * sizeof(real); }
  void release_workspace() override { std::vector<real>().swap(scr); }
  std::string name() const override { return "gate"; }
  bool may_overwrite(int q) const override { return q == 0 && full_cover; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }
  void forward(Engine& eng, const Graph& g) override {
    const real* x = eng.val(in[0]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    real* const base = scratch(size_t(S0 - ns));
    TM_PARALLEL_FOR_IF(node_ns() * g.NA)
    for (int64_t n = 0; n < g.NA; ++n) {
      const real* s = x + n * S0;  // block 0 is scalar: [N, 1, ns+ng]
      real* ga = slice(base);
      act_eval(fs, cs, s, y + n * ns, (real*)nullptr, ns);
      act_eval(fg, cg, s + ns, ga, (real*)nullptr, S0 - ns);  // each gate once
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul;
        const real* xb = x + N * Bi.off + n * d * mul;
        real* yb = y + N * Bo.off + n * d * mul;
        const real* gb = ga + gk[2];
        for (int64_t m = 0; m < d; ++m)
          for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = xb[m * mul + u] * gb[u];
      }
    }
  }
  // Per node: the scalar part, then each gated block over contiguous rows of channels (m outer, u inner):
  // gx = gy * act_g(gate) and the channel sums of gy * x (in the order of m, as before) for the gate's gradient.
  // The activation values and slopes of the gates are computed once per node. The first writer of the input's
  // gradient stores (ovw) instead of accumulating.
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    const real* x = X.data.data();
    real* gx = X.grad.data();
    const real* gy = eng.val(out).grad.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul, ng = S0 - ns;
    const bool set = ovw(0);
    int64_t maxmul = 1;
    for (auto& gk : gated) maxmul = std::max<int64_t>(maxmul, ir_in.b[gk[0]].mul);
    real* const base = scratch(size_t(ns + 2 * ng + maxmul));  // act_s'(scalars) | c_g act_g | c_g act_g' | acc
    TM_PARALLEL_FOR_IF(node_ns() * g.NA)
    for (int64_t n = 0; n < g.NA; ++n) {
      const real* s = x + n * S0;
      real* gs = gx + n * S0;
      real* ds = slice(base);
      real* ag = ds + ns;
      real* dg = ag + ng;
      real* ac = dg + ng;
      act_eval(fs, real(1), s, (real*)nullptr, ds, ns);
      act_eval(fg, cg, s + ns, ag, dg, ng);
      if (set)
        for (int u = 0; u < ns; ++u) gs[u] = gy[n * ns + u] * cs * ds[u];
      else
        for (int u = 0; u < ns; ++u) gs[u] += gy[n * ns + u] * cs * ds[u];
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul;
        const real* xb = x + N * Bi.off + n * d * mul;
        real* gxb = gx + N * Bi.off + n * d * mul;
        const real* gyb = gy + N * Bo.off + n * d * mul;
        const real* agb = ag + gk[2];
        std::fill(ac, ac + mul, real(0));
        if (set) {
          for (int64_t m = 0; m < d; ++m) {
            const real* gyr = gyb + m * mul;
            const real* xr = xb + m * mul;
            real* gxr = gxb + m * mul;
            for (int64_t u = 0; u < mul; ++u) {
              gxr[u] = gyr[u] * agb[u];
              ac[u] += gyr[u] * xr[u];
            }
          }
        } else {
          for (int64_t m = 0; m < d; ++m) {
            const real* gyr = gyb + m * mul;
            const real* xr = xb + m * mul;
            real* gxr = gxb + m * mul;
            for (int64_t u = 0; u < mul; ++u) {
              gxr[u] += gyr[u] * agb[u];
              ac[u] += gyr[u] * xr[u];
            }
          }
        }
        real* gg = gs + ns + gk[2];
        const real* dgb = dg + gk[2];
        if (set)
          for (int64_t u = 0; u < mul; ++u) gg[u] = ac[u] * dgb[u];
        else
          for (int64_t u = 0; u < mul; ++u) gg[u] += ac[u] * dgb[u];
      }
    }
  }
};

// ---------------------------------------------------------------- nl_gate
// The NonLinear interaction block's node_div -> add -> gate chain in one pass (turbomace.lowering.fuse_nl_gate):
// y = gate(x), x = m1 / (a rho + b) + res; in = [m1, rho, res]. res may hold only some of x's blocks
// (res_blocks[j] = the x block res block j adds to); x is never stored, the backward recomputes it.
struct NlGateOp : GateOp {
  real a, b;
  std::vector<int64_t> res_blocks;
  std::vector<int> rmap;  // x block -> res block or -1
  NlGateOp(const Params& p) : GateOp(p), a(real(p.f("a"))), b(real(p.f("b"))), res_blocks(p.ints("res_blocks")) {
    rmap.assign(ir_in.b.size(), -1);
    for (size_t j = 0; j < res_blocks.size(); ++j) {
      if (res_blocks[j] < 0 || res_blocks[j] >= int64_t(ir_in.b.size()))
        throw std::runtime_error("nl_gate: res block out of range");
      rmap[size_t(res_blocks[j])] = int(j);
    }
    std::vector<char> cov(ir_in.b.size(), 0);
    cov[0] = 1;
    for (auto& gk : gated) cov[size_t(gk[0])] = 1;
    if (ir_in.b[0].l != 0 || !std::all_of(cov.begin(), cov.end(), [](char c) { return c != 0; }))
      throw std::runtime_error("nl_gate: every non-scalar input block must be gated");
    gate_of_out.assign(ir_out.b.size(), -1);
    for (size_t k = 0; k < gated.size(); ++k)
      if (gated[k][1] > 0 && gated[k][1] < int64_t(ir_out.b.size())) gate_of_out[size_t(gated[k][1])] = int(k);
  }
  // every output block is the scalars (block 0, ns channels) or one gated block: what load_rows can produce
  bool loads_every_block() const {
    if (ir_out.b.empty() || ir_out.b[0].l != 0 || ir_out.b[0].mul != ns) return false;
    for (size_t ob = 1; ob < ir_out.b.size(); ++ob) {
      if (gate_of_out[ob] < 0) return false;
      const auto& Bi = ir_in.b[size_t(gated[size_t(gate_of_out[ob])][0])];
      if (Bi.mul != ir_out.b[ob].mul || Bi.l != ir_out.b[ob].l) return false;
    }
    return true;
  }
  std::string name() const override { return "nl_gate"; }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  bool may_overwrite(int) const override { return in[0] != in[1] && in[0] != in[2] && in[1] != in[2]; }
  void declare(Engine& eng) override {
    GateOp::declare(eng);
    const Irreps& im = eng.val(in[0]).ir;
    const Irreps& ir = eng.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) throw std::runtime_error("nl_gate: input irreps do not match the gate");
  }
  // forward()'s arithmetic for load_rows, expression for expression, so that the compiler forms (and contracts)
  // the same operations per element; forward() is the reference. The test compares the two
  // bit for bit in every ISA module.
  // 1 / (a rho + b) of node n
  real inv_of(const real* rho, int64_t n) const { return real(1) / (a * rho[n] + b); }
  // x = m1 / (a rho + b) + res for cnt contiguous channels of x's scalar block (q0: res's, or null)
  static void x_scalars(const real* m0, const real* q0, real inv, real* xs, int64_t cnt) {
    if (q0)
      for (int64_t u = 0; u < cnt; ++u) xs[u] = m0[u] * inv + q0[u];
    else
      for (int64_t u = 0; u < cnt; ++u) xs[u] = m0[u] * inv;
  }
  // one row (component m) of a gated block: y = x gate, x = m1 / (a rho + b) + res (qr: res's row, or null)
  static void gated_row(const real* xr, const real* qr, real inv, const real* gb, real* yr, int64_t mul) {
    if (qr)
      for (int64_t u = 0; u < mul; ++u) yr[u] = (xr[u] * inv + qr[u]) * gb[u];
    else
      for (int64_t u = 0; u < mul; ++u) yr[u] = (xr[u] * inv) * gb[u];
  }
  // pointers of x's block k: m1's rows, res's rows (null when res has no such block)
  const real* m1_block(Engine& eng, int64_t N, int k) const {
    return eng.val(in[0]).data.data() + N * ir_in.b[size_t(k)].off;
  }
  const real* res_block(Engine& eng, int64_t N, int k) const {
    const int rj = rmap[size_t(k)];
    const Value& Rs = eng.val(in[2]);
    return rj >= 0 ? Rs.data.data() + N * Rs.ir.b[size_t(rj)].off : nullptr;
  }
  // rows of x block k for node n: m1 + N off + n w, res likewise (nullptr when res has no such block)
  void forward(Engine& eng, const Graph& g) override {
    if (out_unstored) return;  // a fused linear computes the output while it loads it (load_rows)
    const Value& M = eng.val(in[0]);
    const Value& Rs = eng.val(in[2]);
    const real* rho = eng.val(in[1]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul, ng = S0 - ns;
    const int r0 = rmap[0];
    real* const base = scratch(size_t(S0 + ng));
    TM_PARALLEL_FOR_IF(node_ns() * g.NA)
    for (int64_t n = 0; n < g.NA; ++n) {
      const real inv = real(1) / (a * rho[n] + b);
      real* const xs = slice(base);
      real* const ga = xs + S0;
      const real* m0 = M.data.data() + n * S0;
      if (r0 >= 0) {
        const real* q0 = Rs.data.data() + N * Rs.ir.b[size_t(r0)].off + n * S0;
        for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = m0[u] * inv + q0[u];
      } else {
        for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = m0[u] * inv;
      }
      act_eval(fs, cs, xs, y + n * ns, (real*)nullptr, ns);
      act_eval(fg, cg, xs + ns, ga, (real*)nullptr, ng);
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul, w = d * mul;
        const real* xb = M.data.data() + N * Bi.off + n * w;
        real* yb = y + N * Bo.off + n * w;
        const real* gb = ga + gk[2];
        const int rj = rmap[size_t(gk[0])];
        if (rj >= 0) {
          const real* qb = Rs.data.data() + N * Rs.ir.b[size_t(rj)].off + n * w;
          for (int64_t m = 0; m < d; ++m)
            for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = (xb[m * mul + u] * inv + qb[m * mul + u]) * gb[u];
        } else {
          for (int64_t m = 0; m < d; ++m)
            for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = (xb[m * mul + u] * inv) * gb[u];
        }
      }
    }
  }
  // Fused linear: rows of nodes [n0, n1) of the output's block ob (node-major, rows of the block's width, as
  // forward() stores them at y + N off + n0 w) into dst, with forward()'s arithmetic: the same bits. Only the gates
  // of block ob are evaluated (each element on its own, as forward()'s pass over all of them does). scr: load_scratch()
  // reals.
  int64_t load_scratch() const { return ir_in.b[0].mul; }
  void load_rows(Engine& eng, int64_t N, int ob, int64_t n0, int64_t n1, real* dst, real* scr) const {
    const real* rho = eng.val(in[1]).data.data();
    const int64_t S0 = ir_in.b[0].mul;
    const real* m1s = m1_block(eng, N, 0);
    const real* q0s = res_block(eng, N, 0);
    if (ob == 0) {  // the activated scalars
      for (int64_t n = n0; n < n1; ++n) {
        x_scalars(m1s + n * S0, q0s ? q0s + n * S0 : nullptr, inv_of(rho, n), scr, ns);
        act_eval(fs, cs, scr, dst + (n - n0) * ns, (real*)nullptr, ns);
      }
      return;
    }
    const auto& gk = gated[size_t(gate_of_out[size_t(ob)])];
    const auto& Bi = ir_in.b[size_t(gk[0])];
    const int64_t d = 2 * Bi.l + 1, mul = Bi.mul, w = d * mul, c0 = ns + gk[2];
    const real* xb = m1_block(eng, N, int(gk[0]));
    const real* qb = res_block(eng, N, int(gk[0]));
    for (int64_t n = n0; n < n1; ++n) {
      const real inv = inv_of(rho, n);
      x_scalars(m1s + n * S0 + c0, q0s ? q0s + n * S0 + c0 : nullptr, inv, scr, mul);
      act_eval(fg, cg, scr, scr, (real*)nullptr, mul);  // this block's gates
      real* yb = dst + (n - n0) * w;
      for (int64_t m = 0; m < d; ++m)
        gated_row(xb + n * w + m * mul, qb ? qb + n * w + m * mul : nullptr, inv, scr, yb + m * mul, mul);
    }
  }
  std::vector<int> gate_of_out;  // output block -> index into gated (-1: the scalar block 0)
  void backward(Engine& eng, const Graph& g) override {
    Value& M = eng.val(in[0]);
    Value& Rh = eng.val(in[1]);
    Value& Rs = eng.val(in[2]);
    if (!M.needs_grad && !Rh.needs_grad && !Rs.needs_grad) return;
    const real* gy = eng.val(out).grad.data();
    const real* rho = Rh.data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    const bool set_m = ovw(0), set_r = ovw(2), set_rho = ovw(1);
    const bool gm = M.needs_grad, gr = Rs.needs_grad, grh = Rh.needs_grad;
    auto put = [](real* p, real v, bool set) { *p = set ? v : *p + v; };
    int64_t maxmul = 1;
    for (auto& gk : gated) maxmul = std::max<int64_t>(maxmul, ir_in.b[gk[0]].mul);
    real* const base = scratch(size_t(2 * S0 + 2 * (S0 - ns) + 2 * maxmul));
    TM_PARALLEL_FOR_IF(node_ns() * g.NA)
    for (int64_t n = 0; n < g.NA; ++n) {
      const real inv = real(1) / (a * rho[n] + b);
      real* const xs = slice(base);
      real* const gxs = xs + S0;
      real* const ag = gxs + S0;
      real* const dg = ag + (S0 - ns);
      real* const acc = dg + (S0 - ns);
      real* const rs = acc + maxmul;
      std::fill(rs, rs + maxmul, real(0));  // per channel: sum of dE/dx * m1 / (a rho + b) over the gated blocks
      const real* m0 = M.data.data() + n * S0;
      const int r0 = rmap[0];
      const real* q0 = r0 >= 0 ? Rs.data.data() + N * Rs.ir.b[size_t(r0)].off + n * S0 : nullptr;
      for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = q0 ? m0[u] * inv + q0[u] : m0[u] * inv;
      act_eval(fs, real(1), xs, (real*)nullptr, gxs, ns);
      for (int u = 0; u < ns; ++u) gxs[size_t(u)] = gy[n * ns + u] * cs * gxs[size_t(u)];
      act_eval(fg, cg, xs + ns, ag, dg, S0 - ns);
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul, w = d * mul;
        const real* xb = M.data.data() + N * Bi.off + n * w;
        const real* gyb = gy + N * Bo.off + n * w;
        real* gmb = gm ? M.grad.data() + N * Bi.off + n * w : nullptr;
        const int rj = rmap[size_t(gk[0])];
        const real* qb = rj >= 0 ? Rs.data.data() + N * Rs.ir.b[size_t(rj)].off + n * w : nullptr;
        real* grb = rj >= 0 && gr ? Rs.grad.data() + N * Rs.ir.b[size_t(rj)].off + n * w : nullptr;
        const real* agb = ag + gk[2];
        real* ac = acc;
        real* rr = rs;
        std::fill(ac, ac + mul, real(0));
        for (int64_t m = 0; m < d; ++m) {  // contiguous over channels
          const real* xr = xb + m * mul;
          const real* gyr = gyb + m * mul;
          const real* qr = qb ? qb + m * mul : nullptr;
          for (int64_t u = 0; u < mul; ++u) {
            const real xm = xr[u] * inv;
            const real gx = gyr[u] * agb[u];
            ac[u] += gyr[u] * (qr ? xm + qr[u] : xm);
            rr[u] += gx * xm;
          }
          if (gmb)
            for (int64_t u = 0; u < mul; ++u) put(gmb + m * mul + u, gyr[u] * agb[u] * inv, set_m);
          if (grb)
            for (int64_t u = 0; u < mul; ++u) put(grb + m * mul + u, gyr[u] * agb[u], set_r);
        }
        for (int64_t u = 0; u < mul; ++u) gxs[size_t(ns + gk[2] + u)] = ac[u] * dg[size_t(gk[2] + u)];
      }
      real racc = 0;
      for (int64_t u = 0; u < maxmul; ++u) racc += rs[size_t(u)];
      // Keep the density reduction independent of the overwrite stores below. Otherwise GCC may
      // vectorise only one store path, rounding products separately there but contracting the scalar
      // path into FMAs: TM_OVERWRITE would then change dE/drho (and the resulting forces).
      for (int64_t u = 0; u < S0; ++u) racc += gxs[size_t(u)] * (m0[u] * inv);
      real* gm0 = gm ? M.grad.data() + n * S0 : nullptr;
      real* gr0 = q0 && gr ? Rs.grad.data() + N * Rs.ir.b[size_t(r0)].off + n * S0 : nullptr;
      for (int64_t u = 0; u < S0; ++u) {
        const real gx = gxs[size_t(u)];
        if (gm0) put(gm0 + u, gx * inv, set_m);
        if (gr0) put(gr0 + u, gx, set_r);
      }
      if (grh) put(Rh.grad.data() + n, -a * racc * inv, set_rho);
    }
  }
};

// ---------------------------------------------------------------- linear with the gate in its loads
bool LinearOp::fuse_input(Op& producer) {
  auto* gp = dynamic_cast<NlGateOp*>(&producer);
  if (!gp || !kern_ || !gate_load_on_ || !gp->loads_every_block()) return false;
  const Irreps& yo = gp->ir_out;  // the gate output this linear reads
  if (yo.b.size() != ir_in.b.size()) return false;
  for (size_t k = 0; k < yo.b.size(); ++k)
    if (yo.b[k].mul != ir_in.b[k].mul || yo.b[k].l != ir_in.b[k].l) return false;
  for (const auto& pq : paths)  // a path maps rows of node n to rows of node n
    if (ir_in.b[size_t(pq.first)].l != ir_out.b[size_t(pq.second)].l) return false;
  size_t chunks = 0;  // the A chunks of the widest output block
  for (size_t bo = 0; bo < ir_out.b.size(); ++bo) {
    const int64_t d = 2 * ir_out.b[bo].l + 1, rows = gate_chunk_nodes(d) * d;
    size_t s = 0;
    for (int k : by_out[bo]) s += size_t(rows * ir_in.b[size_t(paths[size_t(k)].first)].mul);
    chunks = std::max(chunks, s);
  }
  gws_need_ = ((size_t(gp->load_scratch()) + 15) & ~size_t(15)) + chunks;
  gate_ = gp;
  tl_[1] = TaskList{};
  return true;
}

void LinearOp::kernel_fwd_gate(Engine& eng, const TaskList& L, real* y, int64_t N) {
  const int ne = n_w();
  const size_t off_a = (size_t(gate_->load_scratch()) + 15) & ~size_t(15);
  gws_stride_ = (gws_need_ + 15) & ~size_t(15);
  const size_t need = gws_stride_ * size_t(tm_max_threads());
  if (gws_.size() < need) gws_.resize(need);  // grows once: the per-thread need is fixed by the model
  real* const base = gws_.data();
  for_tasks(L, [&](int64_t i) {
    const LinTask& t = L.t[size_t(i)];
    const auto& Bo = ir_out.b[size_t(t.blk)];
    const int64_t d = 2 * Bo.l + 1, step = gate_chunk_nodes(d) * d;
    real* const ws = base + gws_stride_ * size_t(tm_thread_id());
    const int bx = bias_of[size_t(t.blk)];
    const real* bias_p = bx >= 0 ? bias_pk_[size_t(bx)].data() : nullptr;
    for (int64_t r = t.r0; r < t.r1; r += step) {  // task bounds are whole nodes (make_tasks)
      const int64_t re = std::min(t.r1, r + step);
      lin::Src s[lin::kMaxSrc];
      int ns = 0;
      real* buf = ws + off_a;
      for (int k : by_out[size_t(t.blk)]) {
        const int bi = paths[size_t(k)].first;
        const int64_t mi = ir_in.b[size_t(bi)].mul;
        gate_->load_rows(eng, N, bi, r / d, re / d, buf, ws);
        s[ns++] = {buf, mi, pk_[1][size_t(k) * size_t(ne) + size_t(t.e)].data(), mi};
        buf += (re - r) * mi;
      }
      lin::gemm(s, ns, re - r, Bo.mul, bias_p, y + N * Bo.off + r * Bo.mul, Bo.mul, false);
    }
  });
}

// ---------------------------------------------------------------- edge_sum / node_div
struct EdgeSumOp : Op {
  int64_t col;
  EdgeSumOp(const Params& p) : col(p.i("col")) {}
  std::string name() const override { return "edge_sum"; }
  bool node_rows() const override { return true; }  // (an edge belongs to its receiver)
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  // d(column)/dr per edge, evaluated in the forward pass with the value (same table row, same arithmetic as the
  // backward's own evaluation), so the backward is a streaming pass (TM_NODE_DIV=0: the
  // backward evaluates the table again)
  std::vector<real> dv;
  bool dv_ok = false, use_dv = false;
  int64_t dv_na = -1;  // the rows the forward evaluated (the backward must see the same)
  static bool keep_dv() {
    static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  size_t workspace_bytes() const override { return (dv.capacity() + av.capacity() + ad.capacity()) * sizeof(real); }
  void release_workspace() override {
    std::vector<real>().swap(dv);
    std::vector<real>().swap(av);
    std::vector<real>().swap(ad);
    dv_ok = false;
    alch_fwd = false;
  }
  // Alchemical edge weights: rho_n = sum_e w_e R_e. The forward keeps R_e and dR_e/dr for the backward,
  // which adds w_e go dR/dr to dE/dr and go R_e to dE/dw_e.
  std::vector<real> av, ad;
  static double eval_ns(const RadialFn& R) {  // one edge: a table, or the network
    int64_t n;
    return R.spline_layout(&n) ? 30. : 1000.;
  }
  bool alch_fwd = false, alch_bwd = false;
  void node_prepare(Engine& eng, const Graph& g, bool forward) override {
    if (!forward) {
      if (alch_fwd && dv_na != g.NA)
        throw std::runtime_error("edge_sum: alchemical backward over other rows than the forward");
      use_dv = dv_ok && dv_na == g.NA;
      alch_bwd = alch_fwd;
      dv_ok = alch_fwd = false;
      return;
    }
    alch_fwd = eng.alchemical();
    dv_ok = !alch_fwd && keep_dv();
    dv_na = g.NA;
    if (dv_ok && int64_t(dv.size()) < g.E) dv.resize(size_t(g.E));
    if (alch_fwd && int64_t(av.size()) < g.E) av.resize(size_t(g.E)), ad.resize(size_t(g.E));
  }
  void forward(Engine& eng, const Graph& g) override {
    if (!tm_block.on()) node_prepare(eng, g, true);
    const RadialFn* R = get_radial(eng, in[0]);
    const NodeRows O = eng.data_rows(out, g);
    const double* const w = alch_fwd ? eng.alch_we.data() : nullptr;
    real* const d = dv.data();
    TM_PARALLEL_FOR_IF(eval_ns(*R) * g.E)
    for (int64_t k = tm_block.first(); k < tm_block.last(g.NA); ++k) {
      const int64_t n = tm_block.node(k), end = g.row_ptr[n + 1];
      real s = 0, v[64];
      if (w) {
        for (int64_t e = g.row_ptr[n]; e < end; ++e) {
          R->eval(g, e, col, 1, &av[size_t(e)], &ad[size_t(e)]);
          s += real(w[e]) * av[size_t(e)];
        }
      } else if (dv_ok) {
        for (int64_t e = g.row_ptr[n], m; e < end; e += m) {
          m = std::min<int64_t>(64, end - e);
          R->eval_column(g, e, m, col, v, d + e);
          for (int64_t i = 0; i < m; ++i) s += v[i];
        }
      } else {
        for (int64_t e = g.row_ptr[n]; e < end; ++e) {
          R->eval(g, e, col, 1, v, nullptr);
          s += v[0];
        }
      }
      *O.at(0, 1, k) = s;
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    if (!tm_block.on()) node_prepare(eng, g, false);
    const RadialFn* R = get_radial(eng, in[0]);
    const NodeRows GO = eng.grad_rows(out, g);
    real* const gr = eng.val(eng.r_id).grad.data();
    const double* const w = alch_bwd ? eng.alch_we.data() : nullptr;
    double* const ga = alch_bwd ? eng.alch_ge.data() : nullptr;
    const real* const d = dv.data();
    TM_PARALLEL_FOR_IF((alch_bwd || use_dv ? 3. : eval_ns(*R)) * g.E)
    for (int64_t k = tm_block.first(); k < tm_block.last(g.NA); ++k) {
      const int64_t n = tm_block.node(k), end = g.row_ptr[n + 1];
      const real go = *GO.at(0, 1, k);
      if (w) {
        for (int64_t e = g.row_ptr[n]; e < end; ++e) {
          gr[e] += go * (real(w[e]) * ad[size_t(e)]);
          ga[e] += double(go) * double(av[size_t(e)]);
        }
      } else if (use_dv) {
        for (int64_t e = g.row_ptr[n]; e < end; ++e) gr[e] += go * d[e];
      } else {
        for (int64_t e = g.row_ptr[n]; e < end; ++e) {
          real v, dr;
          R->eval(g, e, col, 1, &v, &dr);
          gr[e] += go * dr;
        }
      }
    }
  }
};

struct NodeDivOp : Op {
  real a, b;
  NodeDivOp(const Params& p) : a(p.f("a")), b(p.f("b")) {}
  std::string name() const override { return "node_div"; }
  bool node_rows() const override { return fused(); }
  bool may_overwrite(int) const override { return in[0] != in[1]; }
  void bwd_reads(std::vector<int>& v) const override {  // rho and its own output
    v.push_back(in[1]);
    v.push_back(out);
  }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  // TM_NODE_DIV=0: the per-block loops below (one parallel region per irreps block, a scratch vector for
  // dE/drho); otherwise one parallel region over nodes doing every block (density follow-up), same arithmetic
  static bool fused() {
    static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  void forward(Engine& eng, const Graph& g) override {
    const Value& X = eng.val(in[0]);
    if (fused()) {
      const int nbk = int(X.ir.b.size());
      const NodeRows XD = eng.data_rows(in[0], g), YD = eng.data_rows(out, g), R = eng.data_rows(in[1], g);
      TM_PARALLEL_FOR_IF(tm_bytes_ns(2 * sizeof(real) * X.ir.dim * g.NA))
      for (int64_t n = tm_block.first(); n < tm_block.last(g.NA); ++n) {
        const real inv = real(1) / (a * *R.at(0, 1, n) + b);
        for (int bi = 0; bi < nbk; ++bi) {
          const int64_t w = X.ir.block_dim(bi), off = X.ir.b[size_t(bi)].off;
          const real* xb = XD.at(off, w, n);
          real* yb = YD.at(off, w, n);
#pragma omp simd
          for (int64_t k = 0; k < w; ++k) yb[k] = xb[k] * inv;
        }
      }
      return;
    }
    const real* rho = eng.val(in[1]).data.data();
    real* y = eng.val(out).data.data();
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const real* xb = X.data.data() + g.N * X.ir.b[bi].off;
      real* yb = y + g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * rho[n] + b);
        for (int64_t k = 0; k < w; ++k) yb[n * w + k] = xb[n * w + k] * inv;
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    Value& Rho = eng.val(in[1]);
    const real* gy = eng.val(out).grad.data();
    const real* y = eng.val(out).data.data();
    const bool set_x = ovw(0);
    if (fused()) {
      const int nbk = int(X.ir.b.size());
      const bool gxn = X.needs_grad, grn = Rho.needs_grad, set_r = ovw(1);
      const NodeRows GX = eng.grad_rows(in[0], g), GR = eng.grad_rows(in[1], g), R = eng.data_rows(in[1], g);
      const NodeRows GY = eng.grad_rows(out, g), Y = eng.data_rows(out, g);
      TM_PARALLEL_FOR_IF(tm_bytes_ns(4 * sizeof(real) * X.ir.dim * g.NA))
      for (int64_t n = tm_block.first(); n < tm_block.last(g.NA); ++n) {
        const real inv = real(1) / (a * *R.at(0, 1, n) + b);
        real gr = 0;
        for (int bi = 0; bi < nbk; ++bi) {
          const int64_t w = X.ir.block_dim(bi), off = X.ir.b[size_t(bi)].off;
          const real* gyb = GY.at(off, w, n);
          const real* yb = Y.at(off, w, n);
          if (gxn) {
            real* gxb = GX.at(off, w, n);
            if (set_x) {
#pragma omp simd
              for (int64_t k = 0; k < w; ++k) gxb[k] = gyb[k] * inv;
            } else {
#pragma omp simd
              for (int64_t k = 0; k < w; ++k) gxb[k] = gxb[k] + gyb[k] * inv;
            }
          }
          if (grn) {
            // 8 interleaved partial sums combined in a fixed order (vectorisable, deterministic; the
            // sequential sum of TM_NODE_DIV=0 was latency bound)
            real p[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int64_t k = 0;
            for (; k + 8 <= w; k += 8)
#pragma omp simd
              for (int j = 0; j < 8; ++j) p[j] += gyb[k + j] * yb[k + j];
            for (; k < w; ++k) p[k & 7] += gyb[k] * yb[k];
            const real acc = ((p[0] + p[4]) + (p[1] + p[5])) + ((p[2] + p[6]) + (p[3] + p[7]));
            gr += -a * acc * inv;
          }
        }
        if (grn) {
          real& to = *GR.at(0, 1, n);
          to = set_r ? gr : to + gr;
        }
      }
      return;
    }
    std::vector<real> grho(Rho.needs_grad ? g.N : 0, real(0));
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const int64_t base = g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * Rho.data[n] + b);
        real acc = 0;
        for (int64_t k = 0; k < w; ++k) {
          const real gg = gy[base + n * w + k];
          if (X.needs_grad) {
            real& gx = X.grad[base + n * w + k];
            gx = set_x ? gg * inv : gx + gg * inv;
          }
          acc += gg * y[base + n * w + k];
        }
        if (Rho.needs_grad) grho[n] += -a * acc * inv;
      }
    }
    if (Rho.needs_grad) {
      const bool set = ovw(1);
      for (int64_t n = 0; n < g.NA; ++n) Rho.grad[n] = set ? grho[n] : Rho.grad[n] + grho[n];
    }
  }
};

// ---------------------------------------------------------------- zbl
struct ZblOp : Op {
  std::vector<double> c, radii, Z;  // the short-range repulsion is evaluated in float64
  int p;
  double a_exp, a_pref;
  ZblOp(const Params& prm)
      : c(prm.reals("c")), radii(prm.reals("radii")), Z(prm.reals("Z")), p(int(prm.i("p"))),
        a_exp(prm.f("a_exp")), a_pref(prm.f("a_prefactor")) {
    const size_t n = Z.size();  // screening length per element pair, as edge() computed it per edge
    a_pair.resize(n * n);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        a_pair[i * n + j] = a_pref * 0.529 / (std::pow(Z[i], a_exp) + std::pow(Z[j], a_exp));
  }
  std::vector<double> a_pair;
  double r_cut = 0;  // model cutoff: edges beyond it (Verlet skin) contribute nothing
  std::string name() const override { return "zbl"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void prepare(Engine& eng, const Graph&) override { r_cut = eng.r_max; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  // TM_ZBL_SKIP=0: evaluate every edge in full (the envelope makes edges beyond the covalent radii sum
  // exactly zero; skipping them first leaves the results bit-identical)
  const bool skip = env_on("TM_ZBL_SKIP");
  // energy of one edge and dV/dr
  inline void edge(int si, int ri, double r, double& V, double& dV) const {
    if (r >= r_cut || (skip && r >= radii[si] + radii[ri])) {
      V = dV = 0;
      return;
    }
    static constexpr double B[4] = {3.2, 0.9423, 0.4028, 0.2016};
    const double Zu = Z[si], Zv = Z[ri];
    const double a = skip ? a_pair[size_t(si) * Z.size() + ri]
                          : a_pref * 0.529 / (std::pow(Zu, a_exp) + std::pow(Zv, a_exp));
    double phi = 0, dphi = 0;
    for (int k = 0; k < 4; ++k) {
      const double t = c[k] * std::exp(-B[k] * r / a);
      phi += t;
      dphi += -B[k] / a * t;
    }
    const double rm = radii[si] + radii[ri];
    double env, denv;
    poly_cutoff(r, rm, p, env, denv);
    const double pre = 0.5 * 14.3996 * Zu * Zv;
    V = pre * phi / r * env;
    dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
  }
  // dV/dr of every edge, kept by the forward (the same evaluation the backward would repeat) so the backward is
  // a streaming pass (as EdgeSumOp::dv)
  std::vector<double> dvs;
  bool dv_ok = false, use_dv = false;
  int64_t dv_na = -1;  // the rows the forward evaluated (the backward must see the same)
  size_t workspace_bytes() const override { return (dvs.capacity() + avs.capacity()) * sizeof(double); }
  void release_workspace() override {
    std::vector<double>().swap(dvs);
    std::vector<double>().swap(avs);
    dv_ok = alch_fwd = false;
  }
  // Alchemical edge weights: each edge's pair energy times w_e; the forward keeps the unweighted energies
  // for dE/dw_e and folds w_e into the kept dV/dr.
  std::vector<double> avs;
  bool alch_fwd = false, alch_bwd = false;
  bool node_rows() const override { return true; }  // (an edge belongs to its receiver)
  void node_prepare(Engine& eng, const Graph& g, bool forward) override {
    if (!forward) {
      use_dv = dv_ok && dv_na == g.NA;
      if (alch_fwd && !use_dv)
        throw std::runtime_error("zbl: alchemical backward over other rows than the forward");
      alch_bwd = alch_fwd;
      dv_ok = alch_fwd = false;
      return;
    }
    dv_ok = true;
    dv_na = g.NA;
    alch_fwd = eng.alchemical();
    if (int64_t(dvs.size()) < g.E) dvs.resize(size_t(g.E));
    if (alch_fwd && int64_t(avs.size()) < g.E) avs.resize(size_t(g.E));
  }
  void forward(Engine& eng, const Graph& g) override {
    if (!tm_block.on()) node_prepare(eng, g, true);
    const NodeRows O = eng.data_rows(out, g);
    double* const dd = dvs.data();
    double* const av = avs.data();
    const double* const w = alch_fwd ? eng.alch_we.data() : nullptr;
    // nodes are sorted by species: the short-range pairs cluster in a few blocks
    TM_PARALLEL_FOR_DYN_GRAIN_IF(tm_dyn_grain(g.NA, 16), 10. * g.E)
    for (int64_t k = tm_block.first(); k < tm_block.last(g.NA); ++k) {
      const int64_t n = tm_block.node(k);
      double s = 0;
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        double V, dV;
        edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        if (w) {
          av[e] = V;
          V *= w[e];
          dV *= w[e];
        }
        dd[e] = dV;
        s += V;
      }
      *O.at(0, 1, k) = real(s);
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    if (!tm_block.on()) node_prepare(eng, g, false);
    const NodeRows GO = eng.grad_rows(out, g);
    real* const gr = eng.val(in[0]).grad.data();
    double* const ga = alch_bwd ? eng.alch_ge.data() : nullptr;
    const double* const dd = dvs.data();
    const double* const av = avs.data();
    TM_PARALLEL_FOR_DYN_GRAIN_IF(tm_dyn_grain(g.NA, 16), (use_dv ? 3. : 10.) * g.E)
    for (int64_t k = tm_block.first(); k < tm_block.last(g.NA); ++k) {
      const int64_t n = tm_block.node(k);
      const real go = *GO.at(0, 1, k);
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        double V, dV;
        if (use_dv) dV = dd[e];
        else edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        if (!skip || ga || dV != 0) gr[e] += real(go * dV);
        if (ga) ga[e] += double(go) * av[e];
      }
    }
  }
};

// ---------------------------------------------------------------- energy
struct EnergyOp : Op {
  double scale = 1, shift = 0;
  std::vector<double> e0;
  int64_t n_scaled;  // inputs [0, n_scaled) are scaled; the rest added as is
  // Several heads in one program: n_heads > 1, the inputs are each head's n_terms terms (n_scaled scaled,
  // then the unscaled ones) head after head, and last the head index of every atom; per-head scales, shifts and
  // e0 [n_heads][n_el]. Each atom takes its head's terms and offsets in the single-head order, so its energy has
  // the bits of that head's single-head program; the other heads' terms get zero gradient.
  int64_t n_heads = 1, n_terms = 0;
  std::vector<double> scales, shifts;
  EnergyOp(const Params& p) : e0(p.reals("e0")), n_scaled(p.i("n_scaled")) {
    if (p.has("n_heads")) {
      n_heads = p.i("n_heads");
      scales = p.reals("scales");
      shifts = p.reals("shifts");
    } else {
      scale = p.f("scale");
      shift = p.f("shift");
    }
  }
  std::string name() const override { return "energy"; }
  bool reads_edges(const Graph&) const override { return false; }
  bool may_overwrite(int q) const override {  // each input written once (width 1)
    return std::count(in.begin(), in.end(), in[size_t(q)]) == 1;
  }
  void bwd_reads(std::vector<int>& v) const override {  // backward reads no forward data but the heads
    if (n_heads > 1) v.push_back(in.back());
  }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
    if (n_heads > 1) {
      n_terms = (int64_t(in.size()) - 1) / n_heads;
      if (n_heads < 1 || n_terms * n_heads + 1 != int64_t(in.size()) || n_scaled > n_terms ||
          int64_t(scales.size()) != n_heads || int64_t(shifts.size()) != n_heads ||
          int64_t(e0.size()) % n_heads != 0)
        throw std::runtime_error("energy: inconsistent heads");
    }
  }
  // per atom: its head's terms, offsets and scale; same arithmetic as the single-head forward below
  void forward_heads(Engine& eng, const Graph& g) {
    real* o = eng.val(out).data.data();
    const int64_t NA = g.NA;
    auto& final = eng.final_node_energy;
    if (int64_t(final.size()) != g.N) final.resize(size_t(g.N));
    double* fin = final.data();
    std::vector<const real*> xs(in.size());
    for (size_t k = 0; k < in.size(); ++k) xs[k] = eng.val(in[k]).data.data();
    const real* hx = xs.back();
    const size_t ns = size_t(n_scaled), nt = size_t(n_terms);
    const int64_t n_el = int64_t(e0.size()) / n_heads;
    for (int64_t n = 0; n < NA; ++n) {
      const real hr = hx[n];
      const int64_t h = int64_t(hr);
      if (!(hr >= 0) || h >= n_heads || real(h) != hr)
        throw std::runtime_error("energy: head index out of range");
      const real* const* x = xs.data() + size_t(h) * nt;
      real acc = 0;
      for (size_t k = 0; k < ns; ++k) acc += x[k][n];
      double f = e0[size_t(h * n_el + g.species[n])] + scales[size_t(h)] * double(acc) + shifts[size_t(h)];
      for (size_t k = ns; k < nt; ++k) f += double(x[k][n]);
      fin[n] = f;
      o[n] = real(f);
    }
    for (int64_t n = NA; n < g.N; ++n) fin[n] = 0, o[n] = 0;
  }
  void backward_heads(Engine& eng, const Graph& g) {
    const real* go = eng.val(out).grad.data();
    const real* hx = eng.val(in.back()).data.data();
    for (size_t k = 0; k + 1 < in.size(); ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const int64_t h = int64_t(k) / n_terms;
      const real f = int64_t(k) % n_terms < n_scaled ? real(scales[size_t(h)]) : real(1);
      if (ovw(int(k)))
        for (int64_t n = 0; n < g.NA; ++n) v.grad[n] = int64_t(hx[n]) == h ? f * go[n] : real(0);
      else
        for (int64_t n = 0; n < g.NA; ++n)
          if (int64_t(hx[n]) == h) v.grad[n] += f * go[n];
    }
  }
  // One pass over the nodes (each node's sums in the order of the inputs, as the separate passes took them).
  // Kept serial: it is under 0.4% of a call, so a parallel region would cost more than it saves.
  void forward(Engine& eng, const Graph& g) override {
    if (n_heads > 1) return forward_heads(eng, g);
    real* o = eng.val(out).data.data();
    const int64_t NA = g.NA;  // skipped ghost rows (a domain's) carry no energy
    auto& final = eng.final_node_energy;
    if (int64_t(final.size()) != g.N) final.resize(size_t(g.N));
    double* fin = final.data();
    std::vector<const real*> xs(in.size());
    for (size_t k = 0; k < in.size(); ++k) xs[k] = eng.val(in[k]).data.data();  // scalar per node (width 1)
    const size_t ns = size_t(n_scaled), nk = in.size();
    auto node = [&](int64_t n) {
      real acc = 0;
      for (size_t k = 0; k < ns; ++k) acc += xs[k][n];
      double f = e0[g.species[n]] + scale * double(acc) + shift;
      for (size_t k = ns; k < nk; ++k) f += double(xs[k][n]);
      fin[n] = f;
      o[n] = real(f);
    };
    for (int64_t n = 0; n < NA; ++n) node(n);
    for (int64_t n = NA; n < g.N; ++n) fin[n] = 0, o[n] = 0;
  }
  void backward(Engine& eng, const Graph& g) override {
    if (n_heads > 1) return backward_heads(eng, g);
    const real* go = eng.val(out).grad.data();
    for (size_t k = 0; k < in.size(); ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const real f = int64_t(k) < n_scaled ? scale : real(1);
      if (ovw(int(k)))
        for (int64_t n = 0; n < g.NA; ++n) v.grad[n] = f * go[n];
      else
        for (int64_t n = 0; n < g.NA; ++n) v.grad[n] += f * go[n];
    }
  }
};

}  // namespace

std::unique_ptr<Op> make_basic_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<EmbedOp>(p);
#ifdef TM_CPU_F32
  if ((kind == "linear" || kind == "elem_linear") && p.has("accumulate_f64") && p.i("accumulate_f64"))
    return std::make_unique<PolarLinearOp>(p, kind == "elem_linear");
#endif
  if (kind == "linear") return std::make_unique<LinearOp>(p, false);
  if (kind == "elem_linear") return std::make_unique<LinearOp>(p, true);
  if (kind == "add") return std::make_unique<AddOp>();
  if (kind == "act") return std::make_unique<ActOp>(p);
  if (kind == "gate") return std::make_unique<GateOp>(p);
  if (kind == "nl_gate") return std::make_unique<NlGateOp>(p);
  if (kind == "edge_sum") return std::make_unique<EdgeSumOp>(p);
  if (kind == "node_div") return std::make_unique<NodeDivOp>(p);
  if (kind == "zbl") return std::make_unique<ZblOp>(p);
  if (kind == "energy") return std::make_unique<EnergyOp>(p);
  return nullptr;
}

std::unique_ptr<Op> make_op(const std::string& kind, std::vector<int> in, int out,
                            const Params& p) {
  std::unique_ptr<Op> op = make_basic_op(kind, p);
  if (!op) op = make_radial_op(kind, p);
  if (!op) op = make_conv_op(kind, p);
  if (!op) op = make_symcon_op(kind, p);
  if (!op) op = make_edge_mlp_op(kind, p);
  if (!op) op = make_polar_op(kind, p);
  if (!op) throw std::runtime_error("unknown op kind '" + kind + "'");
  op->in = std::move(in);
  op->out = out;
  return op;
}

TM_PREC_END

}  // namespace turbomace

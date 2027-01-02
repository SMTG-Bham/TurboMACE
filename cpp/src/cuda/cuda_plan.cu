// CUDA engine, planning: the lifetime-planned node arena with checkpointing and receiver tiling (plan,
// reorder_ops) and the tile size, keep, lazy-list and geometry choices (see cuda_engine_impl.cuh).

#include "cuda_engine_impl.cuh"

namespace turbomace {
using namespace TM_NS;

// Ops a tiled layer can run row by row (besides its leading conv)
static const std::set<std::string>& row_local_ops() {
  static const std::set<std::string> s = {"linear", "elem_linear", "add", "act", "gate", "nl_gate", "node_div",
                                          "symcon", "edge_sum", "zbl", "energy", "readout"};
  return s;
}

// the long-range (polar) ops: global sums over a system's atoms, never inside a tile
static const std::set<std::string>& long_range_ops() {
  static const std::set<std::string> s = {"fukui", "lr_feat", "lr_energy", "node_mlp", "dot_uvu", "scale_uvu",
                                          "field_tp", "lr_les"};
  return s;
}

// Rows in a block of receivers for an untiled call of N nodes, 0: no blocks
int64_t CudaEngineImpl::block_size(int64_t N) const {
#if defined(__HIPCC__)
  (void)N;
  return 0;  // (not measured)
#else
  const char* v = std::getenv("TM_CONV_BLOCKS");  // (read per call: the tests set it)
  int64_t n = 0;
  if (v && *v) n = std::min<int64_t>(std::atoll(v), N);
  else if (block_short) n = std::min<int64_t>(N / 4096, 8);
  else n = std::min<int64_t>(N / 65536, 8);
  if (n < 2) return 0;
  const int64_t rows = (N + n - 1) / n;
  return std::min(N, v && *v ? rows : (rows + 127) / 128 * 128);  // (whole tiles of the 128-row kernels)
#endif
}

// The harmonics of the edges: in memory for one block of receivers at a time (sph_rows), or for the whole graph
int64_t CudaEngineImpl::sph_slots(int64_t rows, int64_t N, int64_t Ne) const {
  if (!rows) return Ne;
  int64_t most = 0;
  for (int64_t n = 0; n < N; n += rows)
    most = std::max(most, row_ptr_h[size_t(std::min(N, n + rows))] - row_ptr_h[size_t(n)]);
  return most;
}
int64_t CudaEngineImpl::sph_need(int64_t N, int64_t Ne, bool grads) const {
  return (sph_slots(sph_dry, N, Ne) + (grads ? Ne : 0)) * values[size_t(Y_id)].cols * int64_t(sizeof(fp));
}

// Whether an untiled call whose memory `need` estimates fits in `avail` bytes, with more blocks of receivers if it does
// not fit otherwise, then also with the harmonics of one block at a time (both cost far less than tiles or a second
// forward pass)
bool CudaEngineImpl::blocks_fit(const std::function<int64_t()>& need, double avail, int& way) {
  const int last = way;
  for (way = 0; way < 3; ++way) {
    block_short = way > 0;  // (also for a second forward pass, whose last layer can take blocks)
    sph_short = way > 1;
    const double most = (way == last ? 1.05 : 1.0) * avail, n = double(need());
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "untiled%s: needs %.3f GiB of %.3f GiB\n",
              way == 2 ? ", with the harmonics in blocks" : way ? ", in blocks" : "", n / 1073741824.0, most / 1073741824.0);
    if (n <= most) return true;
  }
  way = -1;
  return false;
}

int64_t CudaEngineImpl::edges_missing(int64_t Ne) const {
  const int64_t room = Ne + Ne / 32;  // (DeviceBuffer's for growth)
  return (g.receiver.p ? 0 : 4 * room) + (g.counts_only ? 5 * room : 0);  // (senders, and image shifts in a byte)
}

// A domain that takes no tiles runs its owned rows as one (skip_ghosts in compute), from edges made once if its graph
// holds only their counts. Tiles are faster than that one with the host offload or with sender lists made in each pass.
bool CudaEngineImpl::domain_fits(int64_t N, int64_t Ne, bool grads, double avail) {
  const int64_t rows = tile_cover();
  if (!halo.on || !grads || lr || rows >= N) return true;
  const uint32_t keep0 = tile_keep;
  tile_keep = 0;
  const double need = double(tiled_need(N, Ne, grads, rows)) + double(edges_missing(Ne));
  const bool fits = need <= avail && !choose_lazy(N, Ne, grads, rows, true);
  tile_keep = keep0;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tiles: a domain's %lld rows at once need %.2f GiB of %.2f GiB -> %s\n", (long long)rows,
            need / 1073741824.0, avail / 1073741824.0, fits ? "one tile" : "tiles");
  return fits;
}

// The schedule is a list of events: geometry, forward of every op, the start of the backward pass (the
// energy gradient is seeded), then for each op in reverse an optional replay block (checkpointing)
// followed by its backward. Times are positions in that list. Intervals are inclusive, so an op's inputs
// and outputs never share memory and a buffer read and a buffer written in the same step differ.
//
// Checkpointing: ops are split into segments at each conv (one per interaction layer). For every segment
// except the first (before any conv) and the last, the values the segment's own backward reads, and the
// ops of the segment that produce them, are recomputed just before the segment's backward instead of
// being kept from the forward pass. A replayed value has a forward buffer and a replay buffer; reads
// after the replay use the latter. Which segments are chosen only affects memory: replayed ops are pure
// functions of values that are kept alive for them, so results are unchanged.
int64_t CudaEngineImpl::plan(int64_t N, bool grads, int64_t tr, bool dry) {
  tr = tr > 0 && tr < N ? tr : 0;
  // Tiled arenas and offload caches depend on the degree distribution. Two unversioned
  // calls can differ even when N and Ne match. The untiled static plan uses the caller key.
  const int64_t topology = tr > 0 ? graph_epoch : version;
  static const bool enabled = [] {  // TM_PLAN=0: every value in its own buffer (A/B and debugging)
    return env_on("TM_PLAN");
  }();
  // The densities' node_div reads its output y in its backward. When the contraction reading y does that backward, y
  // ends there instead of staying beside the gradient of the convolution's wider output (TM_PLAN_DIV=0: it stays).
  static const bool div_on = env_on("TM_PLAN_DIV");
  int64_t div_taken = 0;
  for (size_t i = 0; i < ops.size(); ++i)
    if (NodeDivFold* f = ops[i]->div_fold()) f->y_kept = true;
  if (div_on && enabled && grads && !tr && !checkpoint)
    for (size_t i = 0; i < ops.size(); ++i)
      if (NodeDivFold* f = ops[i]->takes_div(*this)) {
        f->y_kept = false;
        div_taken |= int64_t(1) << (i % 63);
      }
  // Blocks of receivers
  int64_t rb = enabled && !tr && !lr ? block_size(N) : 0;
  if (rb >= N) rb = 0;
  // Graphs too small for that, with core rows: the last layer alone, in one block of them
  const bool core_block = core_on && !rb && enabled && !tr && !lr && N > 4096;
  if (core_block) rb = g.n_active;
  // The ops' workspaces (COp::arena_work; TM_PLAN_WORK=0: each op has its own buffer). The dry runs of the tile choice
  // do not count them, as they are placed only beside the node values that an untiled plan has anyway.
  static const bool work_on = env_on("TM_PLAN_WORK");
  struct Work {
    COp* op;
    const COp* last;
    int64_t n;
  };
  std::vector<Work> works, block_works;  // block_works: with one block's rows, in the plan like any value
  int64_t work_taken = 0;
  if (work_on && enabled && !tr && !checkpoint)
    for (auto& op : ops) {
      const COp* last = op.get();
      int64_t n = op->arena_work(*this, N, last);
      const bool block = n && rb && !core_block && N > 4096 && last != op.get() && op->basis_in_blocks();
      if (block) n = n / N * rb;
      n = (n + 63) / 64 * 64;
      if (block) block_works.push_back({op.get(), last, n});
      else if (n && !dry) works.push_back({op.get(), last, n});
      if (block || !dry) work_taken += n;
    }
  auto unused = [&](int k) {  // (the linear makes the products of a convolution with a block's workspace: no output)
    return std::any_of(block_works.begin(), block_works.end(), [&](const Work& w) { return w.op->out == k; });
  };
  // and a convolution on features with l > 0 with the linear right after it, the one reader of its output
  std::vector<std::pair<int, int>> blocked;  // (convolution, linear)
  auto find_blocked = [&] {
    for (int i = 0; rb && i + 1 < int(ops.size()); ++i) {
      COp &cv = *ops[size_t(i)], &ln = *ops[size_t(i + 1)];
      const int v = cv.out;
      if (cv.tag != "conv" || v < 0 || ln.in.empty() || ln.in[0] != v || !ln.takes_rows()) continue;
      if (core_block && std::any_of(ops.begin() + i + 1, ops.end(), [](const auto& op) { return op->tag == "conv"; })) continue;
      int uses = 0;
      for (const auto& op : ops) {
        uses += int(std::count(op->in.begin(), op->in.end(), v));
        if (op->bwd_grad_extra() == v) ++uses;
      }
      for (const auto* l : {&out_values, &grad_out_values}) uses += int(std::count(l->begin(), l->end(), v));
      const bool replayed = checkpoint && std::any_of(ops.begin() + i + 1, ops.end(), [](const auto& op) {
        return op->tag == "conv";  // (only the last layer is not)
      });
      if (uses == 1 && !replayed && cv.blocks_ok(*this, grads)) blocked.push_back({i, i + 1});
    }
  };
  find_blocked();
  // and, in such blocks, the whole last layer, where its backward can follow its forward block by block: a pair of
  // `blocked`, then ops that read rows, not edges, and make values that no other op reads (TM_LAST_BLOCKS)
  auto find_last = [&]() -> int {
    const int n = int(ops.size());
    if (blocked.empty() || !grads || N <= 4096 || tr || checkpoint || lr || halo.on || alch || repeated_weights ||
        stage_hook || !out_values.empty() || !grad_out_values.empty() || !env_on("TM_LAST_BLOCKS") ||
        row_ptr_h.size() != size_t(N + 1) || !values[size_t(E_id)].needs_grad)
      return -1;
    const auto [a, b] = blocked.back();
    bool made = false;
    for (int i = a + 1; i < n; ++i) {
      const COp& op = *ops[size_t(i)];
      if (!row_local_ops().count(op.tag) || op.out < 0) return -1;
      for (int v : op.in) {
        const DValue& d = values[size_t(v)];
        if (d.kind == Kind::Edge || d.provider) return -1;
        for (const auto& c : ops)
          if (c->tag == "conv" && c->in[0] == v) return -1;
      }
      for (int j = 0; j < a; ++j)
        if (std::count(ops[size_t(j)]->in.begin(), ops[size_t(j)]->in.end(), op.out)) return -1;
      made = made || op.out == E_id;
    }
    return made && ops[size_t(a)]->blocks_apart(*this) ? a : -1;
  };
  int last_first = find_last();
  int64_t blocked_rows = blocked.empty() && block_works.empty() ? 0 : rb;
  // The harmonics in those blocks too, where nothing but convolutions in blocks reads them
  auto find_sph = [&]() -> int64_t {
#if defined(__HIPCC__)
    return 0;
#else
    const int mode = int(env_int("TM_SPH_BLOCKS", -1));  // (read per call: the tests set it)
    if (!mode || (mode < 0 && !sph_short) || sph_whole || !blocked_rows || tr || checkpoint || stage_hook || alch ||
        lr || halo.on || row_ptr_h.size() != size_t(N + 1) || row_ptr_h[size_t(N)] != this->g.E)
      return 0;
    for (const auto* l : {&out_values, &grad_out_values})
      if (std::find(l->begin(), l->end(), Y_id) != l->end()) return 0;
    for (int i = 0; i < int(ops.size()); ++i) {
      const COp& op = *ops[size_t(i)];
      if (std::find(op.in.begin(), op.in.end(), Y_id) == op.in.end()) continue;
      const bool in_blocks =
          std::any_of(blocked.begin(), blocked.end(), [&](const auto& b) { return b.first == i; }) ||
          std::any_of(block_works.begin(), block_works.end(), [&](const Work& w) { return w.op == &op; });
      if (op.tag != "conv" || op.in[1] != Y_id || !in_blocks) return 0;
    }
    return blocked_rows;
#endif
  };
  if (!dry && plan_key[0] == N && plan_key[1] == int64_t(checkpoint) && plan_key[2] == int64_t(grads) &&
      plan_key[3] == tr && plan_key[4] == int64_t(tile_keep) && plan_key[5] == topology &&
      plan_key[6] == int64_t(h_offload) && plan_key[7] == int64_t(hk_plan) && plan_key[8] == div_taken &&
      plan_key[9] == work_taken && plan_key[10] == blocked_rows && sph_rows == find_sph() &&
      (last_rows > 0) == (last_first >= 0))
    return arena_used;
  reorder_ops(tr > 0 && enabled);
  if (rb) {  // (the last plan may have left a tiled order)
    blocked.clear();
    find_blocked();
    last_first = find_last();
    blocked_rows = blocked.empty() && block_works.empty() ? 0 : rb;
  }
  sph_dry = find_sph();
  last_dry = last_first >= 0;
  if (!dry && sph_rows != sph_dry) {
    sph_rows = sph_dry;
    stale_graph();  // (a captured graph has the other launches)
  }
  if (!dry) {
    for (auto& op : ops) {
      op->block_with = nullptr;
      op->block_rows = op->work_rows = 0;
      op->block_last = false;
    }
    for (const Work& w : block_works) w.op->work_rows = rb;
    for (const auto& [i, j] : blocked) {
      ops[size_t(i)]->block_with = ops[size_t(j)].get();
      ops[size_t(j)]->block_with = ops[size_t(i)].get();
      ops[size_t(i)]->block_rows = ops[size_t(j)]->block_rows = rb;
      ops[size_t(i)]->block_last = ops[size_t(j)]->block_last = i == last_first;
    }
    blocks_planned = blocked_rows ? core_block ? 1 : (N + rb - 1) / rb : 0;
    if (plan_key[10] != blocked_rows || plan_key[9] != work_taken || (last_rows > 0) != (last_first >= 0))
      stale_graph();  // (a captured graph has the other launches)
    last_rows = last_first >= 0 ? rb : 0;
    last = {};
    last_mem = nullptr;
  }
  const int64_t seg_rows = tr ? tr : last_first >= 0 ? rb : 0;  // of a tile, or of a block of the last layer
  if (!dry)
    for (auto& op : ops) {
      op->work_fwd = op->work_bwd = nullptr;
      op->work_n = 0;
    }
  const int n_ops = int(ops.size()), n_val = int(values.size());
  auto planned = [&](int k) {
    const DValue& v = values[size_t(k)];
    return enabled && v.kind != Kind::Edge && !v.provider && v.width() > 0;
  };
  std::vector<int> producer(static_cast<size_t>(n_val), -1);
  for (int i = 0; i < n_ops; ++i)
    if (ops[size_t(i)]->out >= 0) producer[size_t(ops[size_t(i)]->out)] = i;
  std::vector<char> runs(static_cast<size_t>(n_ops), 0);
  std::vector<std::vector<int>> reads(static_cast<size_t>(n_ops));
  for (int i = 0; i < n_ops; ++i) {
    for (int k : ops[size_t(i)]->in) runs[size_t(i)] = runs[size_t(i)] || values[size_t(k)].needs_grad;
    runs[size_t(i)] = runs[size_t(i)] && grads;
    if (runs[size_t(i)]) ops[size_t(i)]->bwd_reads(reads[size_t(i)]);
  }

  // segments: a new one starts at every conv (one per interaction layer)
  std::vector<int> seg(static_cast<size_t>(n_ops), 0);
  for (int i = 0, s = 0; i < n_ops; ++i) {
    if (ops[size_t(i)]->tag == "conv") ++s;
    seg[size_t(i)] = s;
  }
  const int last_seg = n_ops ? seg[size_t(n_ops - 1)] : 0;

  // tiled segments: a conv followed only by row-local ops, the conv input not read row by row
  tsegs.clear();
  tseg_first.assign(size_t(n_ops), -1);
  tseg_last.assign(size_t(n_ops), -1);
  std::vector<int> tseg_of(static_cast<size_t>(n_ops), -1);
  std::vector<char> conv_input(static_cast<size_t>(n_val), 0);
  for (int i = 0; i < n_ops; ++i)
    if (ops[size_t(i)]->tag == "conv") conv_input[size_t(ops[size_t(i)]->in[0])] = 1;
  if (seg_rows && enabled)
    for (int k = tr ? 1 : last_seg; k <= last_seg; ++k) {
      int a = -1, b = -1;
      for (int i = 0; i < n_ops; ++i)
        if (seg[size_t(i)] == k) {
          if (a < 0) a = i;
          b = i;
        }
      bool ok = a >= 0 && ops[size_t(a)]->tag == "conv";
      // a polar model: the layer's conv and the row-local ops before its first long-range op are tiled; the
      // long-range stage and what follows it run whole after the tiles (other models: the segment as a whole)
      if (ok && lr)
        for (int i = a + 1; i <= b; ++i)
          if (long_range_ops().count(ops[size_t(i)]->tag)) {
            b = i - 1;
            break;
          }
      for (int i = a + 1; ok && i <= b; ++i) {
        ok = row_local_ops().count(ops[size_t(i)]->tag) > 0;
        for (int v : ops[size_t(i)]->in) ok = ok && !conv_input[size_t(v)];
      }
      if (!ok) continue;
      TSeg ts;
      ts.first = a;
      ts.last = b;
      ts.d_off.assign(size_t(n_val), -1);
      ts.g_off.assign(size_t(n_val), -1);
      std::set<int> touched;
      for (int i = a; i <= b; ++i) {
        if (ops[size_t(i)]->out >= 0) touched.insert(ops[size_t(i)]->out);
        if (i > a)
          for (int v : ops[size_t(i)]->in) touched.insert(v);
      }
      for (int v : touched) {
        if (!planned(v) || producer[size_t(v)] < 0) continue;
        const int p = producer[size_t(v)];
        bool local = p >= a && p <= b && !conv_input[size_t(v)] &&
                     std::find(out_values.begin(), out_values.end(), v) == out_values.end();
        for (int i = 0; i < n_ops && local; ++i)
          for (int u : ops[size_t(i)]->in) local = local && (u != v || (i >= a && i <= b));
        (local ? ts.local : ts.proxied).push_back(v);
      }
#if !defined(__HIPCC__)  // (not measured)
      ts.once = grads && b == n_ops - 1 && E_id < n_val && values[size_t(E_id)].needs_grad &&
                (!tr || (!domain_tile(tr) && env_on("TM_TILE_LAST")));
      for (int i = a; i <= b && ts.once; ++i)  // (every result is the layer's own, and dE/dE_node is seeded per tile)
        if (const int v = ops[size_t(i)]->out; v >= 0 && planned(v))
          ts.once = std::find(ts.local.begin(), ts.local.end(), v) != ts.local.end();
      ts.once = ts.once && std::find(ts.local.begin(), ts.local.end(), E_id) != ts.local.end();
      if (!tr && !ts.once)
        throw std::logic_error("plan: the last layer cannot run in blocks; set TM_LAST_BLOCKS=0 and report this");
#endif
      tseg_first[size_t(a)] = tseg_last[size_t(b)] = int(tsegs.size());
      for (int i = a; i <= b; ++i) tseg_of[size_t(i)] = int(tsegs.size());
      tsegs.push_back(std::move(ts));
    }
  // A partially tiled program (for example, attention with edge_mlp between convolutions) can still
  // request a full-graph radial view. Record that per provider before estimating this candidate plan.
  for (DValue& v : values)
    if (auto* r = static_cast<CudaRadial*>(v.provider)) r->view_full = false;
  for (int i = 0; i < n_ops; ++i)
    if (tseg_of[size_t(i)] < 0 || !tr)
      for (int v : ops[size_t(i)]->in)
        if (auto* r = static_cast<CudaRadial*>(values[size_t(v)].provider)) r->view_full = true;
  auto is_local = [&](int i, int v) {  // value v is tile-local in the tiled segment of op i
    const int t = tseg_of[size_t(i)];
    if (t < 0) return false;
    const auto& L = tsegs[size_t(t)].local;
    return std::find(L.begin(), L.end(), v) != L.end();
  };
  std::vector<char> local_any(static_cast<size_t>(n_val), 0);
  for (const TSeg& ts : tsegs)
    for (int v : ts.local) local_any[size_t(v)] = 1;
  int64_t hk_total = 0;  // host keep: widths of the host-kept values summed over the layers

  for (TSeg& ts : tsegs) {  // per tile: replayed (or kept) values, rows copied in and out
    std::vector<char> rep(static_cast<size_t>(n_ops), 0);
    std::vector<int> stack;
    ts.keep.clear();
    const bool keep_all = (tile_keep >> (&ts - tsegs.data())) & 1u;
    // (automatic only: a layer that the tiles soon compute again does not go through host memory)
    ts.again = grads && !ts.once && !keep_all && hk_mode < 0 && hk_frac < 0 && hk_budget_mb < 0 &&
               ops[size_t(ts.first)]->tile_basis(*this, tr);
    if (ts.once) std::fill(rep.begin() + ts.first, rep.begin() + ts.last + 1, char(1));
    for (int i = ts.first; i <= ts.last && !ts.once; ++i)
      if (runs[size_t(i)])
        for (int v : reads[size_t(i)])
          if (is_local(i, v)) {
            // replaying: narrow values (a readout's hidden layer, edge sums) are kept anyway, so their producer
            // chains are not replayed and do not hold graph-sized inputs (a skip connection) alive
            if (!keep_all && values[size_t(v)].width() > narrow_keep) stack.push_back(producer[size_t(v)]);
            else if (std::find(ts.keep.begin(), ts.keep.end(), v) == ts.keep.end()) ts.keep.push_back(v);
          }
    ts.hkeep.clear();
    ts.hk_skip.clear();
    ts.hk_off.clear();
    ts.hk_w = 0;
    ts.hk_cost = 0.0;
    const std::vector<int> stack0 = stack;
    auto close = [&](std::vector<char>& mark, std::vector<int> st, const std::vector<int>& stop) {
      while (!st.empty()) {
        const int j = st.back();
        st.pop_back();
        if (mark[size_t(j)]) continue;
        mark[size_t(j)] = 1;
        for (int v : ops[size_t(j)]->in)
          if (is_local(j, v) && std::find(stop.begin(), stop.end(), v) == stop.end()) st.push_back(producer[size_t(v)]);
      }
    };
    close(rep, stack, {});
    // host keep (W2): a replaying layer whose replay includes its conv keeps the outputs of the replayed ops that
    // read the conv output (the linear after it) in host memory; tiles with a copy then skip the conv chain
    if (hk_plan && grads && !ts.once && !ts.again && rep[size_t(ts.first)] && ops[size_t(ts.first)]->out >= 0) {
      const int co = ops[size_t(ts.first)]->out;
      for (int i = ts.first + 1; i <= ts.last; ++i) {
        const COp& op = *ops[size_t(i)];
        if (!rep[size_t(i)] || op.out < 0 || !is_local(i, op.out)) continue;
        if (std::find(op.in.begin(), op.in.end(), co) == op.in.end()) continue;
        if (values[size_t(op.out)].width() > values[size_t(co)].width()) continue;
        ts.hkeep.push_back(op.out);
      }
      if (!ts.hkeep.empty()) {
        std::vector<char> rep2(static_cast<size_t>(n_ops), 0);
        std::vector<int> st2;
        for (int j : stack0)  // a host-kept value read by a backward needs no producer
          if (std::find(ts.hkeep.begin(), ts.hkeep.end(), ops[size_t(j)]->out) == ts.hkeep.end()) st2.push_back(j);
        close(rep2, st2, ts.hkeep);
        for (int i = ts.first; i <= ts.last; ++i)
          if (rep[size_t(i)] && !rep2[size_t(i)]) ts.hk_skip.push_back(i);
        if (ts.hk_skip.empty()) {
          ts.hkeep.clear();
        } else {
          // replay saved per kept byte, to rank the layers when the budget holds only some (hk_select): the widths of
          // the skipped ops (a layer whose conv is wider and whose linear reads more costs more to replay)
          for (int j : ts.hk_skip) {
            const COp& sk = *ops[size_t(j)];
            ts.hk_cost += double(sk.out >= 0 ? values[size_t(sk.out)].width() : 0) +
                          double(sk.in.empty() ? 0 : values[size_t(sk.in[0])].width());
          }
          for (int v : ts.hkeep) {
            ts.keep.push_back(v);
            ts.hk_off.push_back(ts.hk_w);  // (width prefix within the layer: a copied row holds every value of it)
            ts.hk_w += values[size_t(v)].width();
            hk_total += values[size_t(v)].width();
          }
        }
      }
    }
    std::set<int> bg, gp;
    for (int i = ts.first; i <= ts.last; ++i) {
      const COp& op = *ops[size_t(i)];
      if (rep[size_t(i)]) {
        ts.replay.push_back(i);
        for (int v : op.in)
          if (i != ts.first || v != op.in[0]) bg.insert(v);
      }
      if (runs[size_t(i)]) {
        for (int v : reads[size_t(i)])
          if (i != ts.first || v != op.in[0]) bg.insert(v);
        if (op.out >= 0) gp.insert(op.out);
        for (int v : op.in)
          if (values[size_t(v)].needs_grad && (i != ts.first || v != op.in[0])) gp.insert(v);
      }
    }
    for (int v : ts.proxied) {
      const int p = producer[size_t(v)];
      if (p >= ts.first && p <= ts.last) ts.fwd_scatter.push_back(v);
      else ts.fwd_gather.push_back(v);
      if (bg.count(v)) ts.bwd_gather.push_back(v);
      if (gp.count(v)) ts.gprox.push_back(v);
    }
    if (std::find(ts.local.begin(), ts.local.end(), E_id) != ts.local.end()) ts.seed_energy = grads;
    if (env_flag("TM_DEBUG") && !dry) {
      fprintf(stderr, "tile seg %d-%d:", ts.first, ts.last);
      for (int v : ts.local)
        fprintf(stderr, " %s%d(%s,%lld)", std::find(ts.keep.begin(), ts.keep.end(), v) != ts.keep.end() ? "*" : "", v,
                ops[size_t(producer[size_t(v)])]->tag.c_str(), (long long)values[size_t(v)].width());
      fprintf(stderr, " | replay");
      for (int j : ts.replay) fprintf(stderr, " %s", ops[size_t(j)]->tag.c_str());
      if (ts.once) fprintf(stderr, " (once)");
      if (ts.again) fprintf(stderr, " (again)");
      if (!ts.hkeep.empty()) {
        fprintf(stderr, " | host keep");
        for (int v : ts.hkeep) fprintf(stderr, " %d", v);
        fprintf(stderr, " skipping");
        for (int j : ts.hk_skip) fprintf(stderr, " %s", ops[size_t(j)]->tag.c_str());
      }
      fprintf(stderr, "\n");
    }
  }
  if (dry) {
    hk_need_dry = N * hk_total;  // every tile copied
  } else {
    hk_rows = tr;
    hk_select();  // the copied tiles and hk_need
  }

  // checkpoint replay for the middle segments that are not tiled
  replay_before.assign(size_t(n_ops), {});
  std::vector<char> replayed(static_cast<size_t>(n_ops), 0);
  if (checkpoint && grads && enabled)
    for (int k = 1; k < last_seg; ++k) {
      int top = -1;
      bool tiled = false;
      std::vector<int> stack;
      for (int i = 0; i < n_ops; ++i)
        if (seg[size_t(i)] == k) {
          top = i;
          tiled = tiled || tseg_of[size_t(i)] >= 0;
          for (int v : reads[size_t(i)])
            if (planned(v) && producer[size_t(v)] >= 0 && seg[size_t(producer[size_t(v)])] == k)
              stack.push_back(producer[size_t(v)]);
        }
      if (tiled) continue;
      while (!stack.empty()) {  // producers inside the segment of everything a replayed op reads
        const int j = stack.back();
        stack.pop_back();
        if (replayed[size_t(j)]) continue;
        replayed[size_t(j)] = 1;
        for (int v : ops[size_t(j)]->in)
          if (producer[size_t(v)] >= 0 && seg[size_t(producer[size_t(v)])] == k) stack.push_back(producer[size_t(v)]);
      }
      for (int j = 0; j < n_ops; ++j)
        if (replayed[size_t(j)] && seg[size_t(j)] == k) replay_before[size_t(top)].push_back(j);
    }

  // Host offload (cuda_offload.cu): a tiled layer's conv input whose data nothing but that conv reads after the
  // forward pass (no other op's backward, no checkpoint replay, no other layer's tile replay) can go to pinned
  // host memory after its last forward reader instead of staying on the device (or being recomputed, below). Not the
  // first layer's on its fast path, which takes one row per element in the forward pass and reads none later.
  const bool h_on = h_offload && grads && enabled && tr;  // (with a halo too: the copy waits for the ghost rows)
  auto h_candidate = [&](size_t ti) {
    const TSeg& ts = tsegs[ti];
    const int v = ops[size_t(ts.first)]->in[0];
    const int p = producer[size_t(v)];
    if (!h_on || !planned(v) || p < 0 || local_any[size_t(v)] || replayed[size_t(p)] || !runs[size_t(ts.first)] ||
        ops[size_t(ts.first)]->tile_basis(*this, tr))
      return -1;
    for (int i = 0; i < n_ops; ++i) {
      const auto& rd = reads[size_t(i)];
      const auto& in = ops[size_t(i)]->in;
      if (runs[size_t(i)] && i != ts.first && std::find(rd.begin(), rd.end(), v) != rd.end()) return -1;
      if (replayed[size_t(i)] && std::find(in.begin(), in.end(), v) != in.end()) return -1;
    }
    for (const TSeg& o : tsegs)
      for (int j : o.replay)
        for (int u : ops[size_t(j)]->in)
          if (u == v && j != ts.first) return -1;
    return v;
  };

  // A replaying tiled layer's graph-sized inputs that the ops before the first conv make from graph inputs
  // alone (the species embedding and its projection) are recomputed just before the layer's backward instead
  // of being held through the later layers. Pure, cheap ops; same values. With the host offload the conv
  // input is offloaded instead, so neither it nor the embedding it is made from is graph-sized in the backward.
  if (grads && enabled && recompute_inputs)
    for (size_t ti = 0; ti < tsegs.size(); ++ti) {
      const TSeg& ts = tsegs[ti];
      if (((tile_keep >> ti) & 1u) || ts.once) continue;  // (once: no layer runs in between)
      std::set<int> want(ts.bwd_gather.begin(), ts.bwd_gather.end());
      if (const int in0 = ops[size_t(ts.first)]->in[0]; h_candidate(ti) != in0) want.insert(in0);
      std::set<int> chain;
      for (int v : want) {
        const int p = producer[size_t(v)];
        if (p < 0 || seg[size_t(p)] != 0 || !planned(v)) continue;
        std::set<int> c;
        std::vector<int> st{p};
        bool ok = true;
        while (!st.empty() && ok) {
          const int j = st.back();
          st.pop_back();
          if (!c.insert(j).second) continue;
          for (int u : ops[size_t(j)]->in) {
            const int q = producer[size_t(u)];
            if (q < 0) continue;  // a graph input
            if (seg[size_t(q)] != 0 || !planned(u)) ok = false;
            else st.push_back(q);
          }
        }
        if (ok) chain.insert(c.begin(), c.end());
      }
      for (int j : chain)
        if (!replayed[size_t(j)]) {
          replayed[size_t(j)] = 1;
          replay_before[size_t(ts.last)].push_back(j);  // program order (std::set)
        }
    }

  // event times
  std::vector<int> t_fwd(static_cast<size_t>(n_ops)), t_bwd(static_cast<size_t>(n_ops), -1),
      t_rep(static_cast<size_t>(n_ops), -1);
  int t = 1;  // 0: geometry
  for (int i = 0; i < n_ops; ++i) t_fwd[size_t(i)] = t++;
  const int T0 = t++;
  for (int i = n_ops - 1; i >= 0; --i) {
    for (int j : replay_before[size_t(i)]) t_rep[size_t(j)] = t++;
    if (runs[size_t(i)]) t_bwd[size_t(i)] = t++;
  }
  // a tiled segment runs all its ops for every tile: its forward and backward are one span each
  std::vector<int> f_lo(static_cast<size_t>(n_ops)), f_hi(static_cast<size_t>(n_ops)), b_lo(static_cast<size_t>(n_ops)),
      b_hi(static_cast<size_t>(n_ops));
  for (int i = 0; i < n_ops; ++i) {
    f_lo[size_t(i)] = f_hi[size_t(i)] = t_fwd[size_t(i)];
    b_lo[size_t(i)] = b_hi[size_t(i)] = t_bwd[size_t(i)];
  }
  for (TSeg& ts : tsegs) {
    int blo = INT32_MAX, bhi = -1;
    for (int i = ts.first; i <= ts.last; ++i)
      if (t_bwd[size_t(i)] >= 0) {
        blo = std::min(blo, t_bwd[size_t(i)]);
        bhi = std::max(bhi, t_bwd[size_t(i)]);
      }
    for (int i = ts.first; i <= ts.last; ++i) {
      f_lo[size_t(i)] = t_fwd[size_t(ts.first)];
      f_hi[size_t(i)] = t_fwd[size_t(ts.last)];
      b_lo[size_t(i)] = bhi >= 0 ? blo : -1;
      b_hi[size_t(i)] = bhi;
    }
  }

  // the two ops of a pair run together, block by block, and the value between them has one block's rows
  std::vector<char> block_value(static_cast<size_t>(n_val), 0);
  for (const auto& [i, j] : blocked) {
    f_lo[size_t(j)] = f_lo[size_t(i)];
    f_hi[size_t(i)] = f_hi[size_t(j)];
    if (b_lo[size_t(j)] >= 0 && b_hi[size_t(i)] >= 0) {
      b_lo[size_t(i)] = b_lo[size_t(j)];
      b_hi[size_t(j)] = b_hi[size_t(i)];
    }
    if (i == last_first) continue;  // (a segment of its own: every value has a block's rows)
    block_value[size_t(ops[size_t(i)]->out)] = 1;
  }
  auto rows_of = [&](int k) { return block_value[size_t(k)] ? rb : N; };

  // The offloaded inputs (h_candidate, now also not recomputed): their device buffer ends after their last forward
  // reader; the layer's backward reads the tile's sender rows from a device cache that lives only during that block.
  h_list.clear();
  h_seg.assign(tsegs.size(), -1);
  h_host_need = h_aux_need = h_cap = 0;
  std::vector<int> h_conv(static_cast<size_t>(n_ops), -1);  // conv op -> its offloaded input
  if (h_on)
    for (size_t ti = 0; ti < tsegs.size(); ++ti) {
      const TSeg& ts = tsegs[ti];
      const int v = h_candidate(ti);
      if (v < 0 || b_lo[size_t(ts.first)] < 0) continue;
      const int p = producer[size_t(v)];
      int after = -1;
      for (int i = 0; i < n_ops; ++i) {
        const auto& in = ops[size_t(i)]->in;
        if (std::find(in.begin(), in.end(), v) != in.end())
          after = std::max(after, tseg_of[size_t(i)] >= 0 ? tsegs[size_t(tseg_of[size_t(i)])].last : i);
      }
      if (after < 0) continue;
      HOff h;
      h.v = v;
      h.seg = int(ti);
      h.from = tseg_of[size_t(p)] >= 0 ? tsegs[size_t(tseg_of[size_t(p)])].last : p;
      h.after = after;
      if (halo.on) {  // ghost rows from the layer's forward exchange: copy after it (h_store_value)
        const auto hv = halo_values(ts.first);
        h.late = std::find(hv.begin(), hv.end(), v) != hv.end();
      }
      // The previous layer already produces this input in receiver tiles.
      // When only this convolution consumes it, the same sender cache can serve
      // the forward and backward. Exclude any other reads, including output taps.
      const int prev = tseg_of[size_t(p)];
      if (env_flag("TM_H_STREAM_FWD") && !halo.on && !lr && prev >= 0 && prev < int(ti) &&
          !checkpoint && out_values.empty() && grad_out_values.empty() &&
          values[size_t(v)].kind == Kind::NodeFeat) {
        const auto& src = tsegs[size_t(prev)];
        int users = 0;
        for (const auto& op : ops) users += int(std::count(op->in.begin(), op->in.end(), v));
        h.direct = users == 1 &&
            std::find(src.fwd_scatter.begin(), src.fwd_scatter.end(), v) != src.fwd_scatter.end() &&
            std::find(src.bwd_gather.begin(), src.bwd_gather.end(), v) == src.bwd_gather.end();
      }
      h.host_off = h_host_need / int64_t(sizeof(fp));
      h_host_need += (N * values[size_t(v)].width() + 63) / 64 * 64 * int64_t(sizeof(fp));
      h_seg[ti] = int(h_list.size());
      h_conv[size_t(ts.first)] = v;
      h_list.push_back(h);
    }
  if (!h_list.empty()) {
    // rows of earlier tiles stay cached (first in, first out) for the later tiles that share them: tiles of
    // contiguous receivers sweep the structure, so the cache holds four tiles' senders, and at least twice those of
    // a 32k-row tile (about the rows within reach of the sweep front; small tiles revisit rows only a plane later)
    const int64_t big = int64_t(1) << 15, ns = h_senders(tr);
    const int64_t wide = tr < big && N > big ? h_senders(big) : 0;
    h_cap = std::min<int64_t>(N, std::max(4 * ns, 2 * wide));
    const int64_t per_row_edges = N ? (g.E + N - 1) / N : 0;
    h_aux_need = 4 * (N + 10 * (h_cap + 1) + 2 * tr * per_row_edges) + (int64_t(1) << 20);
    // the prefetch's second set of tile lists and regenerated edges (32 bytes per tile edge)
    if (h_prefetch) h_aux_need += 32 * 2 * tr * per_row_edges;
  }

  // lifetimes: forward buffer, replay buffer (replayed values) and gradient of every graph-sized value
  struct Life {
    int lo = INT32_MAX, hi = -1;
    void add(int x) {
      lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
  };
  std::vector<Life> d_fwd(static_cast<size_t>(n_val)), d_rep(static_cast<size_t>(n_val)), g(static_cast<size_t>(n_val));
  auto read = [&](int v, int when) {
    const int p = producer[size_t(v)];
    if (p >= 0 && t_rep[size_t(p)] >= 0 && when > t_rep[size_t(p)]) d_rep[size_t(v)].add(when);
    else d_fwd[size_t(v)].add(when);
  };
  for (int i = 0; i < n_ops; ++i) {
    const COp& op = *ops[size_t(i)];
    const int fl = f_lo[size_t(i)], fh = f_hi[size_t(i)], bl = b_lo[size_t(i)], bh = b_hi[size_t(i)];
    if (op.out >= 0 && !is_local(i, op.out)) {
      d_fwd[size_t(op.out)].add(fl);
      d_fwd[size_t(op.out)].add(fh);
      if (t_rep[size_t(i)] >= 0) d_rep[size_t(op.out)].add(t_rep[size_t(i)]);
    }
    for (int k : op.in) {
      if (is_local(i, k)) continue;
      read(k, fl);
      read(k, fh);
      if (t_rep[size_t(i)] >= 0) read(k, t_rep[size_t(i)]);
      if (runs[size_t(i)] && values[size_t(k)].needs_grad) {  // backward of op i accumulates into grad k
        g[size_t(k)].add(bl);
        g[size_t(k)].add(bh);
      }
    }
    if (!tr) {  // (without gradients nothing else keeps these values up to this op)
      std::vector<int> more;
      op.fwd_reads(more);
      for (int k : more) read(k, fl);
    }
    if (runs[size_t(i)]) {
      for (int k : reads[size_t(i)])
        if (!is_local(i, k) && h_conv[size_t(i)] != k) {  // (an offloaded input is read from host memory)
          read(k, bl);
          read(k, bh);
        }
      if (op.out >= 0 && !is_local(i, op.out)) {  // backward of op i reads its output gradient
        g[size_t(op.out)].add(bl);
        g[size_t(op.out)].add(bh);
      }
      const int x = op.bwd_grad_extra();  // (and writes this gradient too)
      if (x >= 0 && !is_local(i, x) && values[size_t(x)].needs_grad) {
        g[size_t(x)].add(bl);
        g[size_t(x)].add(bh);
      }
      std::vector<int> gr;  // (and reads these gradients: TM_SYMLIN)
      op.bwd_grad_reads(gr);
      for (int y : gr)
        if (y >= 0 && !is_local(i, y) && values[size_t(y)].needs_grad) {
          g[size_t(y)].add(bl);
          g[size_t(y)].add(bh);
        }
    }
  }
  for (const TSeg& ts : tsegs)  // inputs of a tile's replayed ops are read during the whole block
    for (int j : ts.replay)
      for (int k : ops[size_t(j)]->in)
        if (!is_local(j, k) && h_conv[size_t(j)] != k) {
          read(k, b_lo[size_t(j)]);
          read(k, b_hi[size_t(j)]);
        }
  for (int k : out_values)  // read back after the call (node_output)
    if (planned(k) && producer[size_t(k)] >= 0) read(k, t);  // t: after the last event
  for (int k : grad_out_values)  // gradients read back after the call (grad_system_sums)
    if (grads && planned(k) && producer[size_t(k)] >= 0 && values[size_t(k)].needs_grad && g[size_t(k)].hi >= 0)
      g[size_t(k)].add(t);
  energy_tiled = E_id < n_val && local_any[size_t(E_id)];
  geo_tiled = false;
  y_tiled = tr && !tsegs.empty();
  for (int i = 0; i < n_ops && y_tiled; ++i) {
    const bool conv = ops[size_t(i)]->tag == "conv";
    if (conv && tseg_first[size_t(i)] < 0) y_tiled = false;
    for (size_t q = 0; q < ops[size_t(i)]->in.size(); ++q)
      if (ops[size_t(i)]->in[q] == Y_id && !(conv && q == 1)) y_tiled = false;
  }
  if (geo_off) y_tiled = false;  // graph-sized geometry and harmonics chosen (choose_geo)
  geo_tiled = y_tiled;  // and nothing outside a tiled layer reads edge geometry (r or its value)
  static const std::set<std::string> geometry_ops = {"conv", "edge_sum", "zbl", "edge_mlp"};
  for (int i = 0; i < n_ops && geo_tiled; ++i) {
    const COp& op = *ops[size_t(i)];
    bool reads = geometry_ops.count(op.tag) > 0;
    // radial only provides spline tables; the exact MLP materialises its weights from graph-sized geometry,
    // except in a tiled plan with per-view weights (TM_REX_VIEW), where its consumers do it per view
    const bool rex_graph = radial_exact(op) && !(rex_view_on() && !tsegs.empty());
    for (int v : op.in) reads = reads || (v == r_id && (op.tag != "radial" || rex_graph));
    if (reads && tseg_of[size_t(i)] < 0) geo_tiled = false;
  }
  if (grads && E_id < n_val && values[size_t(E_id)].needs_grad && !energy_tiled) g[size_t(E_id)].add(T0);
  // small graphs (#756): a gradient whose first writer adds into it (no overwrite) lives from the start of the backward
  // pass, so the launch that zeroes the gradients there zeroes it too, instead of a zeroing launch of its own before
  // that writer (a little more arena at these sizes; TM_ZERO_EARLY=0: as before)
  static const bool zero_early_on = env_on("TM_ZERO_EARLY");
  if (grads && zero_early_on && N <= 1280)
    for (int k = 0; k < n_val; ++k) {
      const int lo = g[size_t(k)].lo;
      if (!planned(k) || producer[size_t(k)] < 0 || local_any[size_t(k)] || !values[size_t(k)].needs_grad ||
          g[size_t(k)].hi < 0 || lo <= T0)
        continue;
      bool early = true;
      for (const TSeg& ts : tsegs)
        if (b_lo[size_t(ts.first)] >= 0 && lo >= b_lo[size_t(ts.first)] && lo <= b_hi[size_t(ts.first)]) early = false;
      for (int i = 0; i < n_ops && early; ++i)
        if (t_bwd[size_t(i)] == lo) {  // (try_overwrite's test)
          const COp& op = *ops[size_t(i)];
          int q = -1, uses = 0;
          for (size_t j = 0; j < op.in.size(); ++j)
            if (op.in[j] == k) {
              q = int(j);
              ++uses;
            }
          if (tseg_of[size_t(i)] >= 0 || (uses == 1 && op.may_overwrite(q)) || (runs[size_t(i)] && op.bwd_grad_extra() == k))
            early = false;
        }
      if (early) g[size_t(k)].add(T0);
    }

  struct Buf {
    fp** dst;
    int64_t size, off;
    int lo, hi;
  };
  std::vector<Buf> bufs;
  keep_glob.assign(size_t(n_val), nullptr);
  for (const TSeg& ts : tsegs)  // kept values live from the layer's forward to the end of its backward
    for (int v : ts.keep) {
      const int lo = t_fwd[size_t(ts.first)];
      int hi = lo;
      for (int i = ts.first; i <= ts.last; ++i) hi = std::max({hi, f_hi[size_t(i)], b_hi[size_t(i)]});
      // (host keep: a ring of two tiles' rows)
      const bool ring = std::find(ts.hkeep.begin(), ts.hkeep.end(), v) != ts.hkeep.end();
      bufs.push_back({&keep_glob[size_t(v)], ((ring ? 2 * tr : N) * values[size_t(v)].width() + 63) / 64 * 64, 0, lo,
                      hi});
    }
  data_fwd.assign(size_t(n_val), nullptr);
  data_rep.assign(size_t(n_val), nullptr);
  grad_glob.assign(size_t(n_val), nullptr);
  h_cache_glob.assign(size_t(n_val), nullptr);
  std::vector<char> direct(size_t(n_val), 0);
  for (const HOff& h : h_list) {  // cached rows can also serve the forward pass
    direct[size_t(h.v)] = h.direct;
    const int f = tsegs[size_t(h.seg)].first;
    bufs.push_back({&h_cache_glob[size_t(h.v)], (h_cap * values[size_t(h.v)].width() + 63) / 64 * 64, 0,
                    h.direct ? f_lo[size_t(f)] : b_lo[size_t(f)], b_hi[size_t(f)]});
  }
  auto align = [](int64_t n) { return (n + 63) / 64 * 64; };  // 256 B in fp32
  // Values whose gradient takes their place (COp::grad_in_place; TM_GRAD_IN_PLACE=0: both have a buffer): the op whose
  // backward reads the value last is the first to write its gradient. Not on small graphs, where some kernels do both
  // passes at once and need both arrays, and where it saves little.
  static const bool in_place_on = env_on("TM_GRAD_IN_PLACE");
  std::vector<std::pair<fp**, fp**>> shared;  // (an array, and the one in whose place it is)
  auto in_place = [&](int k, int hi) {  // hi: the value's last read
    if (!in_place_on || !grads || tr || N <= 4096 || !values[size_t(k)].needs_grad || g[size_t(k)].hi < 0 ||
        g[size_t(k)].lo != hi)
      return false;
    for (int i = 0; i < n_ops; ++i) {
      if (t_bwd[size_t(i)] != hi) continue;
      const COp& op = *ops[size_t(i)];
      const auto q = std::find(op.in.begin(), op.in.end(), k);
      return std::count(op.in.begin(), op.in.end(), k) == 1 && op.may_overwrite(int(q - op.in.begin())) &&
             op.grad_in_place(int(q - op.in.begin()));
    }
    return false;
  };
  for (int k = 0; k < n_val; ++k) {
    DValue& v = values[size_t(k)];
    const int64_t n = rows_of(k) * v.width();
    if (v.kind == Kind::Edge) continue;  // edge values are sized by compute() (Ne rows), not here
    if (!planned(k) || producer[size_t(k)] < 0) {  // not planned: own buffers, zeroed up front
      if (dry) continue;
      v.data.ensure(size_t(n));
      if (v.needs_grad) v.grad.ensure(size_t(n));
      continue;
    }
    if (local_any[size_t(k)] || unused(k)) continue;  // tile buffers only, or none
    if (!direct[size_t(k)])
      bufs.push_back({&data_fwd[size_t(k)], align(n), 0, d_fwd[size_t(k)].lo, d_fwd[size_t(k)].hi});
    if (d_rep[size_t(k)].hi >= 0)
      bufs.push_back({&data_rep[size_t(k)], align(n), 0, d_rep[size_t(k)].lo, d_rep[size_t(k)].hi});
    if (!bufs.empty() && !direct[size_t(k)] && in_place(k, bufs.back().hi)) {
      shared.push_back({&grad_glob[size_t(k)], bufs.back().dst});
      bufs.back().hi = g[size_t(k)].hi;
    } else if (grads && v.needs_grad && g[size_t(k)].hi >= 0) {
      bufs.push_back({&grad_glob[size_t(k)], align(n), 0, g[size_t(k)].lo, g[size_t(k)].hi});
    }
  }
  for (const Work& w : block_works)
    for (size_t l = 0; l < ops.size(); ++l)
      if (ops[l].get() == w.last) {
        bufs.push_back({&w.op->work_fwd, w.n, 0, t_fwd[l], t_fwd[l]});
        if (grads && t_bwd[l] >= 0) bufs.push_back({&w.op->work_bwd, w.n, 0, t_bwd[l], t_bwd[l]});
        if (!dry) w.op->work_n = w.n;
      }
  // Tile arena: every tiled segment lays out its buffers from offset 0 (segments never run at the same
  // time), and inside a segment by lifetime over one tile's schedule: the forward ops, then the replayed ops
  // and the backward ops in reverse. Local values have a forward and a backward (replay) data buffer and a
  // gradient that is zeroed when its lifetime starts; proxies keep one buffer for the whole tile. Each op takes two
  // steps: one whose backward reads its output only before it writes its input's gradient (COp::bwd_out_first) ends the
  // first after the first step and starts the second in the second, so that the two can share memory.
  int64_t tile_total = 0;
  if (!dry)
    for (auto& op : ops) {
      op->overwrite.assign(op->in.size(), 0);
      op->extra_ovw = false;
    }
  // the op whose backward first writes gradient k overwrites it instead of a zeroing pass, when it can
  auto try_overwrite = [&](int i, int k) {
    COp& op = *ops[size_t(i)];
    int q = -1, uses = 0;
    for (size_t j = 0; j < op.in.size(); ++j)
      if (op.in[j] == k) {
        q = int(j);
        ++uses;
      }
    if (dry || uses != 1 || !op.may_overwrite(q)) return false;
    op.overwrite[size_t(q)] = 1;
    return true;
  };
  for (TSeg& ts : tsegs) {
    ts.d_off_b.assign(size_t(n_val), -1);
    ts.zero_at.clear();
    ts.seed_at = -1;
    const int m = ts.last - ts.first + 1, F = m;
    std::vector<int> rpos(static_cast<size_t>(n_ops), -1);
    for (size_t q = 0; q < ts.replay.size(); ++q) rpos[size_t(ts.replay[q])] = int(q);
    const int nrep = int(ts.replay.size()), T = F + 1 + nrep + m;
    auto tf = [&](int j) { return j - ts.first; };
    auto tr_ = [&](int j) { return F + 1 + rpos[size_t(j)]; };
    auto tb = [&](int j) { return F + 1 + nrep + (ts.last - j); };
    struct TBuf {
      int v, kind;  // 0 forward data, 1 backward data, 2 gradient, 3 proxy data, 4 proxy gradient
      int64_t size, off;
      int lo, hi;
    };
    std::vector<TBuf> tb_list;
    auto out_first = [&](int j) {  // (and its input's gradient is not zeroed before it: try_overwrite)
      const COp& op = *ops[size_t(j)];
      return op.bwd_out_first() && op.may_overwrite(0) && std::count(op.in.begin(), op.in.end(), op.in[0]) == 1;
    };
    auto in_seg = [&](int j) { return j >= ts.first && j <= ts.last; };
    for (int v : ts.local) {
      const int p = producer[size_t(v)];
      const int64_t sz = align(seg_rows * values[size_t(v)].width());
      int fhi = tf(p), bhi = -1, glo = INT32_MAX, ghi = -1;
      for (int j = ts.first; j <= ts.last; ++j) {
        const COp& op = *ops[size_t(j)];
        const bool reads_in = std::find(op.in.begin(), op.in.end(), v) != op.in.end();
        if (reads_in) {
          fhi = std::max(fhi, tf(j));
          if (rpos[size_t(j)] >= 0) bhi = std::max(bhi, tr_(j));
          if (runs[size_t(j)] && values[size_t(v)].needs_grad) {
            glo = std::min(glo, tb(j));
            ghi = std::max(ghi, tb(j));
          }
        }
        if (runs[size_t(j)] && std::find(reads[size_t(j)].begin(), reads[size_t(j)].end(), v) != reads[size_t(j)].end())
          bhi = std::max(bhi, tb(j));
      }
      const bool kept = std::find(ts.keep.begin(), ts.keep.end(), v) != ts.keep.end();
      // a kept value lives in its keep buffer (tile_bind): no tile buffer beyond the forward schedule, none in
      // the backward (and a layer that runs once has no forward schedule)
      tb_list.push_back({v, 0, kept || ts.once ? 0 : sz, 0, 2 * tf(p), 2 * fhi + 1});
      const bool ring = std::find(ts.hkeep.begin(), ts.hkeep.end(), v) != ts.hkeep.end();  // replays into its ring slot
      if (rpos[size_t(p)] >= 0 && !ring)
        tb_list.push_back({v, 1, sz, 0, 2 * tr_(p), 2 * std::max(tr_(p), bhi) + (bhi == tb(p) && out_first(p) ? 0 : 1)});
      if (grads && values[size_t(v)].needs_grad && runs[size_t(p)]) {  // the producer's backward reads it
        glo = std::min(glo, tb(p));
        ghi = std::max(ghi, tb(p));
      }
      if (grads && values[size_t(v)].needs_grad && ghi >= 0) {
        const int w = ts.last - (glo - (F + 1 + nrep));  // its first writer
        tb_list.push_back({v, 2, sz, 0, 2 * glo + (out_first(w) && ops[size_t(w)]->in[0] == v ? 1 : 0), 2 * ghi + 1});
      }
    }
    for (int v : ts.proxied) {
      const int64_t sz = align(seg_rows * values[size_t(v)].width());
      tb_list.push_back({v, 3, sz, 0, 0, 2 * T + 1});
      const bool has_grad = grads && values[size_t(v)].needs_grad && g[size_t(v)].hi >= 0;
      if (std::find(ts.gprox.begin(), ts.gprox.end(), v) != ts.gprox.end() && has_grad)
        tb_list.push_back({v, 4, sz, 0, 2 * (F + 1), 2 * T + 1});
    }
    int64_t top = detail::place_lifetimes(tb_list);  // (as the arena above)
    if (top * int64_t(sizeof(fp)) >= (int64_t(64) << 20)) top = detail::place_lifetimes_best(tb_list);
    for (const TBuf& b : tb_list) {
      if (b.kind == 0 || b.kind == 3) ts.d_off[size_t(b.v)] = b.off;
      else if (b.kind == 1) ts.d_off_b[size_t(b.v)] = b.off;
      else ts.g_off[size_t(b.v)] = b.off;
      if (b.kind == 2) {  // zero (or seed) a local gradient right before its first backward step
        const int j = ts.last - (b.lo / 2 - (F + 1 + nrep));
        if (ts.seed_energy && b.v == E_id) ts.seed_at = j;
        else if (!try_overwrite(j, b.v)) ts.zero_at[j].push_back({b.off, values[size_t(b.v)].width()});
      }
    }
    (void)in_seg;
    if (tr) tile_total = std::max(tile_total, top);
    else bufs.push_back({&last_mem, top, 0, b_lo[size_t(ts.first)], b_hi[size_t(ts.first)]});  // (the last layer's blocks)
  }
  // arenas from 64 MiB: the best of a few first-fit orders (first fit by size alone leaves up to a quarter of an untiled
  // arena unused at its peak); small ones keep first fit by size
  auto place = [&](std::vector<Buf>& list, int* which) {
    return placements.place(list, which, [](std::vector<Buf>& b, int* order) {
      const int64_t top = detail::place_lifetimes(b);
      return top * int64_t(sizeof(fp)) >= (int64_t(64) << 20) ? detail::place_lifetimes_best(b, order) : top;
    });
  };
  int arena_order = 0;
  int64_t total = place(bufs, &arena_order);
  if (!works.empty()) {
    std::vector<Buf> with = bufs;
    std::vector<std::pair<fp**, fp**>> same = shared;  // (and an op's output in the place of its workspace)
    auto add = [&](const Work& w, fp** at, fp** value, int lo, int hi) {
      int64_t n = w.n;
      const auto b = std::find_if(with.begin(), with.end(), [&](const Buf& x) { return x.dst == value; });
      if (b != with.end() && b->lo >= lo && b->hi <= hi) {
        n = std::max(n, b->size);
        with.erase(b);
        same.push_back({value, at});
      }
      with.push_back({at, n, 0, lo, hi});
    };
    for (const Work& w : works) {
      size_t i = 0, l = 0;
      for (size_t j = 0; j < ops.size(); ++j) {
        if (ops[j].get() == w.op) i = j;
        if (ops[j].get() == w.last) l = j;
      }
      const size_t out = size_t(w.op->out);
      add(w, &w.op->work_fwd, &data_fwd[out], t_fwd[i], std::max(t_fwd[i], t_fwd[l]));
      if (grads && t_bwd[i] >= 0)
        add(w, &w.op->work_bwd, &grad_glob[out], t_bwd[l] >= 0 ? std::min(t_bwd[l], t_bwd[i]) : t_bwd[i], t_bwd[i]);
    }
    int order = 0;
    int64_t more = place(with, &order);
    bool take = more <= std::max<int64_t>(total, int64_t(arena.n));
    if (!take && more < total + work_taken && work_taken * int64_t(sizeof(fp)) <= (int64_t(4) << 30)) {
      // a larger arena, but by less than buffers of their own would take
      size_t free_b = 0, total_b = 0;
      CK(cudaMemGetInfo(&free_b, &total_b));
      take = double(free_b) + double(arena.n) * sizeof(fp) >
             1.03 * double(more) * sizeof(fp) + double(size_t(1) << 30) + double(std::max<int64_t>(reserve_ext, 0));
    }
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "arena: workspaces of %.2f KB/atom %s, %.2f KB/atom with them, %.2f without\n",
              N ? double(work_taken) * sizeof(fp) / 1024 / N : 0.0, take ? "placed" : "in their own buffers",
              N ? double(more) * sizeof(fp) / 1024 / N : 0.0, N ? double(total) * sizeof(fp) / 1024 / N : 0.0);
    if (take) {
      for (const Work& w : works) w.op->work_n = w.n;
      bufs = std::move(with);
      shared = std::move(same);
      total = more;
      arena_order = order;
    }
  }
  if (dry) {
    plan_key[0] = -1;  // the state above belongs to the dry run: the next real call plans again
    if (!tr) tsegs.clear();
    return total + tile_total;
  }
  if (!h_list.empty() && !h_ensure_host(h_host_need)) {
    // not enough host memory, or the pinned allocation failed: plan without the offload (out of memory as before)
    h_offload = false;
    return plan(N, grads, tr, dry);
  }
  if (h_list.empty() && (h_host || h_slot.p)) h_free_host();  // (and the device bookkeeping)
  if (hk_need > 0 && !hk_ensure_host(hk_need)) {  // host keep: no pinned memory after all, replay as before
    hk_plan = false;
    return plan(N, grads, tr, dry);
  }
  if (hk_need == 0 && hk_host) hk_free_host();
  if (hk_dev_need > 0 && hk_need > 0) {  // device keep (round 2): beside the host keep only
    try {
      const fp* const d0 = hk_dev.p;
      hk_dev.ensure(size_t(hk_dev_need));
      if (hk_dev.p != d0) stale_graph();
    } catch (const std::exception&) {  // no room after all: those tiles replay
      (void)cudaGetLastError();
      hk_dev = DBuf<fp>();
      for (auto& s : hk_dsel_l) std::fill(s.begin(), s.end(), char(0));
      hk_dev_need = hk_dev_tiles = 0;
    }
  } else {
    for (auto& s : hk_dsel_l) std::fill(s.begin(), s.end(), char(0));
    hk_dev_need = hk_dev_tiles = 0;
    if (hk_dev.p) hk_dev = DBuf<fp>();
  }
  if (geo_tiled) {  // graph-sized edge state a fully tiled plan never reads: free it before the arena
    DGraph& gr = this->g;  // (the local g holds gradient lifetimes)
    gr.receiver = DBuf<int32_t>();
    gr.has_receiver = false;
    gr.send_edges32 = DBuf<int32_t>();
    gr.send_ptr = DBuf<int64_t>();
    gr.sys_edges = DBuf<int32_t>();
    gr.sys_edge_ptr = DBuf<int64_t>();
    gr.has_transpose = gr.has_sys_edges = false;
    gr.vec = DBuf<double>();
    dead_zeroed[0] = nullptr;
    gr.r = DBuf<double>();
    g_vec = DBuf<double>();
    gr.loan = {};
    if (regen_want) {  // senders and image shifts are rebuilt per tile: drop them before the arena
      regen_active = true;
      if (gr.sender.p) {
        static const bool check = env_flag("TM_REGEN_CHECK");
        if (check) check_regen();
        gr.sender = DBuf<int32_t>();
        gr.ishp = DBuf<uint8_t>();
        gr.ish8 = DBuf<int8_t>();
        gr.ish32 = DBuf<int32_t>();
      }
      // Host-offload planning may have materialised a counts-built graph. Once its edges are dropped again,
      // a later plan using this graph version must be able to materialise them again (for example, tile_geometry=0).
      if (gr.counts_built) gr.counts_only = true;
    }
  }

  if (env_flag("TM_DEBUG")) {  // what is live when the node arena peaks
    int tmax = 0;
    int64_t best = -1;
    for (int tt = 0; tt <= t; ++tt) {
      int64_t sum = 0;
      for (const Buf& b : bufs)
        if (b.lo <= tt && tt <= b.hi) sum += b.size;
      if (sum > best) {
        best = sum;
        tmax = tt;
      }
    }
    fprintf(stderr, "arena: %.2f KB/atom total (placement order %d), peak %.2f KB/atom at t=%d of %d:",
            N ? total * 4.0 / 1024 / N : 0.0, arena_order, N ? best * 4.0 / 1024 / N : 0.0, tmax, t);
    for (const Buf& b : bufs)
      if (b.lo <= tmax && tmax <= b.hi) {
        int k = -1;
        const char* kind = "?";
        for (int q = 0; q < n_val; ++q) {
          if (b.dst == &data_fwd[size_t(q)]) { k = q; kind = "data"; }
          if (b.dst == &data_rep[size_t(q)]) { k = q; kind = "replay"; }
          if (b.dst == &grad_glob[size_t(q)]) { k = q; kind = "grad"; }
          if (b.dst == &keep_glob[size_t(q)]) { k = q; kind = "keep"; }
          if (b.dst == &h_cache_glob[size_t(q)]) { k = q; kind = "hcache"; }
        }
        if (b.dst == &last_mem) { k = E_id; kind = "last layer's block"; }
        for (const auto& op : ops)
          if (b.dst == &op->work_fwd || b.dst == &op->work_bwd) { k = op->out; kind = "work"; }
        fprintf(stderr, " %d.%s(%s,%.2f KB,[%d,%d])", k, kind,
                k >= 0 && producer[size_t(k)] >= 0 ? ops[size_t(producer[size_t(k)])]->tag.c_str() : "-",
                N ? b.size * 4.0 / 1024 / N : 0.0, b.lo, b.hi);
      }
    fprintf(stderr, "\n");
  }
  fp* const old = arena.p;
  size_t want = size_t(std::max<int64_t>(total, 1));
  if (arena.p && want > arena.n) {
    // a re-plan that needs a little more (atoms migrating between domains): 2% headroom when it fits, so
    // the next rebuilds reuse the allocation instead of freeing and allocating tens of GB each time
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t extra = want / 50;
    if (double(free_b) + double(arena.n) * sizeof(fp) > double(want + extra) * sizeof(fp) + double(size_t(1) << 30))
      want += extra;
  }
  arena.ensure_exact(want);
  if (arena.p != old) stale_graph();  // a captured graph holds the old addresses
  arena_used = total;
  for (const Buf& b : bufs) *b.dst = arena.p + b.off;
  for (const auto& [value, work] : shared) *value = *work;
  for (const auto& h : h_list)
    if (h.direct) data_fwd[size_t(h.v)] = h_host_dev + h.host_off;
  if (tile_total) {
    fp* const told = tile_arena.p;
    tile_arena.ensure_exact(size_t(tile_total));
    if (tile_arena.p != told) stale_graph();
  }
  if (!h_list.empty()) {  // the row cache's bookkeeping (cuda_offload.cu)
    std::vector<const void*> was;
    for (auto* b :
         {&h_slot, &h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_csnd, &h_mrow})
      was.push_back(b->p);
    h_slot.ensure_exact(size_t(std::max<int64_t>(N, 1)));
    for (auto* b : {&h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_mrow})
      b->ensure_exact(size_t(h_cap + 1));
    h_csnd.ensure_exact(size_t(std::max<int64_t>(tile_max_edges, 1)));
    h_head.ensure_exact(1);
    h_stat.ensure_exact(1);
    size_t tb = 0, tb2 = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, h_miss.p, h_midx.p, int(h_cap + 1), stream));
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, h_free.p, h_fidx.p, int(h_cap + 1), stream));
    h_tmp.ensure_exact(std::max<size_t>({tb, tb2, 1}));
    size_t k = 0;
    for (auto* b :
         {&h_slot, &h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_csnd, &h_mrow})
      if (b->p != was[k++]) stale_graph();
  }

  zero_before.assign(size_t(n_ops), {});
  zero_init.clear();
  for (TSeg& ts : tsegs) ts.zero_block.clear();
  for (int k = 0; k < n_val; ++k) {
    DValue& v = values[size_t(k)];
    if (!planned(k) || producer[size_t(k)] < 0) continue;
    const int64_t n = rows_of(k) * v.width();
    if (local_any[size_t(k)] || unused(k)) {  // bound to tile buffers inside its segment only, or not used
      v.data.view(nullptr, 0);
      v.grad.view(nullptr, 0);
      continue;
    }
    v.data.view(data_fwd[size_t(k)], size_t(n));
    v.grad.view(grad_glob[size_t(k)], grad_glob[size_t(k)] ? size_t(n) : 0);
    if (!grad_glob[size_t(k)]) continue;
    const int lo = g[size_t(k)].lo;
    if (lo == T0) {
      zero_init.push_back({grad_glob[size_t(k)], n});
      continue;
    }
    bool done = false;
    for (TSeg& ts : tsegs)
      if (b_lo[size_t(ts.first)] >= 0 && lo >= b_lo[size_t(ts.first)] && lo <= b_hi[size_t(ts.first)]) {
        ts.zero_block.push_back({grad_glob[size_t(k)], n});
        done = true;
      }
    if (done) continue;
    for (int i = 0; i < n_ops; ++i)
      if (t_bwd[size_t(i)] == lo) {
        bool ow = tseg_of[size_t(i)] < 0 && try_overwrite(i, k);
        if (!ow && !dry && tseg_of[size_t(i)] < 0 && runs[size_t(i)] && ops[size_t(i)]->bwd_grad_extra() == k)
          ow = ops[size_t(i)]->extra_ovw = true;  // (bwd_grad_extra: the op sets it)
        if (!ow) zero_before[size_t(i)].push_back({grad_glob[size_t(k)], n});
        if (env_flag("TM_DEBUG"))
          fprintf(stderr, "grad %d (width %lld): first writer %s%s\n", k, (long long)v.width(),
                  ops[size_t(i)]->tag.c_str(), ow ? " overwrites" : " after zeroing");
      }
  }
  plan_key[0] = N;
  plan_key[1] = int64_t(checkpoint);
  plan_key[2] = int64_t(grads);
  plan_key[3] = tr;
  plan_key[4] = int64_t(tile_keep);
  plan_key[5] = topology;  // a new graph plans again (it frees graph-sized edge state)
  plan_key[6] = int64_t(h_offload);
  plan_key[7] = int64_t(hk_plan);
  plan_key[8] = div_taken;
  plan_key[9] = work_taken;
  plan_key[10] = blocked_rows;
  if (last_first >= 0) {  // (and no tiles: the other ops take their untiled paths)
    last = std::move(tsegs.front());
    tsegs.clear();
    tseg_first.assign(size_t(n_ops), -1);
    tseg_last.assign(size_t(n_ops), -1);
  }
  active_tile_rows = tr;
  return total;
}

// Tiled plans move every row-local op to the end of the earliest segment (conv to conv) that already holds
// all its inputs, e.g. a layer's readout that the program lists after the next conv; values that otherwise
// cross a layer boundary then stay tile-local. A moved op lands after everything it followed in its new
// segment, so the gradient contributions to its inputs keep their reverse order. Untiled plans use the
// program order, so they stay bit-identical.
void CudaEngineImpl::reorder_ops(bool tiled) {
  for (size_t i = 0; i < ops.size(); ++i)
    if (ops[i]->order < 0) ops[i]->order = int(i);
  std::stable_sort(ops.begin(), ops.end(), [](const auto& a, const auto& b) { return a->order < b->order; });
  if (!tiled) return;
  const int n_ops = int(ops.size());
  std::vector<int> prod_seg(values.size(), 0);
  std::vector<std::vector<int>> segs(1);
  for (int i = 0; i < n_ops; ++i) {
    const COp& op = *ops[size_t(i)];
    if (op.tag == "conv") segs.emplace_back();
    int at = int(segs.size()) - 1;
    if (op.tag != "conv" && row_local_ops().count(op.tag)) {
      int need = 0;
      for (int v : op.in) need = std::max(need, prod_seg[size_t(v)]);
      at = std::min(at, need);
    }
    segs[size_t(at)].push_back(i);
    if (op.out >= 0) prod_seg[size_t(op.out)] = at;
  }
  // a row-local op that reads only edge values (ZBL) goes to the layer of its first consumer, right after
  // that layer's conv, so that nothing outside a tiled layer reads edge geometry
  std::vector<int> cons_seg(values.size(), INT32_MAX);
  for (size_t k = 0; k < segs.size(); ++k)
    for (int i : segs[k])
      for (int v : ops[size_t(i)]->in) cons_seg[size_t(v)] = std::min(cons_seg[size_t(v)], int(k));
  for (size_t k = 0; k < segs.size(); ++k)
    for (size_t q = 0; q < segs[k].size(); ++q) {
      const COp& op = *ops[size_t(segs[k][q])];
      if (op.tag == "conv" || !row_local_ops().count(op.tag) || op.out < 0) continue;
      bool edge_only = !op.in.empty();
      for (int v : op.in) edge_only = edge_only && values[size_t(v)].kind == Kind::Edge;
      const int to = cons_seg[size_t(op.out)];
      if (!edge_only || to == INT32_MAX || to <= int(k) || segs[size_t(to)].empty() ||
          ops[size_t(segs[size_t(to)][0])]->tag != "conv")
        continue;
      const int i = segs[k][q];
      segs[k].erase(segs[k].begin() + q--);
      segs[size_t(to)].insert(segs[size_t(to)].begin() + 1, i);
    }
  std::vector<std::unique_ptr<COp>> moved;
  for (const auto& sg : segs)
    for (int i : sg) moved.push_back(std::move(ops[size_t(i)]));
  bool changed = false;
  for (size_t i = 0; i < moved.size(); ++i) changed = changed || moved[i]->order != int(i);
  ops = std::move(moved);
  if (changed) stale_graph();
}

// The buffers that engines may keep between them, in a fixed order, with those of another engine beside them
template <class Visit>
static void each_workspace(CudaEngineImpl& E, CudaEngineImpl& o, Visit visit) {
  visit(E.arena, o.arena);
  visit(E.tile_arena, o.tile_arena);
  visit(E.gx_sum, o.gx_sum);
  visit(E.gh_edge, o.gh_edge);
  visit(E.g.vec, o.g.vec);
  visit(E.g.r, o.g.r);
  visit(E.g_vec, o.g_vec);
  visit(E.tile_y, o.tile_y);
  visit(E.tile_gy, o.tile_gy);
  visit(E.tile_vec, o.tile_vec);
  visit(E.tile_r, o.tile_r);
  visit(E.tile_dvec, o.tile_dvec);
  visit(E.tile_gr, o.tile_gr);
  for (size_t k = 0; k < std::min(E.values.size(), o.values.size()); ++k) {
    DValue &v = E.values[k], &w = o.values[k];
    if (v.kind != Kind::Edge || w.kind != Kind::Edge) continue;
    visit(v.data.own, w.data.own);
    visit(v.grad.own, w.grad.own);
  }
}

// Take them from the engine that computed last, and keep the larger of two blocks. The plan and the captured graph of this
// engine's last call hold while every block is where it was and no smaller: engines with equal models and graphs hand the
// same blocks round, and only the first calls plan twice. An engine without the blocks keeps no value that points into
// them. It gets those pointers back with the same blocks, and else from its next plan.
void CudaEngineImpl::take_workspace() {
  CudaEngineImpl* const from = std::exchange(shared_ws->holder, this);
  if (from == this) return;
  auto each_lent = [](CudaEngineImpl& e, auto&& visit) {
    for (DValue& v : e.values)
      for (Slot* s : {&v.data, &v.grad})
        if (v.kind == Kind::Edge || s->p != s->own.p) visit(*s);  // (a node value may have memory of its own)
  };
  // The spline locations go together: loc_q's size is the length of the others' parts (conv_loc_prepare)
  auto locations = [](CudaEngineImpl& e) { return std::tie(e.loc_q, e.loc_o, e.loc_t, e.loc_ot); };
  auto each_block_of = [&](CudaEngineImpl& e, auto&& visit) {
    each_workspace(e, e, [&](auto& b, auto&) { visit(b); });
    std::apply([&](auto&... b) { (visit(b), ...); }, locations(e));
  };
  if (from) {
    if (from->stream != stream) CK(cudaDeviceSynchronize());  // (its kernels may still run there)
    from->ws_lent.clear();
    from->ws_views.clear();
    each_block_of(*from, [&](auto& b) { from->ws_lent.emplace_back(b.p, b.n); });
    each_lent(*from, [&](Slot& s) {
      from->ws_views.emplace_back(&s, s.p, s.n);
      s.view(nullptr, 0);
    });
    each_workspace(*this, *from, [](auto& mine, auto& theirs) {
      if (theirs.n > mine.n) std::swap(mine, theirs);
      std::decay_t<decltype(theirs)> smaller = std::move(theirs);  // freed here
    });
    if (from->ord_shared == ord_shared && from->loc_q.n > loc_q.n) {
      std::swap(loc_q, from->loc_q);
      std::swap(loc_o, from->loc_o);
      std::swap(loc_t, from->loc_t);
      std::swap(loc_ot, from->loc_ot);
    }
    locations(*from) = std::tuple<DBuf<int32_t>, DBuf<int32_t>, DBuf<fp>, DBuf<fp>>();
    // (blocks whose dead slots were zeroed: every engine leaves finite values there)
    const void* const at[2] = {g.vec.p, values[size_t(Y_id)].data.own.p};
    for (int k = 0; k < 2; ++k)
      if (at[k] && from->dead_zeroed[k] == at[k]) {
        dead_zeroed[k] = at[k];
        dead_zeroed_n[k] = from->dead_zeroed_n[k];
      }
    from->g.loan = {};
    from->outputs_ready = false;
  }
  g.loan = {};
  loc_key.seq = -1;
  size_t i = 0;
  bool same = !ws_lent.empty();
  each_block_of(*this, [&](auto& b) {
    same = same && i < ws_lent.size() && ws_lent[i].first == b.p && ws_lent[i].second <= b.n;
    ++i;
  });
  if (same) {
    for (const auto& [slot, p, n] : ws_views) slot->view(p, n);
  } else {
    each_lent(*this, [](Slot& s) { s.view(nullptr, 0); });
    plan_key[0] = -1;
    stale_graph();
  }
}

void CudaEngineImpl::leave_workspace() {
  if (!shared_ws) return;
  {
    std::lock_guard<std::mutex> lock(shared_ws->busy);
    if (shared_ws->holder == this) shared_ws->holder = nullptr;
  }
  shared_ws.reset();
}

// Device bytes the choosers (tile size, checkpoint, offload, lazy lists, keep, geometry, host keep, gH buffer) may count
// as room on top of cudaMemGetInfo's free memory: every buffer this engine holds between calls that a call frees,
// reuses or finds missing again, so the estimates (which size those buffers afresh) see the same room on the second
// call as on the first. One sum for all choosers (a chooser that left some out saw 1-2 GiB less on the second call
// of a near-full device: the gH buffer, W3 round 4). Groups: the node arena and tile buffers, the edge geometry,
// the host offload's own buffers, the tile sender lists and their build scratch, the graph arrays a device-built
// graph keeps (transposes, per-system edge lists, block lists), the gH block scratch. `graph_arrays`: also the graph
// itself (sender, receiver, edge permutation, image shifts), which the untiled estimate of the gH buffer counts as room
// beside the plan (the graph is there on every call, so the choice is the same; without it 1M atoms fp32 lost the
// buffer: 2.60 s instead of 2.27 s per call).
int64_t CudaEngineImpl::room_held(const char* who, size_t free_b, bool graph_arrays) const {
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  int64_t edge_vals = 0;  // the per-edge values (harmonics, radial weights, r): sized by compute, kept between calls
  for (const DValue& v : values)
    if (v.kind == Kind::Edge) edge_vals += bytes(v.data.own) + bytes(v.grad.own);
  const int64_t node = bytes(arena) + bytes(tile_arena) + edge_vals + bytes(tile_y) + bytes(tile_gy) + bytes(hk_dev);
  const int64_t geo = bytes(g.vec) + bytes(g.r) + bytes(g_vec) + bytes(tile_vec) + bytes(tile_r) + bytes(tile_dvec) +
                      rex_held(*this) + loc_held() + bytes(zbl_dv) + gx_held() + large_held() + bytes(gh_edge) + bytes(f_int) + bytes(w_node) + bytes(tile_w) +
                      bytes(vir_acc) + bytes(tile_gr) + bytes(tile_rcv);  // (the last six: per-atom forces and virial, the tile's
                                                                         // gradients and receivers, which tiled_need counts)
  const int64_t off = h_held();
  const int64_t lists = bytes(t_snodes) + bytes(t_sedges) + bytes(t_sptr) + bytes(ts_snodes) + bytes(ts_sedges) +
                        bytes(ts_sptr) + bytes(ts_snodes1) + bytes(ts_sedges1) + bytes(ts_sptr1) + bytes(lz_keys) +
                        bytes(lz_vals) + bytes(lz_flag) + bytes(lz_idx) + bytes(lz_tmp);
  const int64_t graph = bytes(g.send_edges32) + bytes(g.send_ptr) + bytes(g.sys_edges) + bytes(g.sys_edge_ptr) +
                        g.rows_held() + lists_held() +
                        bytes(c_snodes) + bytes(c_sedges) + bytes(c_sptr) + bytes(g.sender_keep) + bytes(g.ishp_keep);
  const int64_t base = graph_arrays ? bytes(g.sender) + bytes(g.receiver) + bytes(g.edge_perm) + bytes(g.ishp) + bytes(g.ish8) +
                                bytes(g.ish32)
                          : 0;
  const int64_t sub = gh_sub_held();
  // buffers a call allocates after the choices and keeps (the ~0.1 GiB call 2 saw less than call 1): the
  // per-tile regenerated edges and their sort scratch (80 MiB at 10M atoms fp32 with 32k-row tiles) and the per-atom
  // outputs and scratch (final node energies, virial partials, per-atom virials; 9.6 MiB at 1M fp64)
  const int64_t later = bytes(rg_key) + bytes(rg_key2) + bytes(rg_val) + bytes(rg_val2) + bytes(rg_snd) + bytes(rg_sh) +
                        bytes(rg_seg) + bytes(rg_tmp) + bytes(tile_snd) + bytes(tile_sh) + bytes(tile_snd1) +
                        bytes(tile_sh1) + bytes(final_node_energy) + bytes(vir_part) + bytes(scratch) + bytes(atom_w);
  // minus what the caller keeps beside the engine (engine.reserve_external): every chooser sees that much less
  const int64_t sum = node + geo + off + lists + graph + base + sub + later - reserve_ext;
  if (who && env_flag("TM_DEBUG")) {
    fprintf(stderr, "room[%s]: free %.3f + held %.3f = %.3f GiB (node %.3f geo %.3f offload %.3f lists %.3f graph %.3f base %.3f gh-sub %.3f later %.3f reserve -%.3f)\n",
            who, free_b / 1073741824.0, sum / 1073741824.0, (double(free_b) + double(sum)) / 1073741824.0,
            node / 1073741824.0, geo / 1073741824.0, off / 1073741824.0, lists / 1073741824.0, graph / 1073741824.0,
            base / 1073741824.0, sub / 1073741824.0, later / 1073741824.0, reserve_ext / 1073741824.0);
  }
  return sum;
}

// Tile only if the untiled plan does not fit: free device memory plus what the engine holds now for the
// buffers that differ between the two (node arena, tile arena, harmonics), with a 15% margin and room for
// edge geometry that grows with Ne. The largest power-of-two tile whose tiled plan fits wins (fewer, larger
// tiles are faster, but beyond 32k rows the tile arena grows without a measurable gain, so that is the cap);
// if none fits, the smallest is used and the allocation reports out-of-memory.
int64_t CudaEngineImpl::choose_tile_rows(int64_t N, int64_t Ne, bool grads) {
  int64_t* key = choose_key;
  int64_t& chosen = chosen_rows;
  if (h_chosen && h_refuse != h_refuse_key) key[0] = -1;  // the offload was chosen under another rule
  h_refuse_key = h_refuse;
  // The estimate of a tiled plan for these tile rows, with the per-atom virial buffer not counted when the plan will
  // not allocate it: per-system virial sums (vir_per_sys) whenever the tile lists will be lazy (choose_lazy, whose
  // room only shrinks until compute() asks it again) and the systems are few.
  auto need_at = [&](int64_t rows) {
    est_wnode_free = false;
    const bool lean =
        grads && est_S <= 64 && node_virial != 1 && (node_virial == 0 || choose_lazy(N, Ne, grads, rows, true));
    est_wnode_free = lean;
    const int64_t need = tiled_need(N, Ne, grads, rows);
    est_wnode_free = false;
    return need;
  };
  // Near the capacity limit (chosen_fallback) the choice stands while Ne stays within 0.1% of the Ne it was made for:
  // MD steps and jittered calls change Ne slightly, and re-choosing from the estimate each call would undo the regrown
  // tiles (the edge count moves the graph's memory by a few MB there, far inside the reserves).
  // Small moving structures rebuild the list with a different number of
  // edges. A previous untiled plan already fitted the larger list. Keep its high
  // water mark, so growth still goes through the full free-memory check. Offload,
  // tiled and capacity-limited decisions retain their original keys.
  bool covered = false;
#if !defined(__HIPCC__)
  covered = !chosen && !chosen_fallback && !h_chosen && !lr && !halo.on && single_schedules(est_S) &&
            N <= 8192 && Ne > 0 && key[1] <= 1048576 && Ne < key[1] &&
            key[1] - Ne <= key[1] / 2;
#endif
  const bool same_ne = key[1] == Ne || covered ||
                       (chosen_fallback && std::llabs(key[1] - Ne) * 1000 <= key[1]);
  if (key[0] == N && same_ne && key[2] == int64_t(grads) && key[3] == int64_t(checkpoint)) {
    h_offload = h_chosen;
    if (!chosen_fallback || regrown || last_free_after < 0 || !regrow_tiles) return chosen;
    // A call with these tiles has run: grow them while the extra estimated need stays within a share (0.9,
    // TM_TILE_REGROW_SHARE) of what was actually free at its end above a reserve (the absolute estimate
    // is conservative by a few GiB at 12M atoms, the difference between tile sizes is not).
    regrown = true;
    // measured, not estimated: a 1 GiB reserve is enough here (the estimate-based fallback keeps 2 GiB)
    const double slack = tile_regrow_share() *
                         std::max(0.0, double(last_free_after) - double(reserve_ext) - double(int64_t(1) << 30));
    const uint32_t keep0 = tile_keep;
    tile_keep = 0;
    const double base = double(need_at(chosen));
    for (int64_t rows = int64_t(1) << 15; rows > chosen; rows >>= 1)
      if (rows < N && double(need_at(rows)) - base <= slack) {
        chosen = rows;
        break;
      }
    tile_keep = keep0;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "tiles: regrown from measured free memory to %lld rows (slack %.2f GiB)\n", (long long)chosen,
              slack / 1073741824.0);
    return chosen;
  }
  if (key[0] != N || key[2] != int64_t(grads) || key[3] != int64_t(checkpoint)) untiled_way = -1;
  chosen_fallback = regrown = false;
  last_free_after = -1;
  h_offload = false;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const int64_t fsz = int64_t(sizeof(fp));
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("tiles", free_b);
  const int64_t geo_held = 0;  // (one sum for every chooser: room_held)
  double avail = 0.85 * double(int64_t(free_b) + held);
  int64_t drop = 0;  // graph arrays the plan frees before it allocates, counted only with the host offload
  // graph-sized edge geometry (vec, r, dE/dvec, the r value and its gradient) unless the plan tiles it
  const int64_t geometry = Ne * (56 + 2 * fsz);
  auto untiled = [&] {
    const int64_t node = plan(N, grads, 0, true) * fsz;  // (first: sph_need reads its blocks)
    return node + sph_need(N, Ne, grads) + geometry + rex_need(*this, Ne) +
           conv_loc_bytes(*this, Ne, grads) + zbl_dv_bytes(*this, N, Ne) + (grads ? conv_gx_bytes(*this, N) : 0) +
           lr_need_new(N);
  };
  chosen = 0;
  if (!blocks_fit(untiled, avail - 0.85 * double(edges_missing(Ne)), untiled_way) || !domain_fits(N, Ne, grads, avail)) {
    chosen = 1024;
    const uint32_t keep0 = tile_keep;
    tile_keep = 0;  // the tile size is chosen for the replaying plan; keeping is decided afterwards
    h_offload = h_mode == 1 && grads;  // forced on: the plan will use it
    bool fit = false;
    auto pick = [&] {
      for (int64_t rows = int64_t(1) << 15; rows >= 1024; rows >>= 1) {
        if (rows >= N) continue;
        const int64_t need = need_at(rows);
        if (env_flag("TM_DEBUG"))
          fprintf(stderr, "tiles: %lld rows%s need %.2f GiB of %.2f GiB (free %.2f, held %.2f)\n", (long long)rows,
                  h_offload ? " (host offload)" : "", need / 1073741824.0, avail / 1073741824.0,
                  free_b / 1073741824.0, (held + geo_held) / 1073741824.0);
        if (h_offload && h_mode < 0 && !h_host_room(h_host_need)) {  // automatic: only with room in host memory
          h_offload = false;
          return;
        }
        if (double(need) <= avail) {
          chosen = rows;
          fit = true;
          return;
        }
      }
    };
    pick();
    if (!fit && h_mode < 0 && grads && h_refuse && est_S == 1) {
      tile_keep = keep0;
      key[0] = -1;
      throw cuda_detail::OutOfMemory("CUDA out of memory: the tiles of this structure need host memory for their inputs");
    }
    if (!fit && h_mode < 0 && grads) {  // no tile size fits: with the conv inputs in host memory (cuda_offload.cu)
      h_offload = true;
      if (g.counts_only && cells_version == version && cl_xw.p) {  // the offload counts senders per tile (h_senders): regenerate
        materialise_edges();  // them first, so the free memory and the edge arrays dropped below are the stored path's
        size_t f2 = 0, t2 = 0;
        CK(cudaMemGetInfo(&f2, &t2));
        free_b = f2;
      }
      // and counting the graph arrays a fully tiled plan frees before it allocates (plan): the receivers,
      // the sender transpose and per-system edges, and the senders and image shifts when they are regenerated
      drop = bytes(g.receiver) + bytes(g.send_edges32) + bytes(g.send_ptr) + bytes(g.sys_edges) + bytes(g.sys_edge_ptr);
      if (regen_mode != 0 && cells_version == version && g.internal_shifts && cl_xw.p)
        drop += bytes(g.sender) + bytes(g.ishp) + bytes(g.ish8) + bytes(g.ish32);
      avail = 0.85 * double(int64_t(free_b) + held + geo_held + drop);
      pick();
      if (!h_offload) drop = 0;  // no room in host memory: the fallback below as without the offload
    }
    // near the capacity limit: nothing fits under the margin, or only with the automatic host offload; and (W2,
    // grow_tiles) whenever the margin alone held the tiles under 32k rows: each tile costs about 1.9 ms of launches
    // and small GEMMs (12.0M atoms fitted 4k rows under the 15% margin, 2937 tiles, with 12 GiB to spare)
    const bool near = chosen == 1024 || (h_offload && h_mode < 0) || grow_tiles;
    if (near && N > chosen && chosen < (int64_t(1) << 15)) {
      chosen_fallback = true;
      // A system near the capacity limit. The estimate is conservative and small tiles are slow, so grow the tiles
      // while the extra need over the chosen size stays within a share (0.9, TM_TILE_GROW_SHARE) of what is left above
      // a 1 GiB reserve (near the limit the estimate is within a fraction of a GiB of the measured free memory).
      const int64_t from = chosen;
      const double raw = double(int64_t(free_b) + held + geo_held + drop);
      const double base = double(need_at(from));
      static const double reserve_gib = [] {  // TM_TILE_RESERVE_GB=2: the earlier reserve (A/B)
        const char* v = std::getenv("TM_TILE_RESERVE_GB");
        return v && *v ? std::atof(v) : 1.0;
      }();
      const double slack = tile_grow_share() * std::max(0.0, raw - base - reserve_gib * 1073741824.0);
      for (int64_t rows = int64_t(1) << 15; rows > from; rows >>= 1)
        if (rows < N && double(need_at(rows)) - base <= slack) {
          chosen = rows;
          break;
        }
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "tiles: near the limit; %lld rows grown to %lld (slack %.2f GiB)\n", (long long)from,
                (long long)chosen, slack / 1073741824.0);
    }
    tile_keep = keep0;
  }
  h_chosen = h_offload = h_offload && chosen > 0;
  key[0] = N;
  key[1] = Ne;
  key[2] = int64_t(grads);
  key[3] = int64_t(checkpoint);
  return chosen;
}

// Fixed tile rows (engine.tile_rows, or a domain's owned rows): offload when the tiled plan without it does not fit
// under choose_tile_rows' estimate and margin, and host memory has room (cuda_offload.cu).
bool CudaEngineImpl::choose_offload(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!grads || !rows || h_mode == 0) return false;
  if (h_mode == 1) return true;
  if (h_key[0] == N && h_key[1] == Ne && h_key[2] == rows && h_key[3] == int64_t(checkpoint)) return h_key_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("offload", free_b);
  const double avail = 0.85 * double(int64_t(free_b) + held);
  const uint32_t keep0 = tile_keep;
  const bool off0 = h_offload;
  tile_keep = 0;
  h_offload = false;
  const double need = double(tiled_need(N, Ne, grads, rows));
  h_key_chosen = false;
  if (need > avail) {
    h_offload = true;
    tiled_need(N, Ne, grads, rows);  // what the offload needs in host memory
    h_key_chosen = h_host_room(h_host_need);
  }
  h_offload = off0;
  tile_keep = keep0;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "host offload: %lld-row plan needs %.2f GiB of %.2f GiB -> %s\n", (long long)rows,
            need / 1073741824.0, avail / 1073741824.0, h_key_chosen ? "offload" : "no offload");
  h_key[0] = N;
  h_key[1] = Ne;
  h_key[2] = rows;
  h_key[3] = int64_t(checkpoint);
  return h_key_chosen;
}

// Untiled calls (W1): checkpoint when the untiled plan without it does not fit, with the margin and the
// estimate choose_tile_rows uses to decide whether to tile. Called with checkpoint = ckpt_user (false here).
int64_t CudaEngineImpl::lr_need_new(int64_t N) const {
  if (!lr) return 0;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  // the k-space geometry is held from the call before, so it is not in free memory either
  return std::max<int64_t>(0, (6 * N + 9 * g.S) * 8 - bytes(lr_pos) - bytes(g_pos) - bytes(g_strain));
}

// Whether the plan of an untiled call, with the choices made so far, runs its last layer in blocks
bool CudaEngineImpl::last_in_blocks(int64_t N, bool grads) {
  if (!grads || checkpoint) return false;
  plan(N, grads, 0, true);
  return last_dry;
}

bool CudaEngineImpl::choose_checkpoint(int64_t N, int64_t Ne, bool grads) {
  if (!grads || ckpt_mode == 0) return false;
  if (ckpt_mode == 1) return true;
  if (ckpt_key[0] == N && ckpt_key[1] == Ne && ckpt_key[2] == int64_t(grads)) return ckpt_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const int64_t fsz = int64_t(sizeof(fp));
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("checkpoint", free_b);
  const double avail = 0.85 * double(int64_t(free_b) + held - edges_missing(Ne));
  if (ckpt_key[0] != N || ckpt_key[2] != int64_t(grads)) ckpt_way = -1;
  const bool ck0 = checkpoint;
  checkpoint = false;
  int64_t untiled = 0;
  ckpt_chosen = !blocks_fit(
      [&] {
        const int64_t node = plan(N, grads, 0, true) * fsz;  // (first: sph_need reads its blocks)
        return untiled = node + sph_need(N, Ne, true) + Ne * (56 + 2 * fsz) + rex_need(*this, Ne) +
                         conv_loc_bytes(*this, Ne, grads) + zbl_dv_bytes(*this, N, Ne) + conv_gx_bytes(*this, N) +
                         lr_need_new(N);
      },
      avail, ckpt_way);
  checkpoint = ck0;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "checkpoint: untiled plan needs %.2f GiB of %.2f GiB -> %s\n", untiled / 1073741824.0,
            avail / 1073741824.0, ckpt_chosen ? "checkpoint" : "keep");
  ckpt_key[0] = N;
  ckpt_key[1] = Ne;
  ckpt_key[2] = int64_t(grads);
  return ckpt_chosen;
}

// Per-edge dE/dH rows for the conv sender pass (TM_CONV_GHBUF, W3): calls with gradients and no checkpointing,
// from TM_CONV_GHBUF_MIN rows, when the plan of this call plus the rows fit under the choosers' 15% margin.
// Untiled: choose_checkpoint's estimate with all Ne rows, else with the rows of the largest receiver block of
// gh_chunk rows (the largest power of two from 2^20 down to 4096 that fits, plus 36 B/edge for the block sender
// lists and their build; with sender_chunk_rows set, its blocks). Tiled: tiled_need for the chosen tiles (keep,
// lazy lists, geometry as chosen) and the largest tile's edges, only away from the capacity limit (not when the
// tile size was a fallback or grown from the headroom: those tiles and the regrow from the measured free memory
// take that room). Called after the tile, checkpoint and trade-off choices, which never count the buffer, so
// capacity is unchanged: without the room the call runs the sender kernels as before. Sets gh_rows, gh_chunk.
bool CudaEngineImpl::choose_ghbuf(int64_t N, int64_t Ne, bool grads) {
  const int64_t rows = active_tile_rows;
  const bool rp = row_ptr_h.size() == size_t(N + 1);
  auto block_edges = [&](int64_t R) {  // edges of the largest block of R receivers
    if (!rp || R <= 0 || R >= N) return Ne;
    int64_t m = 0;
    for (int64_t n = 0; n < N; n += R) m = std::max(m, row_ptr_h[size_t(std::min(N, n + R))] - row_ptr_h[size_t(n)]);
    return m;
  };
  auto sub_edges = [&](int64_t R) {  // edges of the largest block of R receivers counted from each tile's first row
    int64_t m = 0;
    for (int64_t t0 = 0; t0 < N; t0 += rows)
      for (int64_t n = t0; n < std::min(N, t0 + rows); n += R)
        m = std::max(m, row_ptr_h[size_t(std::min({N, t0 + rows, n + R}))] - row_ptr_h[size_t(n)]);
    return m;
  };
  const int64_t user_chunk = !rows && sender_chunk > 0 && N > sender_chunk ? sender_chunk : 0;
  gh_chunk = 0;
  gh_rows = rows ? tile_max_edges : user_chunk ? block_edges(user_chunk) : Ne;
  if (gh_mode == 0 || !grads || gh_cols <= 0 || checkpoint || Ne <= 0 || gh_rows <= 0) return false;
  // untiled calls add dE/dH with atomics (default): no rows; but not with the halo overlap or its order, which
  // run the layers in segments (the conv's atomic pass needs the whole graph), so those keep the rows
  if (!rows && conv_atomic_on() && !(halo.on && hx > 0)) return false;
  // nor in fp64 where every conv takes the fixed-point receiver pass (#766: gx_plan, set by compute for this call)
  if (!rows && gx_plan) return false;
  if (tile_ga) return false;  // nor in tiles that add them so too
  if (rows && chosen_fallback) return false;  // near the limit: the tiles take the headroom (grow_tiles, regrow)
  // TM_CONV_GHBUF_SUB=R (tests, A/B): tiled calls always run in receiver blocks of R rows inside each tile
  const int64_t sub_force = [] {  // (read per call: the tests set it)
    const char* v = std::getenv("TM_CONV_GHBUF_SUB");
    return v && *v ? std::atoll(v) : int64_t(0);
  }();
  if (rows && sub_force > 0 && sub_force < rows && rp && !user_chunk) {
    gh_chunk = sub_force;
    gh_rows = sub_edges(sub_force);
    return true;
  }
  if (gh_mode == 1) return true;
  static const int64_t min_rows = [] {
    const char* v = std::getenv("TM_CONV_GHBUF_MIN");
    return v && *v ? std::atoll(v) : int64_t(0);
  }();
  if (N < min_rows) return false;
  const int64_t key[7] = {N, Ne, int64_t(grads), rows, int64_t(tile_keep), int64_t(lazy_lists) + 2 * int64_t(geo_off),
                          user_chunk};
  if (std::equal(key, key + 7, gh_key)) {
    gh_chunk = gh_chunk_chosen;
    gh_rows = gh_rows_chosen;
    return gh_chosen;
  }
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const int64_t fsz = int64_t(sizeof(fp));
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("ghbuf", free_b, !rows);
  const double avail = 0.85 * double(int64_t(free_b) + held);
  gh_room = int64_t(free_b) + held;  // reported (memory_report: conv_gh_room)
  const int64_t node = rows ? 0 : plan(N, grads, 0, true) * fsz;  // (first: sph_need reads its blocks)
  const int64_t need = rows ? tiled_need(N, Ne, grads, rows)
                            : node + sph_need(N, Ne, true) + Ne * (56 + 2 * fsz) + rex_need(*this, Ne) +
                                  conv_loc_bytes(*this, Ne, grads) + zbl_dv_bytes(*this, N, Ne) + conv_gx_bytes(*this, N);
  gh_chosen = double(need + gh_rows * gh_cols * fsz) <= avail;
  if (!gh_chosen && !rows && !user_chunk && rp) {  // receiver blocks: one block's rows at a time
    for (int64_t R = int64_t(1) << 20; R >= 4096 && !gh_chosen; R >>= 1) {
      if (R >= N) continue;
      const int64_t m = block_edges(R);
      if (double(need + 36 * Ne + m * gh_cols * fsz) <= avail) {
        gh_chosen = true;
        gh_chunk = R;
        gh_rows = m;
      }
    }
  }
  if (!gh_chosen && rows && !user_chunk && rp) {  // receiver blocks inside each tile (per-block sender lists, gh_sub_build)
    // blocks of R rows from the tile's start (R divides the tile rows, so the blocks are the same in every tile)
    // with the block lists' scratch (64 B per tile edge: sorted list, keys, flags, scan, CUB temporaries)
    for (int64_t R = rows >> 1; R >= 2048 && !gh_chosen; R >>= 1) {
      const int64_t m = sub_edges(R);
      if (double(need + 64 * tile_max_edges + m * gh_cols * fsz) <= avail) {
        gh_chosen = true;
        gh_chunk = R;
        gh_rows = m;
      }
    }
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "conv gh buffer: %.2f GiB (%lld edges%s) beside a%s plan of %.2f GiB, %.2f GiB available -> %s\n",
            double(gh_rows * gh_cols * fsz) / 1073741824.0, (long long)gh_rows,
            gh_chunk ? (", blocks of " + std::to_string(gh_chunk) + " rows").c_str() : "", rows ? " tiled" : "n untiled",
            need / 1073741824.0, avail / 1073741824.0, gh_chosen ? "on" : "off");
  std::copy(key, key + 7, gh_key);
  gh_chunk_chosen = gh_chunk;
  gh_rows_chosen = gh_rows;
  return gh_chosen;
}

int64_t CudaEngineImpl::tiled_need(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  const int64_t nY = values[size_t(Y_id)].cols, fsz = int64_t(sizeof(fp));
  const int64_t per_row_edges = N ? (Ne + N - 1) / N : 0;
  const int64_t arena_elems = plan(N, grads, rows, true);
  const int64_t tile_edges = 2 * rows * per_row_edges;  // the largest tile, with room for uneven tiles
  // fully tiled: the per-atom force buffer unless forces go straight into the caller's array (f_int), the per-atom
  // virial unless the tiles sum per system (w_node; est_wnode_free, set by choose_tile_rows) and the tile's virials
  const int64_t geo =
      geo_tiled ? N * ((est_f_given ? 0 : 24) + (est_wnode_free ? 0 : 72)) + 72 * rows : Ne * (56 + 2 * fsz);
  // the exact radial MLP's per-edge weights: per view of the tile's edges (TM_REX_VIEW), else graph-sized
  // whatever the tiles (rex_need)
  return arena_elems * fsz + tile_edges * (nY * fsz * (grads ? 2 : 1) + 56 + fsz) + geo +
         (y_tiled ? 0 : Ne * nY * fsz * (grads ? 2 : 1)) +
         (rex_view_on() ? rex_view_need(*this, Ne, tile_edges) : rex_need(*this, Ne)) + conv_loc_bytes(*this, tile_edges) +
         h_aux_need + lr_need_new(N);  // (h_aux_need: 0 without the host offload; lr_need_new: 0 without polar ops)
}

// Regenerate once (TM_REGEN_ONCE, on by default round 2): after the keep, geometry and host-keep choices,
// materialise a counts-only graph's edges for this call (5 bytes per edge: senders and packed image shifts) instead of
// regenerating them in each of the four passes, when the plan as chosen, the edges, the next call's counts-only
// neighbour search (model._COUNTS_SEARCH_BYTES_PER_ATOM, 300 bytes per atom, so compute() keeps the workspace beside
// it) and a 3 GiB reserve fit in free device memory plus what the engine holds. Never with the host offload (memory is
// short then) or a graph of 2^31 edges or more.
// Whether the edges of a counts-only graph fit materialised beside the plan with the current tile_keep (the estimate
// of choose_regen_once, also used by choose_keep under TM_KEEP_REGEN): the plan, the edges (5 bytes each), the next
// call's counts-only search (300 bytes per atom) and a 3 GiB reserve within room = free + held, and the conv's
// per-edge dE/dH rows of the largest tile beside them under choose_ghbuf's 15% margin.
bool CudaEngineImpl::regen_once_fits(int64_t N, int64_t Ne, bool grads, int64_t rows, double room, bool debug) {
  const double plan_need = double(tiled_need(N, Ne, grads, rows));
  const double edges = 5.0 * double(Ne) * 1.04;
  const double need = plan_need + edges + 300.0 * double(N) + 3.0 * 1073741824.0;
  // the conv's per-edge dE/dH rows of a whole tile (choose_ghbuf, decided later under its 15% margin) must still fit
  // beside the materialised edges: the gH buffer in receiver blocks, or none, is slower than the regeneration saves
  int64_t max_e = 0;  // edges of the largest tile
  if (row_ptr_h.size() == size_t(N + 1))
    for (int64_t n = 0; n < N; n += rows) max_e = std::max(max_e, row_ptr_h[size_t(std::min(N, n + rows))] - row_ptr_h[size_t(n)]);
  const double gh = gh_mode != 0 && gh_cols > 0 && !tile_ga ? double(max_e) * double(gh_cols) * sizeof(fp) : 0.0;
  const bool gh_ok = gh == 0 || plan_need + gh <= 0.85 * (room - edges);
  const bool on = need <= room && gh_ok;
  if (debug)
    fprintf(stderr, "regen once: plan %.2f + edges %.2f + next search %.2f + 3 GiB = %.2f GiB of %.2f GiB; whole-tile gh "
            "rows %.2f GiB fit beside %d -> %s\n",
            plan_need / 1073741824.0, edges / 1073741824.0, 300.0 * double(N) / 1073741824.0, need / 1073741824.0,
            room / 1073741824.0, gh / 1073741824.0, int(gh_ok), on ? "materialise" : "regenerate per pass");
  return on;
}

// regenerate once is possible at all this call (its mode, a tiled call with gradients, no host offload, int32 edge ids;
// beyond them the tiles regenerate their edges)
bool CudaEngineImpl::regen_once_possible(int64_t Ne, bool grads, int64_t rows) const {
  return regen_once_mode != 0 && rows && grads && !h_offload && Ne < (int64_t(1) << 31);
}

int64_t CudaEngineImpl::made_edges_held() const {
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  if (!regen_want || !g.counts_built || g.counts_only) return 0;
  return bytes(g.sender) + bytes(g.ishp) + bytes(g.ish8) + bytes(g.ish32);
}

bool CudaEngineImpl::choose_regen_once(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (regen_once_mode == 0 || !rows || !grads) return false;
  if (regen_once_mode == 2) return true;
  if (!regen_once_possible(Ne, grads, rows)) return false;
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("regen once", free_b) + made_edges_held();
  return regen_once_fits(N, Ne, grads, rows, double(int64_t(free_b) + held), env_flag("TM_DEBUG"));
}

// Device keep (TM_TILE_DEV_KEEP, on by default round 2): the bytes of device memory the host keep's left-over
// tiles may take (hk_select picks the tiles): free device memory plus what the engine holds, minus the plan as chosen,
// the conv's per-edge dE/dH rows of the largest tile (choose_ghbuf decides them later and must still find their room),
// the next call's counts-only neighbour search (300 bytes per atom) and a 3 GiB reserve. Called after
// choose_regen_once, whose materialised edges are already allocated.
int64_t CudaEngineImpl::choose_hk_dev(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (hk_dev_mode == 0 || !hk_plan || !rows || !grads || h_offload || halo.on) return 0;
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("device keep", free_b);
  const double plan_need = double(tiled_need(N, Ne, grads, rows));
  int64_t max_e = 0;  // edges of the largest tile
  if (row_ptr_h.size() == size_t(N + 1))
    for (int64_t n = 0; n < N; n += rows) max_e = std::max(max_e, row_ptr_h[size_t(std::min(N, n + rows))] - row_ptr_h[size_t(n)]);
  const double gh = gh_mode != 0 && gh_cols > 0 && !tile_ga ? double(max_e) * double(gh_cols) * sizeof(fp) : 0.0;
  const double room = double(int64_t(free_b) + held);
  const double budget = room - plan_need - gh - 300.0 * double(N) - 3.0 * 1073741824.0;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tile device keep: room %.2f GiB - plan %.2f - gh rows %.2f - next search %.2f - 3 GiB -> budget %.2f GiB\n",
            room / 1073741824.0, plan_need / 1073741824.0, gh / 1073741824.0, 300.0 * double(N) / 1073741824.0,
            budget / 1073741824.0);
  return budget > 0 ? int64_t(budget) : 0;
}

bool CudaEngineImpl::choose_geo(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!rows) return false;
  if (geo_mode >= 0) return geo_mode == 0;
  // Tiles are there to save memory, and the geometry of the whole graph saves only 3 to 4% of a call for 16 KB (fp32) or
  // 26 KB (fp64) per atom (MACE-MPA-0, SrTiO3). The room left decides for a domain whose owned rows are one tile (or its
  // interior rows are, TM_HALO_OVERLAP).
  if (rows < tile_cover() && !(halo.on && g.split3 && rows == g.n_interior)) return false;
  if (lazy_lists) return false;  // memory is short already
  if (geo_key[0] == N && geo_key[1] == Ne && geo_key[2] == int64_t(grads) && geo_key[3] == rows &&
      geo_key[4] == int64_t(checkpoint) && geo_key[5] == int64_t(tile_keep))
    return geo_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("geo", free_b);
  const double avail = 0.85 * double(int64_t(free_b) + held);
  const bool off0 = geo_off;
  geo_off = true;
  const double need = double(tiled_need(N, Ne, grads, rows));
  geo_off = off0;
  geo_chosen = need <= avail;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tile geometry: graph-sized plan needs %.2f GiB of %.2f GiB -> %s\n", need / 1073741824.0,
            avail / 1073741824.0, geo_chosen ? "graph-sized" : "per tile");
  geo_key[0] = N;
  geo_key[1] = Ne;
  geo_key[2] = int64_t(grads);
  geo_key[3] = rows;
  geo_key[4] = int64_t(checkpoint);
  geo_key[5] = int64_t(tile_keep);
  return geo_chosen;
}

// Lazy tile sender lists: forced, or (automatic) when the plan with every tile's sender lists kept would
// not fit with a 2 GiB reserve. The lists take 4 bytes per edge plus 12 per sender and tile (a sender appears
// in about two tiles). Tiles without lists (tiles_atomic) count none, and being short of memory then only decides
// whether the edges are regenerated.
bool CudaEngineImpl::choose_lazy(int64_t N, int64_t Ne, bool grads, int64_t rows, bool quiet) {
  if (!rows || !grads) return false;
  if (lazy_mode >= 0) return lazy_mode == 1;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held(quiet ? nullptr : "lazy", free_b);
  const uint32_t keep0 = tile_keep;
  tile_keep = 0;
  const double lists = tiles_atomic(rows) ? 0.0 : 4.0 * double(Ne) + 24.0 * double(N);
  const double need = double(tiled_need(N, Ne, grads, rows)) + lists;
  tile_keep = keep0;
  const double room = double(int64_t(free_b) + held) - double(int64_t(2) << 30);
  if (env_flag("TM_DEBUG") && !quiet)
    fprintf(stderr, "tile lists: plan with kept lists needs %.2f GiB of %.2f GiB -> %s\n", need / 1073741824.0,
            room / 1073741824.0, need > room ? "built per tile" : "kept");
  return need > room;
}

// The first layer's basis found no room beside a domain's rows at once (basis_now). It saves more time than keeping the
// layer's values does, so the next calls replay the layer instead, unless the basis finds no room beside that either.
void CudaEngineImpl::keep_less(int value) {
  if (keep_short == -2 || (keep_short >= 0 && keep_short != value)) return;
  keep_short = keep_short == value ? -2 : value;
  keep_short_rows = g.N;
  keep_key[0] = -1;
}

uint32_t CudaEngineImpl::choose_keep(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!grads || !rows) return 0;
  if (keep_mode >= 0) return keep_mode == 1 ? ~0u : 0u;
  if (keep_key[0] == N && keep_key[1] == Ne && keep_key[2] == int64_t(grads) && keep_key[3] == rows &&
      keep_key[4] == int64_t(checkpoint) && keep_key[5] == int64_t(regen_want && g.counts_built))
    return keep_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("keep", free_b) + made_edges_held();
  // the dry-run estimate matches the real peak to about 0.1 GiB (MACE-OFF23 small, 5.18M atoms): a fixed reserve
  // of 3 GiB or 5% instead of 15%, which made 5.18M atoms replay a layer that fitted
  const double total_room = double(int64_t(free_b) + held);
  const double avail = total_room - std::max(3.0 * 1073741824.0, 0.05 * total_room);
  // every layer if that fits, else the most layers that fit (least memory among equals), else none.
  // TM_KEEP_REGEN: when this call would regenerate a counts-only graph's edges in every pass, a mask
  // that still leaves room to materialise them once (regen_once_fits, the estimate choose_regen_once applies after
  // the host keep) wins over one with more kept layers that does not: at 2.16M atoms keeping both layers (62 GiB)
  // pushed out the edges and the whole-tile gH rows, and the regeneration cost more than replaying layer 0 from the
  // host keep saved (L-BFGS 4.90 -> 5.30 s per evaluation).
  static const bool keep_regen = env_on("TM_KEEP_REGEN");
  const bool weigh_regen = keep_regen && regen_want && g.counts_built && regen_once_mode == 1 &&
                           regen_once_possible(Ne, grads, rows);
  if (std::llabs(keep_short_rows - rows) * 20 > rows) keep_short = -1;  // (a list moves few atoms between domains)
  tile_keep = 0;
  tiled_need(N, Ne, grads, rows);  // segment count
  const int nseg = std::min<int>(int(tsegs.size()), 16);
  uint32_t leave = 0;  // layers that replay for the room of their basis (keep_less)
  for (int k = 0; k < nseg; ++k)
    if (const auto& l = tsegs[size_t(k)].local; std::find(l.begin(), l.end(), keep_short) != l.end()) leave |= 1u << k;
  if (keep_chosen & leave) {
    arena = DBuf<fp>();  // (holds the layer's values, and would not shrink)
    plan_key[0] = -1;
    stale_graph();
  }
  keep_chosen = 0;
  int best_bits = 0;
  double best_need = 0;
  bool best_regen = weigh_regen && regen_once_fits(N, Ne, grads, rows, total_room, false);  // (mask 0)
  for (uint32_t m = 1; m < (1u << nseg); ++m) {
    const int bits = __builtin_popcount(m);
    if ((m & leave) || (!weigh_regen && bits < best_bits)) continue;
    tile_keep = m;
    const double need = double(tiled_need(N, Ne, grads, rows));
    if (need > avail) continue;
    const bool regen = weigh_regen && regen_once_fits(N, Ne, grads, rows, total_room, false);
    if ((regen && !best_regen) || (regen == best_regen && (bits > best_bits || (bits == best_bits && need < best_need)))) {
      keep_chosen = m;
      best_bits = bits;
      best_need = need;
      best_regen = regen;
    }
  }
  if (env_flag("TM_DEBUG")) {
    tile_keep = ~0u;
    fprintf(stderr, "tile keep: keeping every layer needs %.2f GiB of %.2f GiB (free + held %.2f) -> mask %u%s%s\n",
            double(tiled_need(N, Ne, grads, rows)) / 1073741824.0, avail / 1073741824.0, total_room / 1073741824.0,
            keep_chosen, weigh_regen ? (best_regen ? " (regenerate-once fits)" : " (regenerate per pass)") : "",
            leave ? " (room for the first layer's basis)" : "");
  }
  tile_keep = 0;
  keep_key[0] = N;
  keep_key[1] = Ne;
  keep_key[2] = int64_t(grads);
  keep_key[3] = rows;
  keep_key[4] = int64_t(checkpoint);
  keep_key[5] = int64_t(regen_want && g.counts_built);
  return keep_chosen;
}

}  // namespace turbomace

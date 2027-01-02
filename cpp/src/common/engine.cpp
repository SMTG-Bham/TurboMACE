#include "turbomace/engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>

#include "../arena_plan.hpp"
#include "../halo_schedule.hpp"
#include "../graph_metadata.hpp"
#include "lanes.hpp"
#include "turbomace/env.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "turbomace/parallel.hpp"
#include "turbomace/thread_pool.hpp"
#include "turbomace/subnormal.hpp"

namespace turbomace {


TM_PREC_BEGIN
#ifdef TM_LANES
namespace {
constexpr int kLanes = 64 / sizeof(real);  // edges at a time
typedef Lanes<real, kLanes> EdgeLanes;
// Y of edges [e, e + m), m <= kLanes: its rows, and r in real precision. c0, c1, c2: the coordinates in the harmonics'
// frame.
__attribute__((noinline)) void harmonics(int L, int64_t nY, const int* c, const double* vec, const double* r, int m,
                                         real* Y, real* r_out) {
  alignas(64) real u[3][kLanes] = {}, out[(sph::kMaxL + 1) * (sph::kMaxL + 1)][kLanes];
  for (int j = 0; j < m; ++j) {
    const double inv = r[j] > 0 ? 1.0 / r[j] : 0.0;
    for (int k = 0; k < 3; ++k) u[k][j] = real(vec[3 * j + c[k]] * inv);
    r_out[j] = real(r[j]);
  }
  EdgeLanes y[(sph::kMaxL + 1) * (sph::kMaxL + 1)];
  sph::eval<EdgeLanes>(L, EdgeLanes::load(u[0]), EdgeLanes::load(u[1]), EdgeLanes::load(u[2]), y);
  for (int64_t k = 0; k < nY; ++k) y[k].store(out[k]);
  for (int j = 0; j < m; ++j)
    for (int64_t k = 0; k < nY; ++k) Y[j * nY + k] = out[k][j];
}
// dE/dvec of edges [e, e + m), m <= kLanes, from dE/dY and dE/dr, summed in double
__attribute__((noinline)) void edge_gradients(int L, int64_t nY, const int* c, const double* vec, const double* r, int m,
                                              const real* gY, const real* gr, double* out) {
  constexpr int D = 8, P = kLanes / D;
  typedef Lanes<double, D> Wide;
  typedef real half __attribute__((vector_size(D * sizeof(real)), aligned(sizeof(real)), may_alias));
  const auto wide = [](const real* p) __attribute__((always_inline)) {
    Wide w;
    w.v = __builtin_convertvector(*reinterpret_cast<const half*>(p), typename Wide::vec);
    return w;
  };
  alignas(64) real u[4][kLanes] = {}, gy[kLanes], gx[3][kLanes];
  alignas(64) double unit[3][kLanes] = {}, rr[kLanes] = {}, o[3][kLanes];
  for (int j = 0; j < m; ++j) {
    const double inv = r[j] > 0 ? 1.0 / r[j] : 0.0;
    for (int k = 0; k < 3; ++k) unit[k][j] = vec[3 * j + c[k]] * inv, u[k][j] = real(unit[k][j]);
    u[3][j] = real(inv);
    rr[j] = r[j] > 0 ? double(gr[j]) : 0.0;
  }
  EdgeLanes y[(sph::kMaxL + 1) * (sph::kMaxL + 1)], G[3 * (sph::kMaxL + 1) * (sph::kMaxL + 1)];
  sph::eval_grad<EdgeLanes>(L, EdgeLanes::load(u[0]), EdgeLanes::load(u[1]), EdgeLanes::load(u[2]),
                            EdgeLanes::load(u[3]), y, G);
  Wide s[3][P];
  for (int k = 0; k < 3; ++k)
    for (int p = 0; p < P; ++p) s[k][p] = Wide::load(rr + p * D) * Wide::load(unit[k] + p * D);
  for (int j = m; j < kLanes; ++j) gy[j] = 0;
  for (int64_t q = 0; q < nY; ++q) {
    for (int j = 0; j < m; ++j) gy[j] = gY[j * nY + q];
    for (int k = 0; k < 3; ++k) G[3 * q + k].store(gx[k]);
    for (int p = 0; p < P; ++p) {
      const Wide w = wide(gy + p * D);
      for (int k = 0; k < 3; ++k) s[k][p] += w * wide(gx[k] + p * D);
    }
  }
  for (int k = 0; k < 3; ++k)
    for (int p = 0; p < P; ++p) s[k][p].store(o[k] + p * D);
  for (int j = 0; j < m; ++j)
    for (int k = 0; k < 3; ++k) out[3 * j + c[k]] = o[k][j];
}
}  // namespace
#endif
Engine::Engine(int n_values, int n_elements_, int sh_lmax_, double r_max_)
    : sh_lmax(sh_lmax_), r_max(r_max_), n_elements(n_elements_), values(n_values) {
  if (sh_lmax > sph::kMaxL) throw std::runtime_error("sh_lmax above generated maximum");
  blas::check_provider();
  reachable_tables = std::is_same_v<real, double> && env_flag("TM_TABLE_REACH");
  Y_id = 0;
  r_id = 1;
  E_id = 2;
  values[Y_id].kind = Kind::Edge;
  values[Y_id].cols = int64_t(sh_lmax + 1) * (sh_lmax + 1);
  values[Y_id].needs_grad = true;
  values[r_id].kind = Kind::Edge;
  values[r_id].cols = 1;
  values[r_id].needs_grad = true;
}

// Subnormal parameters (subnormal.hpp): by default every real-valued parameter with
// 0 < |x| < numeric_limits<real>::min() is set to zero before the op is built (MACE-MPA-0 medium fp64: the msg1
// forward ~12x faster on x86). TM_FLUSH_SUBNORMAL=0 keeps the values as stored (A/B) and, when some of them stay
// subnormal in this precision (fp32: those a float cast does not already make zero), records one notice with the
// count and the switch. The CUDA, HIP and Metal engines do the same in their add_op.
void Engine::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  undo_folds();
  Params q;
  int64_t kept = 0;
  std::unique_ptr<Op> op;
  if (flush_subnormal_params<real>(p, q, kept)) {
    op = make_op(kind, std::move(in), out, q);
  } else {
    op = make_op(kind, std::move(in), out, p);
    note_subnormal_params<real>(notices, subnormal_params_, kept);
  }
  op->declare(*this);
  bool ng = false;
  for (int i : op->in) ng = ng || values.at(i).needs_grad;
  values.at(op->out).needs_grad = values.at(op->out).needs_grad || ng;
  if (first_conv_ == size_t(-1) && op->name() == "conv") first_conv_ = ops.size();
  ops.push_back(std::move(op));
  prepared = false;
  plan_.N = -1;  // replan
  fusions_linked_ = false;
}

void Engine::add_output(int id) {
  if (values.at(size_t(id)).kind == Kind::Edge) throw std::invalid_argument("add_output: not a node value");
  if (std::find(out_values.begin(), out_values.end(), id) != out_values.end()) return;
  out_values.push_back(id);
  plan_.N = -1;  // replan
  fusions_linked_ = false;
}

void Engine::node_output(int id, double* out, const std::vector<int>& cols) const {
  if (std::find(out_values.begin(), out_values.end(), id) == out_values.end())
    throw std::invalid_argument("node_output: value " + std::to_string(id) + " is not an output (add_output)");
  const Value& v = values.at(size_t(id));
  const int64_t N = int64_t(node_perm.size()), w = v.width();
  if (!outputs_ready || int64_t(v.data.size()) != N * w)
    throw std::runtime_error("node_output: no values (no call since the last graph change or release_workspace)");
  std::vector<int64_t> base, stride;  // output column c is d[base[c] + j * stride[c]] for internal node j
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, w, N, cols, base, stride);
  const int64_t nc = int64_t(base.size());
  const real* d = v.data.data();
  TM_PARALLEL_FOR
  for (int64_t j = 0; j < N; ++j)
    for (int64_t c = 0; c < nc; ++c) out[node_perm[size_t(j)] * nc + c] = double(d[base[size_t(c)] + j * stride[size_t(c)]]);
}

void Engine::node_output_rows(int id, real* out, int64_t m, const int64_t* rows) const {
  if (std::find(out_values.begin(), out_values.end(), id) == out_values.end())
    throw std::invalid_argument("node_output_rows: value " + std::to_string(id) + " is not an output (add_output)");
  const Value& v = values.at(size_t(id));
  const int64_t N = int64_t(node_perm.size()), w = v.width();
  if (!outputs_ready || int64_t(v.data.size()) != N * w)
    throw std::runtime_error("node_output_rows: no values (no call since the last graph change or release_workspace)");
  for (int64_t j = 0; j < N; ++j)
    if (rows[j] >= m) throw std::out_of_range("node_output_rows: no row " + std::to_string(rows[j]));
  const real* d = v.data.data();
  TM_PARALLEL_FOR
  for (int64_t j = 0; j < N; ++j) {
    const int64_t r = rows[node_perm[size_t(j)]];
    if (r < 0) continue;
    if (v.kind != Kind::NodeFeat) {
      std::copy(d + j * w, d + (j + 1) * w, out + r * w);
      continue;
    }
    for (size_t b = 0; b < v.ir.b.size(); ++b) {
      const int64_t bw = v.ir.block_dim(int(b)), off = v.ir.b[b].off;
      std::copy(d + N * off + j * bw, d + N * off + (j + 1) * bw, out + r * w + off);
    }
  }
}

void Engine::set_input_rows(int id, const real* v, int64_t m, const int64_t* rows, int64_t n,
                            std::shared_ptr<void> keep) {
  if (!v) {
    row_inputs.erase(id);
    return;
  }
  for (int64_t j = 0; j < n; ++j)
    if (rows[j] >= m) throw std::out_of_range("set_input_rows: no row " + std::to_string(rows[j]));
  row_inputs[id] = InputRows{v, rows, m, n, std::move(keep)};
}

void Engine::add_grad_output(int id) {
  if (values.at(size_t(id)).kind == Kind::Edge) throw std::invalid_argument("add_grad_output: not a node value");
  if (std::find(grad_out_values.begin(), grad_out_values.end(), id) != grad_out_values.end()) return;
  grad_out_values.push_back(id);
  plan_.N = -1;  // replan
}

void Engine::grad_system_sums(int id, int64_t S, double* out) const {
  if (std::find(grad_out_values.begin(), grad_out_values.end(), id) == grad_out_values.end())
    throw std::invalid_argument("grad_system_sums: value " + std::to_string(id) + " is not a gradient output");
  const Value& v = values.at(size_t(id));
  const int64_t N = int64_t(node_perm.size()), w = v.width();
  if (!outputs_ready || !v.needs_grad || int64_t(v.grad.size()) != N * w || int64_t(g.system.size()) != N)
    throw std::runtime_error("grad_system_sums: no gradient (the last call ran no backward pass)");
  std::vector<int64_t> base, stride;
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, w, N, {}, base, stride);
  std::fill(out, out + S * w, 0.0);
  const real* d = v.grad.data();
  for (int64_t j = 0; j < N; ++j) {  // serial in node order: deterministic
    const int64_t s = g.system[size_t(j)];
    if (s < 0 || s >= S) throw std::runtime_error("grad_system_sums: system index out of range");
    for (int64_t c = 0; c < w; ++c) out[s * w + c] += double(d[base[size_t(c)] + j * stride[size_t(c)]]);
  }
}

bool Engine::profile_env() {
  static const bool on = env_flag("TM_PROFILE");
  return on;
}

std::vector<std::string> Engine::op_names() const {
  std::vector<std::string> v;
  for (const auto& op : ops) v.push_back(op->name());
  return v;
}

void Engine::set_present_elements(const std::vector<int32_t>& els) {
  std::vector<int32_t> sorted = els;
  std::sort(sorted.begin(), sorted.end());
  if (prepared && sorted == present) return;  // same set: keep the spline tables
  present = std::move(sorted);
  prepared = false;
}



void Engine::set_halo(const std::vector<int64_t>& send_off, const int32_t* send_rows,
                      const std::vector<int64_t>& recv_off, const int32_t* recv_rows, int64_t max_cols,
                      HaloFn callback) {
  if (send_off.empty() || recv_off.size() != send_off.size())
    throw std::invalid_argument("set_halo: send_off and recv_off need one prefix offset per peer plus one");
  for (size_t p = 0; p + 1 < send_off.size(); ++p)
    if (send_off[p + 1] < send_off[p] || recv_off[p + 1] < recv_off[p] || send_off[0] != 0 || recv_off[0] != 0)
      throw std::invalid_argument("set_halo: offsets must start at 0 and not decrease");
  if (max_cols < 0) throw std::invalid_argument("set_halo: max_cols must be nonnegative");
  Halo h;
  h.send_off = send_off;
  h.recv_off = recv_off;
  h.send_user.assign(send_rows, send_rows + send_off.back());
  h.recv_user.assign(recv_rows, recv_rows + recv_off.back());
  h.max_cols = max_cols;
  h.cb = std::move(callback);
  h.on = true;
  const bool same_rows = split_built && h.recv_user == split_rows;
  halo = std::move(h);
  // the ghost rows decide the node order (skip_ghosts): rebuild on the next compute unless the graph's order holds
  const bool want = skip_ghosts();
  if (want != split_built || (want && !same_rows)) graph_version = -1;
}

int64_t Engine::halo_width() const {
  return detail::halo_width(
      ops.size(), [&](size_t i) { return halo_values(i, true); }, [&](int v) { return values[size_t(v)].width(); });
}

std::vector<int> Engine::halo_values(size_t op, bool any) const {
  if (!any && !halo.on) return {};
  return detail::halo_values(ops, op, [](const Op& value) { return value.name(); });
}

void Engine::halo_map() {
  if (halo.mapped_version == graph_version && halo.mapped_N == g.N && graph_version >= 0) return;
  const int64_t N = g.N;
  auto map = [&](const std::vector<int32_t>& user, std::vector<int64_t>& out) {
    out.resize(user.size());
    for (size_t k = 0; k < user.size(); ++k) {
      if (user[k] < 0 || user[k] >= N) throw std::out_of_range("halo row " + std::to_string(user[k]) + " out of range");
      out[k] = node_inv[size_t(user[k])];
    }
  };
  map(halo.send_user, halo.send_idx);
  map(halo.recv_user, halo.recv_idx);
  halo.ghost.assign(size_t(N), 0);
  for (int64_t r : halo.recv_idx) halo.ghost[size_t(r)] = 1;
  // for the parallel exchange: distinct ghost rows, and the send slots of each distinct owned row in
  // ascending order (a counting sort by row keeps k ascending within a row)
  halo.recv_uniq.clear();
  for (int64_t r = 0; r < N; ++r)
    if (halo.ghost[size_t(r)]) halo.recv_uniq.push_back(r);
  {
    std::vector<int64_t> cnt(size_t(N) + 1, 0);
    for (int64_t s : halo.send_idx) ++cnt[size_t(s) + 1];
    halo.own_row.clear();
    halo.own_ptr.assign(1, 0);
    for (int64_t r = 0; r < N; ++r)
      if (cnt[size_t(r) + 1]) {
        halo.own_row.push_back(r);
        halo.own_ptr.push_back(halo.own_ptr.back() + cnt[size_t(r) + 1]);
      }
    for (int64_t r = 0; r < N; ++r) cnt[size_t(r) + 1] += cnt[size_t(r)];
    halo.own_k.assign(halo.send_idx.size(), 0);
    for (size_t k = 0; k < halo.send_idx.size(); ++k) halo.own_k[size_t(cnt[size_t(halo.send_idx[k])]++)] = int64_t(k);
  }
  halo.mapped_version = graph_version;
  halo.mapped_N = N;
}

namespace {
// TM_HALO_OVW=0: no first-writer overwrite at all while a halo is set (every gradient zeroed).
// Default: overwrite where no one reads the ghost rows the first writer leaves unwritten (Engine::plan).
bool halo_ovw() {
  static const bool on = env_on("TM_HALO_OVW");
  return on;
}
}  // namespace

void Engine::halo_exchange(int v, bool reverse) {
  Value& d = values[size_t(v)];
  std::vector<int64_t> off, dim, cum;  // per irreps block: offset (x N), row width, first column
  int64_t width = 0;
  if (d.kind == Kind::NodeFeat) {
    for (size_t k = 0; k < d.ir.b.size(); ++k) {
      off.push_back(d.ir.b[k].off);
      dim.push_back(d.ir.block_dim(int(k)));
      cum.push_back(width);
      width += dim.back();
    }
  } else {
    off = {0};
    dim = {d.cols};
    cum = {0};
    width = d.cols;
  }
  const int64_t N = g.N, ns = halo.send_off.back(), nr = halo.recv_off.back();
  const int64_t chunk = halo.max_cols > 0 ? std::min(width, halo.max_cols) : width;
  const size_t cap = size_t(std::max<int64_t>({ns, nr, 1}) * std::max<int64_t>(chunk, 1));
  if (halo.sendbuf.size() < cap) halo.sendbuf.resize(cap);
  if (halo.recvbuf.size() < cap) halo.recvbuf.resize(cap);
  real* src = reverse ? d.grad.data() : d.data.data();
  if (detail::halo_par()) {  // every pass in parallel; each element written by one task, sums in the serial order
    std::vector<int64_t> cb(static_cast<size_t>(chunk)), cd(static_cast<size_t>(chunk));  // column base, row stride
    const int64_t nu = int64_t(halo.recv_uniq.size()), no = int64_t(halo.own_row.size());
    for (int64_t q0 = 0; q0 < width; q0 += chunk) {
      const int64_t cw = std::min(chunk, width - q0);
      for (int64_t q = 0, b = 0; q < cw; ++q) {
        while (b + 1 < int64_t(off.size()) && q0 + q >= cum[size_t(b) + 1]) ++b;
        cb[size_t(q)] = N * off[size_t(b)] + (q0 + q - cum[size_t(b)]);
        cd[size_t(q)] = dim[size_t(b)];
      }
      const int64_t* cbp = cb.data();
      const int64_t* cdp = cd.data();
      real* sb = halo.sendbuf.data();
      real* rb = halo.recvbuf.data();
      const int64_t* si = halo.send_idx.data();
      const int64_t* ri = halo.recv_idx.data();
      if (!reverse) {  // owned rows to the ranks that hold them as ghosts; ghost rows from their owners
        TM_PARALLEL_FOR
        for (int64_t k = 0; k < ns; ++k)
          for (int64_t q = 0; q < cw; ++q) sb[k * cw + q] = src[cbp[q] + si[k] * cdp[q]];
        halo.cb(0, cw, sb, rb);
        TM_PARALLEL_FOR  // a ghost row is filled once per peer that lists it, with the same owner value
        for (int64_t k = 0; k < nr; ++k)
          for (int64_t q = 0; q < cw; ++q) src[cbp[q] + ri[k] * cdp[q]] = rb[k * cw + q];
      } else {  // ghost rows' gradients back to their owners
        TM_PARALLEL_FOR
        for (int64_t k = 0; k < nr; ++k)
          for (int64_t q = 0; q < cw; ++q) sb[k * cw + q] = src[cbp[q] + ri[k] * cdp[q]];
        const int64_t* gu = halo.recv_uniq.data();
        TM_PARALLEL_FOR  // zeroed after packing, once per distinct ghost row
        for (int64_t j = 0; j < nu; ++j)
          for (int64_t q = 0; q < cw; ++q) src[cbp[q] + gu[j] * cdp[q]] = real(0);
        halo.cb(1, cw, sb, rb);
        const int64_t* orow = halo.own_row.data();
        const int64_t* optr = halo.own_ptr.data();
        const int64_t* ok = halo.own_k.data();
        TM_PARALLEL_FOR  // per distinct owned row, its additions in ascending slot (peer) order, as the serial loop
        for (int64_t j = 0; j < no; ++j) {
          const int64_t row = orow[j];
          for (int64_t t = optr[j]; t < optr[j + 1]; ++t) {
            const real* r = rb + ok[t] * cw;
            for (int64_t q = 0; q < cw; ++q) src[cbp[q] + row * cdp[q]] += r[q];
          }
        }
      }
    }
    return;
  }
  // element (row, column q) of the value in its block-major layout
  auto at = [&](int64_t row, int64_t q) -> int64_t {
    size_t b = 0;
    while (b + 1 < off.size() && q >= cum[b + 1]) ++b;
    return N * off[b] + row * dim[b] + (q - cum[b]);
  };
  for (int64_t q0 = 0; q0 < width; q0 += chunk) {
    const int64_t cw = std::min(chunk, width - q0);
    real* sb = halo.sendbuf.data();
    real* rb = halo.recvbuf.data();
    if (!reverse) {  // owned rows to the ranks that hold them as ghosts; ghost rows from their owners
      TM_PARALLEL_FOR
      for (int64_t k = 0; k < ns; ++k)
        for (int64_t q = 0; q < cw; ++q) sb[k * cw + q] = src[at(halo.send_idx[size_t(k)], q0 + q)];
      halo.cb(0, cw, sb, rb);
      TM_PARALLEL_FOR
      for (int64_t k = 0; k < nr; ++k)
        for (int64_t q = 0; q < cw; ++q) src[at(halo.recv_idx[size_t(k)], q0 + q)] = rb[k * cw + q];
    } else {  // ghost rows' gradients back to their owners, added in peer order (a row can be a ghost on several)
      for (int64_t k = 0; k < nr; ++k)
        for (int64_t q = 0; q < cw; ++q) {
          real& gq = src[at(halo.recv_idx[size_t(k)], q0 + q)];
          sb[k * cw + q] = gq;
        }
      for (int64_t k = 0; k < nr; ++k)  // zeroed after packing: a ghost row may be listed for several peers
        for (int64_t q = 0; q < cw; ++q) src[at(halo.recv_idx[size_t(k)], q0 + q)] = real(0);
      halo.cb(1, cw, sb, rb);
      for (int64_t k = 0; k < ns; ++k)  // sequential: an owned row can appear for several peers
        for (int64_t q = 0; q < cw; ++q) src[at(halo.send_idx[size_t(k)], q0 + q)] += rb[k * cw + q];
    }
  }
}

// With a halo, the ghosts (its receive rows) sort after the owned rows, by (ghost, species): the row-local ops
// after the first interaction layer then process only the owned rows (as the CUDA engine's tiles do).
bool Engine::skip_ghosts() const {
  static const bool on = env_on("TM_SKIP_GHOSTS");
  return on && (receivers_ >= 0 || (halo.on && !halo.recv_user.empty()));
}

void Engine::build_graph(int64_t N, int64_t E, int64_t S, const int32_t* species,
                         const int32_t* system, const int32_t* sender,
                         const int32_t* receiver) {
  // A rejected input (std::runtime_error, raised before anything changes) keeps the previous graph. Any other failure
  // (std::bad_alloc in a resize) can come after some of its arrays were rewritten: the engine then holds no graph,
  // so the next call rebuilds instead of reusing a mixed one under the previous version.
  try {
    build_graph_checked(N, E, S, species, system, sender, receiver);
  } catch (const std::runtime_error&) {
    throw;
  } catch (...) {
    graph_version = -1;
    owned = false;
    outputs_ready = false;
    throw;
  }
}

void Engine::build_graph_checked(int64_t N, int64_t E, int64_t S, const int32_t* species,
                                 const int32_t* system, const int32_t* sender,
                                 const int32_t* receiver) {
  if (receivers_ > N) throw std::runtime_error("set_owned_rows: more receivers than nodes");
  if (receivers_ >= 0)
    for (int64_t e = 0; e < E; ++e)
      if (receiver[e] >= receivers_)
        throw std::runtime_error("set_owned_rows: edge " + std::to_string(e) + " ends at a node that only sends");
  owned_rows = -1;
  bool split = skip_ghosts();
  for (int64_t i = 0; split && i < N; ++i) split = species[i] >= 0 && species[i] < n_elements;  // else: exact error
  for (int32_t r : halo.recv_user) split = split && r >= 0 && r < N;
  static const int64_t min_n = [] {
    const char* v = std::getenv("TM_MORTON_MIN");
    return v && *v ? std::atoll(v) : int64_t(3072);
  }();
  g.spatial = (split || halo.on) && N >= min_n;
  if (!split) {
    // Without a halo the nodes follow a Morton curve of the positions within each system and species, so atoms
    // given in any order sit near their neighbours in memory. By default from TM_MORTON_MIN atoms (3072), counted over
    // all systems: smaller graphs gain little and keep the input order, so a continued MD run repeats the unbroken one
    // bit for bit. TM_MORTON=1: at every size, 0: never. A halo's rows keep the caller's order.
    static const int mode = [] {
      const char* v = std::getenv("TM_MORTON");
      return v && *v ? std::atoi(v) : -1;
    }();
    const bool morton = spatial_order_ && order_pos_ && !halo.on && mode != 0 && (mode == 1 || N >= min_n);
    bool valid = morton;  // an invalid system index: no order, the build reports it
    for (int64_t i = 0; valid && i < N; ++i) valid = system[i] >= 0 && system[i] < S;
    const std::vector<int64_t> order = valid ? morton_order(N, system, order_pos_) : std::vector<int64_t>();
    build_graph_host(g, node_perm, node_inv, edge_perm, n_elements, N, E, S, species, system, sender, receiver,
                     order.empty() ? nullptr : order.data());
    g.spatial = g.spatial || !order.empty();
    return;
  }
  std::vector<int32_t> key(species, species + N);  // class 1: the halo's receive rows (each once), or the pure senders
  for (int32_t r : halo.recv_user)
    if (key[size_t(r)] < n_elements) key[size_t(r)] += n_elements;
  for (int64_t r = receivers_; receivers_ >= 0 && r < N; ++r) key[size_t(r)] += n_elements;
  build_graph_host_split(g, node_perm, node_inv, edge_perm, n_elements, 2, N, E, S, key.data(), system, sender,
                         receiver);
  owned_rows = g.elem_ptr[size_t(n_elements)];
}

bool Engine::auto_threads() const {
  static const bool on = env_on("TM_AUTO_THREADS");
  return on && auto_threads_;
}

void Engine::prepare_graph(int64_t N, int64_t E, int64_t S, const int32_t* species, const int32_t* system,
                           const int32_t* sender, const int32_t* receiver, const int32_t* image_shifts,
                           int64_t nl_version) {
  if (nl_version < 0) throw std::invalid_argument("prepare_graph needs a non-negative graph version");
  if (E > 0 && !image_shifts) throw std::invalid_argument("prepare_graph needs the image shifts");
  blas::ThreadScope threads(host_threads());
  {
    struct OrderPos {  // set_order_positions serves this build only
      const double*& p;
      ~OrderPos() { p = nullptr; }
    } order_guard{order_pos_};
    build_graph(N, E, S, species, system, sender, receiver);  // validates; a rejected build keeps the old graph
  }
  outputs_ready = false;  // the node order changed
  note_split();
  // no graph until the image indices below are in place: a failed resize must not leave an owned graph without
  // them under this version
  graph_version = -1;
  owned = false;
  halo.mapped_version = -2;
  int32_t lo = 0, hi = 0;
  for (int64_t k = 0; k < 3 * E; ++k) {
    lo = std::min(lo, image_shifts[k]);
    hi = std::max(hi, image_shifts[k]);
  }
  std::vector<uint8_t>().swap(ishp);
  std::vector<int8_t>().swap(ish8);
  std::vector<int32_t>().swap(ish32);
  if (lo >= -1 && hi <= 1) {
    ishp.resize(size_t(E));
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      const int32_t* n = image_shifts + 3 * edge_perm[size_t(e)];
      ishp[size_t(e)] = uint8_t((n[0] + 1) * 9 + (n[1] + 1) * 3 + (n[2] + 1));
    }
  } else if (lo >= -128 && hi <= 127) {
    ish8.resize(size_t(3 * E));
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e)
      for (int k = 0; k < 3; ++k) ish8[size_t(3 * e + k)] = int8_t(image_shifts[3 * edge_perm[size_t(e)] + k]);
  } else {
    ish32.resize(size_t(3 * E));
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e)
      for (int k = 0; k < 3; ++k) ish32[size_t(3 * e + k)] = image_shifts[3 * edge_perm[size_t(e)] + k];
  }
  graph_version = nl_version;
  owned = true;
}

// A linear op that alone reads another op's output goes into that op where it can take it (Op::fold), and leaves the list.
void Engine::undo_folds() {
  for (; !folds_.empty(); folds_.pop_back()) {
    Fold& f = folds_.back();
    size_t i = 0;
    while (ops[i].get() != f.by) ++i;
    f.by->unfold();
    f.by->out = f.out;
    values[size_t(f.out)].folded = false;
    values[size_t(f.out)].needs_grad = f.needs_grad;
    ops.insert(ops.begin() + long(i) + 1, std::move(f.op));
  }
}
void Engine::link_folds() {
  undo_folds();
  const auto wanted = [&](int v) {
    for (const auto* ids : {&out_values, &grad_out_values})
      if (std::find(ids->begin(), ids->end(), v) != ids->end()) return true;
    return v == Y_id || v == R_id || v == r_id || v == E_id;
  };
  for (size_t i = 0; i < ops.size(); ++i) {
    const int v = ops[i]->out;
    size_t reader = 0;
    int uses = 0;
    for (size_t k = 0; k < ops.size(); ++k) {
      uses += k != i && ops[k]->out == v;
      for (int q : ops[k]->in)
        if (q == v) ++uses, reader = k;
    }
    LinearPaths paths;
    if (uses != 1 || reader <= i || wanted(v) || !ops[reader]->linear_paths(paths)) continue;
    const std::vector<int> moved = halo_values(reader, true);
    if (!moved.empty() || !ops[i]->fold(*this, *ops[reader])) continue;
    Value& x = values[size_t(v)];
    folds_.push_back({ops[i].get(), std::move(ops[reader]), v, x.needs_grad});
    ops.erase(ops.begin() + long(reader));
    ops[i]->out = folds_.back().op->out;
    x.folded = true;
    x.needs_grad = false;
  }
}

// Operand fusion: a value written by one op and read by one other op alone, as that op's input 0, whose data
// nothing else needs (no backward pass reads it, not an engine output, not exchanged by a halo, not a well-known
// value) is offered to its reader, which may compute it while it loads it (Op::fuse_input). Its producer then stores
// nothing and the planned arena has no data buffer for it. Decided from the ops and outputs alone, once per change.
void Engine::link_fusions() {
  fusions_linked_ = true;
  for (auto& op : ops) {
    op->unfuse_input();
    op->out_unstored = false;
  }
  fused_reader_.assign(ops.size(), -1);
  const size_t nv = values.size();
  std::vector<int> prod(nv, -1), writers(nv, 0), readers(nv, 0);
  std::vector<char> pinned(nv, 0);
  auto pin = [&](int v) {
    if (v >= 0 && size_t(v) < nv) pinned[size_t(v)] = 1;
  };
  for (size_t i = 0; i < ops.size(); ++i) {
    const Op& op = *ops[i];
    if (op.out >= 0 && size_t(op.out) < nv) {
      ++writers[size_t(op.out)];
      prod[size_t(op.out)] = int(i);
    }
    for (int k : op.in)
      if (k >= 0 && size_t(k) < nv) ++readers[size_t(k)];
    std::vector<int> r;
    op.bwd_reads(r);
    for (int k : r) pin(k);
    for (int k : halo_values(i, true)) pin(k);
  }
  for (int v : out_values) pin(v);
  for (int v : {Y_id, R_id, r_id, E_id}) pin(v);
  for (size_t i = 0; i < ops.size(); ++i) {
    Op& c = *ops[i];
    if (c.in.empty()) continue;
    const int v = c.in[0];
    if (v < 0 || size_t(v) >= nv || pinned[size_t(v)] || readers[size_t(v)] != 1 || writers[size_t(v)] != 1) continue;
    const int p = prod[size_t(v)];
    if (p < 0 || size_t(p) >= i || values[size_t(v)].provider) continue;
    if (c.fuse_input(*ops[size_t(p)])) {
      ops[size_t(p)]->out_unstored = true;
      fused_reader_[size_t(p)] = int(i);
    }
  }
}

// Runs of ops that work on each node by itself (Op::node_rows). A sum over the edges of each node (the density, the
// short-range repulsion) moves behind the next convolution, which reads nothing of it, to the run there.
void Engine::link_runs() {
  static const bool on = env_int("TM_NODE_RUNS", 1) != 0;
  const auto joins = [&](size_t i) {
    return ops[i]->node_rows() && !ops[i]->out_unstored && halo_values(i, true).empty();
  };
  for (size_t i = ops.size(); i-- > 0;) {
    if (!joins(i) || (ops[i]->name() != "edge_sum" && ops[i]->name() != "zbl")) continue;
    size_t c = i + 1;
    const auto reads = [&](size_t j) {
      const auto& in = ops[j]->in;
      return std::find(in.begin(), in.end(), ops[i]->out) != in.end();
    };
    while (c < ops.size() && !reads(c) && ops[c]->name() != "conv") ++c;
    if (c < ops.size() && !reads(c)) std::rotate(ops.begin() + long(i), ops.begin() + long(i) + 1, ops.begin() + long(c) + 1);
  }
  node_op_.assign(ops.size(), 0);
  for (size_t i = 0; on && i < ops.size(); ++i) node_op_[i] = joins(i);
  run_start_.resize(ops.size());
  run_end_.resize(ops.size());
  for (size_t i = 0; i < ops.size();) {
    size_t e = i + 1;
    if (node_op_[i])
      while (e < ops.size() && node_op_[e]) ++e;
    for (size_t k = i; k < e; ++k) run_start_[k] = i, run_end_[k] = e;
    i = e;
  }
}
// Per op, whether it can take the run after it along, forward (1) and backward (2).
std::vector<char> Engine::can_lead() {
  static const bool on = env_int("TM_NODE_LEAD", 1) != 0;
  std::vector<char> can(ops.size(), 0);
  for (size_t i = 0; on && i + 1 < ops.size(); ++i)
    if (!node_op_[i] && node_op_[i + 1])
      can[i] = char(ops[i]->leads(*this, g, true) + 2 * ops[i]->leads(*this, g, false));
  return can;
}

static bool at_nodes(const Value& v) { return v.kind != Kind::Edge && !v.provider; }

// The thread's memory for the values of a block.
static void* block_rows(int64_t n) {
  thread_local std::vector<real, AlignedAlloc<real, true>> rows;
  if (int64_t(rows.size()) < n) rows.resize(size_t(n));
  return rows.data();
}
// f(offset, values per node) for the parts of a value's rows: its irreps blocks
template <class F>
static void row_parts(const Value& v, const F& f) {
  if (v.kind == Kind::NodeFeat)
    for (size_t c = 0; c < v.ir.b.size(); ++c) f(v.ir.b[c].off, v.ir.block_dim(int(c)));
  else
    f(int64_t(0), v.cols);
}
static void zero_grad(Value& v) {
  real* gp = v.grad.data();
  const int64_t n = int64_t(v.grad.size()), blk = int64_t(1) << 16;
  const int64_t nblk = (n + blk - 1) / blk;
  TM_PARALLEL_FOR_IF(tm_bytes_ns(sizeof(real) * n))  // gradient buffers are tens of MB: zero them with all threads
  for (int64_t c = 0; c < nblk; ++c) std::fill(gp + c * blk, gp + std::min(n, (c + 1) * blk), real(0));
}
Engine::LedRun Engine::node_run(size_t a, size_t b, bool forward) {
  const int64_t K2 = 2 * int64_t(ops.size());
  LedRun run(*this, a, b, plan_.block);
  std::swap(run.first, owed);
  std::swap(run.last, closing);
  const bool lists = a > 0 && plan_.start[forward ? 0 : 1][a] < a && ops[a - 1]->leads(*this, g, forward) == 2;
  const auto place = [&](int v, bool grad) { return plan_.local[2 * size_t(v) + grad] >= 0; };
  const auto copy = [&](int v, bool grad) -> LedRun::Copy* {
    if (!lists || place(v, grad) || !at_nodes(values[size_t(v)])) return nullptr;
    for (auto& c : run.copies)
      if (c.v == v && c.grad == grad) return &c;
    run.copies.push_back({v, grad, false, false, false});
    return &run.copies.back();
  };
  for (size_t i = b; i-- > a;) {
    for (int k : ops[i]->in) run.runs[i - a] = run.runs[i - a] || values[size_t(k)].needs_grad;
    if (!forward && run.runs[i - a]) {
      for (int v : ops[i]->in)
        if (values[size_t(v)].needs_grad) copy(v, true);
      copy(ops[i]->out, true);
      std::vector<int> read;
      ops[i]->bwd_reads(read);
      for (int v : read) copy(v, false);
    }
    if (forward || run.runs[i - a]) ops[i]->node_prepare(*this, g, forward);
  }
  if (forward) return run;
  const auto zeroes = [&](size_t i, int v) {  // block by block where a block has the rows, else here
    bool mine = !lists || values[size_t(v)].kind == Kind::Edge;
    for (const auto& c : run.copies) mine = mine || (c.v == v && c.grad);
    if (mine || place(v, true)) run.zero[i - a].push_back(v);
    else zero_grad(values[size_t(v)]);
  };
  for (size_t i = b; i-- > a;)
    for (int v : plan_.zero_at[size_t(K2 - 1 - int64_t(i))]) zeroes(i, v);
  if (a > 0 && plan_.start[1][a] < a)
    for (int v : plan_.zero_at[size_t(K2 - int64_t(a))]) zero_grad(values[size_t(v)]);  // (of the op that leads)
  // what a block copies in: all that an op reads, or adds to, before the run wrote it
  for (size_t i = b; i-- > a;) {
    for (int v : run.zero[i - a])
      if (LedRun::Copy* c = copy(v, true)) c->known = true;
    if (!run.runs[i - a]) continue;
    std::vector<int> read;
    ops[i]->bwd_reads(read);
    for (int v : read)
      if (LedRun::Copy* c = copy(v, false)) c->in = c->known = true;
    if (LedRun::Copy* c = copy(ops[i]->out, true); c && !c->known) c->in = c->known = true;
    for (size_t q = 0; q < ops[i]->in.size(); ++q) {
      const int v = ops[i]->in[q];
      if (!values[size_t(v)].needs_grad) continue;
      if (LedRun::Copy* c = copy(v, true)) {
        if (!c->known && !(q < ops[i]->overwrite.size() && ops[i]->overwrite[q])) c->in = true;
        c->known = c->out = true;
      }
    }
  }
  return run;
}
void Engine::LedRun::begin(int64_t lo, int64_t hi, int64_t range) const {
  tm_block = NodeBlock{lo, hi, range, block_rows(eng.plan_.local_size), nullptr};
  if (first) first(lo, hi);
}
void Engine::LedRun::after() const {
  for (size_t i = a; i < b; ++i) eng.ops[i]->forward(eng, eng.g);
  done();
}
void Engine::LedRun::back() const {
  const int64_t lo = tm_block.lo, n = tm_block.hi - lo;
  const auto& edges = eng.g.row_ptr;
  for (size_t i = b; i-- > a;) {
    for (int v : zero[i - a]) {
      Value& x = eng.values[size_t(v)];
      if (x.kind == Kind::Edge) {  // those of the nodes' edges
        for (int64_t k = lo; k < lo + n; ++k) {
          const size_t m = size_t(tm_block.node(k));
          std::fill(x.grad.data() + edges[m] * x.cols, x.grad.data() + edges[m + 1] * x.cols, real(0));
        }
        continue;
      }
      const NodeRows to = eng.grad_rows(v, eng.g);
      row_parts(x, [&](int64_t off, int64_t w) { std::fill_n(to.at(off, w, lo), n * w, real(0)); });
    }
    if (runs[i - a]) eng.ops[i]->backward(eng, eng.g);
  }
}
void Engine::LedRun::back(const int32_t* nodes, int64_t n) const {
  tm_block = NodeBlock{0, n, eng.g.species[size_t(nodes[0])], block_rows(eng.plan_.local_size), nodes};
  const auto move = [&](const Copy& c, bool in) {
    Value& v = eng.values[size_t(c.v)];
    const NodeRows own{(c.grad ? v.grad : v.data).data(), eng.g.N, 0};
    const NodeRows here = eng.node_rows(c.v, c.grad, eng.g);
    row_parts(v, [&](int64_t off, int64_t w) {
      for (int64_t k = 0; k < n; ++k) {
        real *x = own.at(off, w, nodes[k]), *y = here.at(off, w, k);
        if (in) std::memcpy(y, x, size_t(w) * sizeof(real));
        else std::memcpy(x, y, size_t(w) * sizeof(real));
      }
    });
  };
  if (first)
    for (int64_t k = 0; k < n; ++k) first(nodes[k], nodes[k] + 1);
  for (const Copy& c : copies)
    if (c.in) move(c, true);
  back();
  for (const Copy& c : copies)
    if (c.out) move(c, false);
}
// Whether a node operation among ops [a, b) computes value v and takes a gradient from it.
bool Engine::made_in(size_t a, size_t b, int v) const {
  for (size_t i = a; i < b; ++i)
    if (ops[i]->out == v)
      return node_op_[i] && std::any_of(ops[i]->in.begin(), ops[i]->in.end(), [&](int k) { return values[size_t(k)].needs_grad; });
  return false;
}
void Engine::run_nodes(size_t a, size_t b, bool forward) {
  if (!node_op_[a]) {
    const LedRun run = node_run(a + 1, b, forward);
    const struct Lead {  // (also where the op throws)
      const LedRun*& led;
      ~Lead() { led = nullptr; }
    } lead{led};
    led = &run;
    if (forward) ops[a]->forward(*this, g);
    else ops[a]->backward(*this, g);
    return;
  }
  const LedRun run = node_run(a, b, forward);
  // Every thread has the same number of nodes, in blocks of one element.
#ifdef TURBOMACE_OPENMP
#pragma omp parallel
#endif
  {
    int64_t t = 0, T = 1;
#ifdef TURBOMACE_OPENMP
    t = omp_get_thread_num(), T = omp_get_num_threads();
#endif
    int64_t lo = g.NA * t / T;
    const int64_t end = g.NA * (t + 1) / T;
    for (size_t r = 0; lo < end; ++r)
      while (lo < std::min(end, g.elem_ptr[r + 1])) {
        const int64_t hi = std::min({lo + run.most, end, g.elem_ptr[r + 1]});
        run.begin(lo, hi, int64_t(r));
        if (forward) {
          run.after();
        } else {
          run.back();
          run.done();
        }
        lo = hi;
      }
  }
}

// Lifetime-planned arena (F8). Every value's data and gradient gets an interval of times in which it must
// keep its contents; buffers whose intervals intersect get disjoint arena ranges (first fit, largest first).
void Engine::plan(int64_t N, int64_t E, bool backward) {
  if (!fusions_linked_) {
    link_folds();
    link_fusions();
    const auto order = [&] {
      std::vector<const Op*> v;
      for (const auto& op : ops) v.push_back(op.get());
      return v;
    };
    const auto before = order();
    link_runs();
    if (order() != before) {
      first_conv_ = size_t(-1);
      for (size_t i = ops.size(); i-- > 0;)
        if (ops[i]->name() == "conv") first_conv_ = i;
      link_fusions();
    }
  }
  static const bool enabled = env_on("TM_PLAN");
  auto rows = [&](const Value& v) -> int64_t {
    if (v.provider || v.folded) return 0;
    return v.kind == Kind::Edge ? E * v.cols : N * v.width();
  };
  if (!enabled) {  // every buffer in its own vector, gradients zeroed together before the backward pass
    plan_.on = false;
    for (auto& op : ops) op->overwrite.clear();
    for (auto& v : values) {
      const size_t n = size_t(rows(v));
      if (v.data.size() != n) v.data.resize(n);
    }
    return;
  }
  // A ghost row that receives an edge is outside the halo contract (receivers are owned rows), and the conv's
  // backward would read that row of its output gradient, which the halo overwrite rule below leaves unwritten:
  // such a graph zeroes every gradient, as TM_HALO_OVW=0, and records a notice. Edges are sorted by receiver and the
  // ghosts sort last, so this is one comparison.
  const bool ghost_recv = halo.on && owned_rows >= 0 && size_t(owned_rows) < g.row_ptr.size() &&
                          g.row_ptr.back() > g.row_ptr[size_t(owned_rows)];
  if (plan_.on && plan_.N == N && plan_.E == E && plan_.backward == backward && plan_.halo == halo.on &&
      plan_.owned_rows == owned_rows && plan_.ghost_recv == ghost_recv && int64_t(arena.size()) >= plan_.used &&
      (!plan_.runs || plan_.leads == can_lead()))
    return;
  const int K = int(ops.size());
  const int64_t T_END = 2 * int64_t(K);  // dE/dvec, forces, virial
  auto tb = [&](int i) { return 2 * int64_t(K) - 1 - i; };
  const size_t nv = values.size();
  std::vector<int> prod(nv, -2);  // producing op, -1: before the ops (harmonics, distances), -2: none
  prod[size_t(Y_id)] = prod[size_t(r_id)] = -1;
  for (int i = 0; i < K; ++i)
    if (ops[size_t(i)]->out >= 0 && prod[size_t(ops[size_t(i)]->out)] == -2) prod[size_t(ops[size_t(i)]->out)] = i;
  std::vector<char> runs_bwd(size_t(K), 0);
  for (int i = 0; i < K; ++i)
    for (int k : ops[size_t(i)]->in) runs_bwd[size_t(i)] = runs_bwd[size_t(i)] || values[size_t(k)].needs_grad;
  const bool bwd = backward && values[size_t(E_id)].needs_grad;
  std::vector<int64_t> ds(nv), de(nv), gs(nv, -1), ge(nv, -1);
  for (size_t v = 0; v < nv; ++v) {
    ds[v] = prod[v] == -2 ? -1 : prod[v];
    de[v] = prod[v] == -2 ? T_END : ds[v];
  }
  for (int i = 0; i < K; ++i) {
    for (int k : ops[size_t(i)]->in) de[size_t(k)] = std::max(de[size_t(k)], int64_t(i));
    // an op whose output its reader computes while loading it (link_fusions): its inputs are read in that reader's
    // forward pass too, so they stay live until then (without a backward pass nothing else would keep them)
    if (size_t(i) < fused_reader_.size() && fused_reader_[size_t(i)] >= 0)
      for (int k : ops[size_t(i)]->in) de[size_t(k)] = std::max(de[size_t(k)], int64_t(fused_reader_[size_t(i)]));
    if (bwd && runs_bwd[size_t(i)]) {
      std::vector<int> r;
      ops[size_t(i)]->bwd_reads(r);
      for (int k : r) de[size_t(k)] = std::max(de[size_t(k)], tb(i));
    }
  }
  if (bwd) {
    for (size_t v = 0; v < nv; ++v) {
      if (!values[v].needs_grad) continue;
      ge[v] = prod[v] == -2 || prod[v] == -1 ? T_END : tb(prod[v]);  // read by the producer's backward
      gs[v] = ge[v];
    }
    for (int i = 0; i < K; ++i) {
      if (!runs_bwd[size_t(i)]) continue;
      for (int k : ops[size_t(i)]->in)
        if (values[size_t(k)].needs_grad) gs[size_t(k)] = std::min(gs[size_t(k)], tb(i));  // first writer
    }
    gs[size_t(E_id)] = std::min(gs[size_t(E_id)], int64_t(K));  // seeded at the start of the backward pass
    // dE/dr is written by every op that evaluates a radial function (conv, edge_sum, edge_mlp, ...), which do
    // not list r as an input: live for the whole backward pass (E elements), but for the ops without edges at its start
    int top = K - 1;
    while (top > 0 && !ops[size_t(top)]->reads_edges(g)) --top;
    gs[size_t(r_id)] = std::min(gs[size_t(r_id)], tb(top));
    for (int v : grad_out_values)  // read back after the call (grad_system_sums)
      if (values[size_t(v)].needs_grad) ge[size_t(v)] = T_END;
  }
  // first writers that overwrite (O7): the gradient is then not zeroed. With a halo only where it is safe
  // (below; TM_HALO_OVW=0: never). Never for dE/dr (several writers per element) or the seeded energy.
  static const bool overwrite_on = env_on("TM_OVERWRITE");
  std::vector<char> no_zero(nv, 0);
  for (auto& op : ops) op->overwrite.assign(op->in.size(), 0);
  // With a halo (TM_HALO_OVW): when the ghosts are skipped after the first conv (owned_rows >= 0), a
  // row-local first writer there writes the owned rows only, so with overwrite the ghost rows of that gradient
  // would keep whatever the arena held. That is safe exactly when no one reads those ghost rows: the value is not
  // exchanged (the reverse halo pass reads the ghost rows of exchanged values' gradients), and its producer reads
  // only owned rows of the output gradient (a row-local op at or after the first conv, or a conv, whose receivers
  // are owned rows only). A first writer that writes all N rows (an op before the first conv, which runs on every
  // row, or a conv, whose sender pass writes every row) is safe in any case, the halo's reverse pass coming after
  // it. Edge values have no ghost rows (every edge has an owned receiver). Every other gradient is zeroed as before.
  // Without skipped ghosts every op writes and reads all N rows, as without a halo.
  std::vector<char> halo_unsafe(nv, 0);
  const bool halo_ovw_on = halo.on && halo_ovw() && !ghost_recv;
  if (bwd && overwrite_on && halo.on && halo_ovw() && ghost_recv)
    notify("a ghost row of the domain halo receives edges (the halo contract has owned receivers only), so the "
           "gradients of this graph are zeroed instead of overwritten (TM_HALO_OVW off for it; same results, slower)");
  const size_t first_conv = first_conv_ == size_t(-1) ? ops.size() : first_conv_;
  if (bwd && halo_ovw_on && owned_rows >= 0 && skip_ghosts()) {
    auto owned_reader = [&](int p) {  // op p's backward reads its output gradient at rows < NA only
      if (p < 0 || size_t(p) < first_conv) return false;
      static const std::set<std::string> row_local = {"linear", "elem_linear", "add",  "act",    "gate", "nl_gate",
                                                      "edge_sum", "node_div",  "zbl",  "energy", "symcon", "conv"};
      return row_local.count(ops[size_t(p)]->name()) > 0;
    };
    std::vector<char> exchanged(nv, 0);
    for (size_t i = 0; i < ops.size(); ++i)
      for (int hv : halo_values(i)) exchanged[size_t(hv)] = 1;
    for (size_t v = 0; v < nv; ++v) {
      if (exchanged[v]) halo_unsafe[v] = 1;
      else if (values[v].kind != Kind::Edge) halo_unsafe[v] = !owned_reader(prod[v]);
    }
  }
  if (bwd && overwrite_on && (!halo.on || halo_ovw_on))
    for (size_t v = 0; v < nv; ++v) {
      if (!values[v].needs_grad || int(v) == r_id || int(v) == E_id) continue;
      int first = -1;
      for (int i = 0; i < K; ++i)
        if (runs_bwd[size_t(i)])
          for (int k : ops[size_t(i)]->in)
            if (k == int(v)) first = i;
      if (first < 0) continue;
      Op& op = *ops[size_t(first)];
      if (int(v) == Y_id && op.name() != "conv") continue;
      if (halo_unsafe[v] && size_t(first) >= first_conv && op.name() != "conv") continue;  // see above
      int slot = -1, uses = 0;
      for (size_t q = 0; q < op.in.size(); ++q)
        if (op.in[q] == int(v)) slot = int(q), ++uses;
      if (uses == 1 && op.may_overwrite(slot)) {
        op.overwrite[size_t(slot)] = 1;
        no_zero[v] = 1;
      }
    }
  // With fewer nodes than threads an op can share the work on a node. The choice is the plan's: in a run the threads are at different ops,
  // so its buffers keep their contents from its first op to its last.
  static const int64_t least = env_int("TM_NODE_RUN_MIN", 1);
  static const int64_t block = std::max<int64_t>(env_int("TM_NODE_BLOCK", 12), 1);
  plan_.runs = N >= least * tm_max_threads() && !halo.on;
  plan_.block = block;
  plan_.local.assign(2 * nv, -1);
  plan_.copy.assign(2 * nv, -1);
  plan_.local_size = 0;
  std::vector<std::array<int64_t, 4>> own(nv);  // the lifetimes op by op
  for (size_t v = 0; v < nv; ++v) own[v] = {ds[v], de[v], gs[v], ge[v]};
  plan_.leads = plan_.runs ? can_lead() : std::vector<char>(ops.size(), 0);
  for (int pass = 0; pass < 2; ++pass) {
    auto &start = plan_.start[pass], &end = plan_.end[pass];
    start = run_start_, end = run_end_;
    for (size_t i = 0; i < ops.size(); ++i) {
      if (!plan_.runs) start[i] = i, end[i] = i + 1;
      if (pass == 1 && !bwd) continue;
      if (pass == 0 ? plan_.leads[i] & 1 : plan_.leads[i] >> 1)
        for (size_t k = i, e = run_end_[i + 1]; k < e; ++k) start[k] = i, end[k] = e;
    }
  }
  // The ops before the first pass over the edges, and those after the last one, have nothing to do with the edges.
  plan_.edges_first = plan_.edges_last = -1;
  static const bool edges_along = env_on("TM_EDGE_RUNS");
  if (plan_.runs && edges_along && E > 0) {
    size_t i = 0;
    while (i < ops.size() && !ops[i]->reads_edges(g)) ++i;
    const auto leads = [&](size_t k, int pass) {
      return k < ops.size() && !node_op_[k] && plan_.start[pass][k] == k && plan_.end[pass][k] > k + 1;
    };
    if (leads(i, 0)) plan_.edges_first = int(i);
    i = 0;
    while (bwd && i < ops.size() && !(runs_bwd[i] && ops[i]->reads_edges(g))) ++i;
    if (bwd && leads(i, 1) && ops[i]->leads(*this, g, false) == 1) plan_.edges_last = int(i);
  }
  // the first and the last time of the run that holds time t
  const auto first = [&](int64_t t) {
    return t < K ? int64_t(plan_.start[0][size_t(t)]) : tb(int(plan_.end[1][size_t(tb(int(t)))]) - 1);
  };
  const auto last = [&](int64_t t) {
    return t < K ? int64_t(plan_.end[0][size_t(t)]) - 1 : tb(int(plan_.start[1][size_t(tb(int(t)))]));
  };
  for (size_t v = 0; plan_.runs && v < nv; ++v) {
    const auto wide = [&](int64_t& lo, int64_t& hi) {
      if (lo >= 0 && lo < T_END) lo = first(lo);
      if (hi >= 0 && hi < T_END) hi = last(hi);
    };
    wide(ds[v], de[v]);
    if (gs[v] >= 0) wide(gs[v], ge[v]);
  }
  de[size_t(r_id)] = T_END;  // E elements: kept
  for (int v : out_values) de[size_t(v)] = T_END;  // read back after the call (node_output)
  struct B {
    int64_t size, lo, hi, off = -1;
    int v;
    bool grad, copy = false;
  };
  std::vector<B> bufs, local;
  std::vector<char> unstored(nv, 0);  // computed by their reader while it loads them (link_fusions): no data buffer
  for (const auto& op : ops)
    if (op->out_unstored && op->out >= 0) unstored[size_t(op->out)] = 1;
  // whether only the ops of one run need a buffer with this lifetime, in one of its passes
  const auto inside = [&](int64_t lo, int64_t hi) {
    return lo >= 0 && hi < T_END && (lo < K) == (hi < K) && first(lo) == first(hi) && last(lo) > first(lo);
  };
  static const bool keep_local = env_on("TM_NODE_LOCAL");
  for (size_t v = 0; v < nv; ++v) {
    const int64_t n = rows(values[v]);
    if (n <= 0) continue;
    const bool nodes = plan_.runs && keep_local && values[v].kind != Kind::Edge;
    const int64_t w = block * values[v].width();
    if (!unstored[v]) {
      if (nodes && inside(ds[v], de[v])) local.push_back({w, own[v][0], own[v][1], -1, int(v), false});
      else bufs.push_back({n, ds[v], de[v], -1, int(v), false});
    }
    if (bwd && values[v].needs_grad) {
      if (nodes && inside(gs[v], ge[v])) local.push_back({w, own[v][2], own[v][3], -1, int(v), true});
      else bufs.push_back({n, gs[v], ge[v], -1, int(v), true});
    }
  }
  // a led backward pass over lists of nodes keeps copies of the other rows that its node operations use
  for (size_t i = 0; bwd && plan_.runs && i < ops.size(); ++i) {
    if (plan_.start[1][i] != i || node_op_[i] || plan_.end[1][i] == i + 1 || ops[i]->leads(*this, g, false) != 2)
      continue;
    const int64_t lo = first(tb(int(i))), hi = last(tb(int(i)));
    const auto copy = [&](int v, bool grad) {  // (one place for all such passes)
      if (!at_nodes(values[size_t(v)])) return;
      for (B& b : local)
        if (b.v == v && b.grad == grad) {
          if (b.copy) b.lo = std::min(b.lo, lo), b.hi = std::max(b.hi, hi);
          return;
        }
      local.push_back({block * values[size_t(v)].width(), lo, hi, -1, v, grad, true});
    };
    for (size_t k = i + 1; k < plan_.end[1][i]; ++k) {
      if (!runs_bwd[k]) continue;
      std::vector<int> read;
      ops[k]->bwd_reads(read);
      for (int v : read) copy(v, false);
      copy(ops[k]->out, true);
      for (int v : ops[k]->in)
        if (values[size_t(v)].needs_grad) copy(v, true);
    }
  }
  constexpr int kDvec = -1;  // dE/dvec, [E,3] float64: written in the last pass over the edges or after it
  if (bwd && E > 0)
    bufs.push_back({3 * E * int64_t(sizeof(double) / sizeof(real)),
                    plan_.edges_last < 0 ? T_END : first(tb(plan_.edges_last)), T_END, -1, kDvec, true});
  constexpr int64_t kAlign = 64 / int64_t(sizeof(real));  // 64-byte aligned views
  // First fit by size can leave a fifth of the arena unused. From 16 MiB, where the time does not count, a few
  // other orders are tried too.
  plan_.local_size = detail::place_lifetimes(local, kAlign);
  int64_t used = detail::place_lifetimes(bufs, kAlign);
  if (used * int64_t(sizeof(real)) >= (int64_t(16) << 20)) used = detail::place_lifetimes_best(bufs, nullptr, kAlign);
  if (int64_t(arena.size()) < used) {
    // A kept arena that is too small (a rebuilt graph with a few more edges: the MD and relaxation drivers keep the
    // workspace across rebuilds when the next list fits) grows with 1/32 headroom, so the rebuilds after it keep
    // it instead of faulting a new arena in; a first allocation (or one after release_workspace) is exact.
    const int64_t want = arena.empty() ? used : used + used / 32;
    decltype(arena)().swap(arena);
    arena.resize(size_t(want));
  }
  for (auto& v : values) {
    v.data.release();
    v.grad.release();
  }
  plan_.zero_at.assign(size_t(T_END + 1), {});
  plan_.dvec = nullptr;
  for (const B& b : bufs) {
    if (b.v == kDvec) {
      plan_.dvec = reinterpret_cast<double*>(arena.data() + b.off);
      continue;
    }
    Value& v = values[size_t(b.v)];
    (b.grad ? v.grad : v.data).bind(arena.data() + b.off, size_t(b.size));
    if (b.grad && b.v != E_id && !no_zero[size_t(b.v)]) plan_.zero_at[size_t(b.lo)].push_back(b.v);
  }
  for (const B& b : local) {
    (b.copy ? plan_.copy : plan_.local)[2 * size_t(b.v) + b.grad] = b.off;
    if (!b.copy && b.grad && !no_zero[size_t(b.v)]) plan_.zero_at[size_t(b.lo)].push_back(b.v);
  }
  plan_.N = N;
  plan_.E = E;
  plan_.backward = backward;
  plan_.halo = halo.on;
  plan_.owned_rows = owned_rows;
  plan_.ghost_recv = ghost_recv;
  plan_.used = used;
  plan_.on = true;
  if (env_flag("TM_DEBUG")) {
    int64_t total = 0;
    for (const B& b : bufs) total += b.size;
    fprintf(stderr, "[turbomace] plan: %zu buffers, %.1f MB unplanned -> arena %.1f MB\n", bufs.size(),
            double(total) * sizeof(real) / 1e6, double(used) * sizeof(real) / 1e6);
    if (!local.empty())
      fprintf(stderr, "[turbomace] plan: %zu buffers of %lld nodes for each thread, %.0f kB\n", local.size(),
              (long long)block, double(plan_.local_size) * sizeof(real) / 1e3);
    fprintf(stderr, "[turbomace] arena base %p (mod 64 = %d)\n", (void*)arena.data(),
            int(reinterpret_cast<uintptr_t>(arena.data()) % 64));
  }
}

double* Engine::dvec_rows(int64_t E) {
  if (plan_.on && plan_.dvec) return plan_.dvec;
  g_vec_.resize(size_t(3 * E));
  return g_vec_.data();
}

void Engine::release_workspace() {
  outputs_ready = false;
  for (auto& v : values) {
    v.data.release();
    v.grad.release();
  }
  decltype(arena)().swap(arena);
  plan_ = Plan{};
  for (auto& op : ops) op->release_workspace();
  std::vector<double>().swap(g_vec_);
  std::vector<double>().swap(node_vir_);
  std::vector<real>().swap(halo.sendbuf);
  std::vector<real>().swap(halo.recvbuf);
  lr.reset();
  std::vector<double>().swap(pos);
  std::vector<double>().swap(g_pos);
  std::vector<double>().swap(g_strain);
}

int Engine::table_buffers(const void** p, size_t* n, int cap) const {
  int k = 0;
  for (const auto& op : ops) {
    const void* q = nullptr;
    const size_t m = op->table_rows(&q);
    if (!m) continue;
    if (k < cap) p[k] = q, n[k] = m;
    ++k;
  }
  return k;
}

int Engine::adopt_tables(const void* const* p, const size_t* n, int count) {
  int k = 0, taken = 0;
  for (auto& op : ops) {
    const void* q = nullptr;
    if (!op->table_rows(&q)) continue;
    if (k < count && p[k] && op->adopt_table_rows(p[k], n[k])) ++taken;
    ++k;
  }
  return taken;
}

std::map<std::string, int64_t> Engine::memory_report() const {
  std::map<std::string, int64_t> m;
  auto bytes = [](const auto& v) { return int64_t(v.capacity() * sizeof(v[0])); };
  std::vector<std::string> producer(values.size());
  if (producer.size() > 1) producer[0] = "sph", producer[1] = "r";
  for (const auto& op : ops)
    if (op->out >= 0 && size_t(op->out) < producer.size()) producer[size_t(op->out)] = op->name();
  // node_values / edge_values: the sizes of the values' data and gradients (what they would take unplanned);
  // values_allocated: what is allocated for them, i.e. the planned arena (F8; buffers overlap by lifetime)
  // plus any value in its own vector
  m["node_values"] = 0;
  m["edge_values"] = 0;
  int64_t owned_b = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    const Value& v = values[i];
    int64_t b = int64_t((v.data.size() + v.grad.size()) * sizeof(real));
    for (int grad = 0; grad < 2; ++grad)  // (not in the arena: the threads keep the rows of a block)
      if (plan_.on && plan_.local.size() > 2 * i + 1 && plan_.local[2 * i + grad] >= 0)
        b += plan_.N * v.width() * int64_t(sizeof(real));
    owned_b += int64_t(v.data.owned_bytes() + v.grad.owned_bytes());
    m[v.kind == Kind::Edge ? "edge_values" : "node_values"] += b;
    if (b) m["value " + std::to_string(i) + " " + producer[i]] = b;
  }
  m["arena"] = bytes(arena);
  m["arena_used"] = plan_.used * int64_t(sizeof(real));
  m["node_blocks"] = int64_t(tm_max_threads()) * plan_.local_size * int64_t(sizeof(real));
  m["values_allocated"] = bytes(arena) + owned_b + m["node_blocks"];
  m["n_nodes"] = g.N;
  m["n_edges"] = g.E;
  m["graph"] = bytes(g.species) + bytes(g.system) + bytes(g.elem_ptr) + bytes(g.sender) + bytes(g.receiver) +
               bytes(g.row_ptr) + bytes(g.send_ptr) + bytes(g.send_edges) + bytes(node_perm) + bytes(node_inv) +
               bytes(edge_perm);
  m["graph_shifts"] = bytes(ishp) + bytes(ish8) + bytes(ish32);
  m["edge_geometry"] = bytes(g.vec) + bytes(g.r) + bytes(g_vec_) + bytes(node_vir_);
  m["outputs"] = bytes(final_node_energy);
  m["long_range"] = bytes(pos) + bytes(g_pos) + bytes(g_strain) + lr_geom_bytes(lr.get());
  int64_t ws = 0, tables = 0, basis = 0;
  for (const auto& op : ops) {
    ws += int64_t(op->workspace_bytes());
    basis += int64_t(op->basis_table_bytes());
    if (!prepared) continue;
    size_t n = 0;
    if (const char* mode = op->radial_mode(n)) {
      m["radial " + std::to_string(op->out) + " " + mode] = int64_t(n);
      tables += int64_t(n);
    }
  }
  m["spline_tables"] = tables;
  m["conv_basis_table"] = basis;
  m["op_workspaces"] = ws;
  int64_t inp = 0;
  for (const auto& kv : inputs) inp += bytes(kv.second);
  m["inputs"] = inp;
  m["halo"] = bytes(halo.sendbuf) + bytes(halo.recvbuf) + bytes(halo.send_idx) + bytes(halo.recv_idx) +
              bytes(halo.ghost) + bytes(halo.send_user) + bytes(halo.recv_user);
  return m;
}

void Engine::set_alchemical_weights(const std::vector<double>& node_w, const std::vector<double>& edge_w) {
  alch_grad_ready_ = false;
  if (node_w.empty() && edge_w.empty()) {
    alch_on_ = false;
    std::vector<double>().swap(alch_user_wn);
    std::vector<double>().swap(alch_user_we);
    std::vector<double>().swap(alch_we);
    std::vector<double>().swap(alch_wn);
    std::vector<double>().swap(alch_ge);
    return;
  }
  for (const auto* w : {&node_w, &edge_w})
    for (double x : *w)
      if (!std::isfinite(x)) throw std::invalid_argument("alchemical weights must be finite");
  alch_user_wn = node_w;
  alch_user_we = edge_w;
  alch_on_ = true;
}

void Engine::alchemical_edge_grad(double* out) const {
  if (!alch_on_ || !alch_grad_ready_)
    throw std::runtime_error("no alchemical edge gradient: the last call had no alchemical weights or no backward pass");
  for (int64_t e = 0; e < g.E; ++e) out[edge_perm[size_t(e)]] = alch_ge[size_t(e)];
}

void Engine::compute(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
                     const int32_t* system, const int32_t* sender, const int32_t* receiver, const double* shifts,
                     int64_t nl_version, bool need_forces, bool need_virial, double* energy, double* forces,
                     double* virial, double* node_energy) {
  compute_impl(N, E, S, positions, species, system, sender, receiver, shifts, nullptr, nl_version, need_forces,
               need_virial, energy, forces, virial, node_energy);
}

void Engine::compute_images(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
                            const int32_t* system, const int32_t* sender, const int32_t* receiver,
                            const int32_t* image_shifts, int64_t nl_version, bool need_forces, bool need_virial,
                            double* energy, double* forces, double* virial, double* node_energy) {
  if (E > 0 && !image_shifts) throw std::invalid_argument("compute_images needs the image shifts");
  compute_impl(N, E, S, positions, species, system, sender, receiver, nullptr, image_shifts, nl_version,
               need_forces, need_virial, energy, forces, virial, node_energy);
}

void Engine::compute_impl(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
                          const int32_t* system, const int32_t* sender, const int32_t* receiver,
                          const double* shifts, const int32_t* images, int64_t nl_version, bool need_forces,
                          bool need_virial, double* energy, double* forces, double* virial, double* node_energy) {
  // the calls that decide how many threads are best: not those that build tables
  const bool tune = auto_threads() && num_threads_ == 0 && !halo.on && !need_positions;
  const bool search = tune && ThreadPool::mine().steady(this, N + E, nl_version < 0 || nl_version != graph_version);
  chosen_threads_ = !tune    ? 0
                    : search ? tuner_.choose(N + E, need_forces || need_virial, tm_max_threads(), empty_loop_ms)
                             : tm_max_threads();
  blas::ThreadScope threads(tune ? chosen_threads_ : num_threads_);  // the call's OpenMP count, the BLAS single-threaded
  struct Tuned {  // records the call's time, also where the function returns early, but not after an exception
    ThreadTuner* tuner;
    const int64_t work;
    bool known = true;
    const int exceptions = std::uncaught_exceptions();
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~Tuned() {
      if (std::uncaught_exceptions() != exceptions || !known) return;
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (tuner) tuner->record(ms);
      ThreadPool::mine().note(ms / double(std::max<int64_t>(work, 1)));
    }
  } tuned{search ? &tuner_ : nullptr, N + E, prepared};
  outputs_ready = false;
  // Time record: a lap clock charges each interval since the last mark to a stage or an op; nothing is
  // timed with profiling off. The destructor adds the call's wall time (read separately) and counts the call.
  struct Lap {
    using clk = std::chrono::steady_clock;
    ProfileRecord* P = nullptr;  // null: profiling off
    clk::time_point t0, last;
    double mark() {
      const auto t = clk::now();
      const double ms = std::chrono::duration<double, std::milli>(t - last).count();
      last = t;
      return ms;
    }
    void stage(int s) {
      if (P) P->stage_ms[s] += mark();
    }
    ~Lap() {
      if (!P) return;
      P->total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      ++P->calls;
    }
  } lap;
  const bool prof_print = profile_env();  // TM_PROFILE=1: also the per-op lines on stderr
  if (profiling()) {
    lap.P = &profile_;
    lap.t0 = lap.last = Lap::clk::now();
  }
  const bool rebuild = nl_version < 0 || nl_version != graph_version || N != g.N || E != g.E ||
                       S != g.S;
  const bool want_split = skip_ghosts();
  // an engine-owned graph (prepare_graph): no edge arrays from the caller, the cells form the shifts
  const bool use_owned = !sender && !receiver && !shifts && !images;
  if (use_owned) {
    if (!owned || rebuild)
      throw std::invalid_argument("sender, receiver and shifts may be omitted only for the version, atom, edge and "
                                  "system counts of the last prepare_graph call");
    if (want_split != split_built)
      throw std::invalid_argument("the halo changed since prepare_graph: prepare the graph again");
  } else if (!sender || !receiver || (!shifts && !images)) {
    throw std::invalid_argument("compute needs sender, receiver and shifts (or none of them, after prepare_graph)");
  }
  if ((use_owned || images) && E > 0 && !image_cells)
    throw std::invalid_argument("integer image shifts need cells (set_image_cells)");
  if (!use_owned && (rebuild || want_split != split_built)) {
    {
      struct OrderPos {  // this call's positions order the nodes of its graph
        const double*& p;
        ~OrderPos() { p = nullptr; }
      } order_guard{order_pos_};
      order_pos_ = positions;
      build_graph(N, E, S, species, system, sender, receiver);
    }
    note_split();  // (want_split)
    graph_version = nl_version;
    halo.mapped_version = -2;
    owned = false;  // these edge arrays replace the graph prepare_graph built
    std::vector<uint8_t>().swap(ishp);
    std::vector<int8_t>().swap(ish8);
    std::vector<int32_t>().swap(ish32);
  }
  if (halo.on) halo_map();
  if (receivers_ >= 0 && (halo.on || need_forces || need_virial || need_positions))
    throw std::invalid_argument("set_owned_rows: energies only, without a domain halo or long-range ops");
  if (need_positions && atom_vir_out_)
    throw std::invalid_argument("per-atom virials (set_atom_virial_output) are not available for polar models: the "
                                "long-range strain terms belong to no atom");
  // long-range ops over a domain decomposition: this rank's owned atoms, the sums over the ranks
  // (set_halo_allreduce); without a halo the ops run on the whole structure, as before
  if (need_positions && halo.on) {
    if (!lr_domain.reduce)
      throw std::invalid_argument("long-range (polar) models with a domain halo need set_halo_allreduce (the sums over "
                                  "the ranks)");
    lr_domain.ghost = halo.ghost;
  } else if (!lr_domain.ghost.empty()) {
    lr_domain.ghost.clear();
  }
  alch_grad_ready_ = false;
  const bool alch = alch_on_;
  if (alch) {  // alchemical weights in internal order for this call
    if (int64_t(alch_user_wn.size()) != N || int64_t(alch_user_we.size()) != E)
      throw std::invalid_argument("alchemical weights: one node weight per atom and one edge weight per edge needed");
    if (halo.on || need_positions || atom_vir_out_)
      throw std::invalid_argument("alchemical weights do not run with a domain halo, long-range ops or per-atom "
                                  "virials");
    alch_we.resize(size_t(E));
    alch_wn.resize(size_t(N));
    for (int64_t e = 0; e < E; ++e) alch_we[size_t(e)] = alch_user_we[size_t(edge_perm[size_t(e)])];
    for (int64_t j = 0; j < N; ++j) alch_wn[size_t(j)] = alch_user_wn[size_t(node_perm[size_t(j)])];
    alch_ge.assign(size_t(E), 0.0);
  }
  ++call_id;
  if (detail::extend_present_elements(present, g.elem_ptr, n_elements)) prepared = false;
  if (!prepared) tuned.known = false;
  lap.stage(ProfileRecord::Graph);
  if (stage_hook_) stage_hook_(0);  // compute turbomace/timing: the graph is ready
  auto prepare_ops = [&] {
    if (!prepared) {
      last_spline_error = 0.0;
      if (const char* m = blas::thread_notice()) notify(m);  // a BLAS whose threads are not controlled
      for (auto& op : ops) op->prepare(*this, g);
      prepared = true;
      fusions_linked_ = false;  // what an op can take along may have changed
      plan_.N = -1;
    }
    lap.stage(ProfileRecord::Prepare);
  };
  if (!reachable_tables) prepare_ops();

  // ------------------------------------------------------------ geometry
  // The plan does not depend on the distances, but where the tables do their convolutions may change (below).
  const bool planned = !reachable_tables;
  if (planned) {
    plan(N, E, need_forces || need_virial);
    lap.stage(ProfileRecord::Plan);
  }
  // Y and r of the edges [e0, e1)
  const auto harmonics_of = [&, c0 = sh_yzx ? 1 : 0, c1 = sh_yzx ? 2 : 1, c2 = sh_yzx ? 0 : 2](int64_t e0, int64_t e1) {
    // (the harmonics' Cartesian input: (x, y, z), or (y, z, x) in the PolarMACE frame)
    const int64_t nY = values[Y_id].cols;
    real* const Y = values[Y_id].data.data();
    real* const r = values[r_id].data.data();
#ifdef TM_LANES
    const int c[3] = {c0, c1, c2};
    for (int64_t e = e0; e < e1; e += kLanes)
      harmonics(sh_lmax, nY, c, g.vec.data() + 3 * e, g.r.data() + e, int(std::min<int64_t>(kLanes, e1 - e)),
                Y + e * nY, r + e);
#else
    for (int64_t e = e0; e < e1; ++e) {
      const double* v = g.vec.data() + 3 * e;
      const double inv = g.r[e] > 0 ? 1.0 / g.r[e] : 0.0;
      sph::eval<real>(sh_lmax, real(v[c0] * inv), real(v[c1] * inv), real(v[c2] * inv), Y + e * nY);
      r[e] = real(g.r[e]);
    }
#endif
    if (alch)  // every conv message is linear in one harmonic: weighting Y weights the edge's messages
      for (int64_t e = e0; e < e1; ++e)
        for (int64_t k = 0; k < nY; ++k) Y[e * nY + k] *= real(alch_we[size_t(e)]);
  };
  constexpr int64_t kSome = 64;  // edges at a time, in loops over all of them
  const int64_t n_some = (E + kSome - 1) / kSome;
  owed = closing = nullptr;
  std::function<void()> check_edges;
  std::atomic<int64_t> bad_edge{E};
  const bool along = planned && !lap.P && plan_.on && plan_.edges_first >= 0 &&
                     std::none_of(ops.begin(), ops.begin() + plan_.edges_first, [&](const auto& op) { return op->reads_edges(g); });
  {
    const double* pos = positions;
    // Isolated atoms do not appear in the edge loop, but must still have finite positions.
    for (int64_t i = 0; i < N; ++i)
      for (int k = 0; k < 3; ++k)
        if (!std::isfinite(pos[3 * i + k]))
          throw std::runtime_error("geometry: nonfinite position for atom " + std::to_string(i));
    const bool need_inverse_feature = (need_forces || need_virial) && values[E_id].needs_grad;
    const double* cells = image_cells;
    if (!shifts && E > 0)
      for (int64_t k = 0; k < 9 * S; ++k)
        if (!std::isfinite(cells[k])) throw std::runtime_error("geometry: nonfinite cell of system " +
                                                               std::to_string(k / 9));
    // the shift of internal edge e (user edge ue): Cartesian from the caller, or image indices . cell
    const auto shift_of = [this, shifts, images, cells](int64_t e, int64_t ue, double* sh) {
      if (shifts) {
        for (int k = 0; k < 3; ++k) sh[k] = shifts[3 * ue + k];
        return;
      }
      int32_t n[3];
      if (images) {
        for (int k = 0; k < 3; ++k) n[k] = images[3 * ue + k];
      } else if (!ishp.empty()) {
        const int p = ishp[size_t(e)];
        n[0] = p / 9 - 1, n[1] = (p / 3) % 3 - 1, n[2] = p % 3 - 1;
      } else if (!ish8.empty()) {
        for (int k = 0; k < 3; ++k) n[k] = ish8[size_t(3 * e + k)];
      } else {
        for (int k = 0; k < 3; ++k) n[k] = ish32[size_t(3 * e + k)];
      }
      const double* c = cells + 9 * int64_t(g.system[size_t(g.receiver[size_t(e)])]);
      for (int k = 0; k < 3; ++k) sh[k] = double(n[0]) * c[k] + double(n[1]) * c[3 + k] + double(n[2]) * c[6 + k];
    };
    const auto geometry = [this, shift_of, pos, need_inverse_feature, &bad_edge](int64_t e0, int64_t e1) {
      for (int64_t e = e0; e < e1; ++e) {
        const int64_t ue = edge_perm[e];
        const int64_t s = node_perm[g.sender[e]], r = node_perm[g.receiver[e]];
        double v[3], sh[3];
        shift_of(e, ue, sh);
        bool finite = true;
        for (int k = 0; k < 3; ++k) {
          v[k] = pos[3 * r + k] - pos[3 * s + k] + sh[k];
          finite = finite && std::isfinite(sh[k]) && std::isfinite(v[k]);
        }
        const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        double len = std::sqrt(r2);
        if (!finite || !std::isfinite(r2) || r2 == 0 || (need_inverse_feature && !std::isfinite(real(1.0 / len)))) {
          int64_t known = bad_edge.load(std::memory_order_relaxed);
          while (e < known && !bad_edge.compare_exchange_weak(known, e, std::memory_order_relaxed)) {
          }
          v[0] = len = 1, v[1] = v[2] = 0;  // the call throws, after the pass that is under way
        }
        for (int k = 0; k < 3; ++k) g.vec[3 * e + k] = v[k];
        g.r[e] = len;
      }
    };
    check_edges = [this, shift_of, pos, need_inverse_feature, &bad_edge, E] {
      const int64_t bad = bad_edge.load(std::memory_order_relaxed);
      if (bad == E) return;
      const int64_t ue = edge_perm[bad];
      const int64_t s = node_perm[g.sender[bad]], r = node_perm[g.receiver[bad]];
      double v[3], sh[3];
      shift_of(bad, ue, sh);
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(sh[k]))
          throw std::runtime_error("geometry: nonfinite shift for edge " + std::to_string(ue));
        v[k] = pos[3 * r + k] - pos[3 * s + k] + sh[k];
        if (!std::isfinite(v[k]))
          throw std::runtime_error("geometry: nonfinite displacement for edge " + std::to_string(ue));
      }
      if (v[0] == 0 && v[1] == 0 && v[2] == 0)
        throw std::runtime_error("geometry: coincident atoms " + std::to_string(s) + " and " +
                                 std::to_string(r) + " on edge " + std::to_string(ue));
      const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (r2 == 0 || (std::isfinite(r2) && need_inverse_feature &&
                      !std::isfinite(real(1.0 / std::sqrt(r2)))))
        throw std::runtime_error("geometry: edge " + std::to_string(ue) +
                                 " distance is too small to evaluate safely");
      throw std::runtime_error("geometry: nonfinite squared distance for edge " + std::to_string(ue));
    };
    if (along) {
      owed = [this, geometry, harmonics_of](int64_t lo, int64_t hi) {
        geometry(g.row_ptr[lo], g.row_ptr[hi]);
        harmonics_of(g.row_ptr[lo], g.row_ptr[hi]);
      };
    } else {
      const bool both = planned && !lap.P;
      TM_PARALLEL_FOR_IF((both ? 20. : 10.) * E)
      for (int64_t q = 0; q < n_some; ++q) {
        geometry(q * kSome, std::min(E, (q + 1) * kSome));
        if (both) harmonics_of(q * kSome, std::min(E, (q + 1) * kSome));
      }
      check_edges();
    }
  }
  if (need_positions) {  // atom positions in internal order for the long-range ops
    pos.resize(size_t(3 * N));
    TM_PARALLEL_FOR
    for (int64_t j = 0; j < N; ++j)
      for (int k = 0; k < 3; ++k) pos[size_t(3 * j + k)] = positions[3 * node_perm[size_t(j)] + k];
  }
  lap.stage(ProfileRecord::Geometry);
  if (reachable_tables) {
    // g.r is current even when the graph version is unchanged. Check before the
    // first consumer, including energy-only calls and image-cell updates.
    if (prepared)
      for (const auto& op : ops)
        if (!op->covers_distances(g)) {
          prepared = false;  // re-enter preparation with current distances and saved rows
          if (env_flag("TM_DEBUG")) fprintf(stderr, "radial: uncovered distance, expanding tables\n");
          break;
        }
    prepare_ops();
  }
  if (!planned) plan(N, E, need_forces || need_virial);
  if (lap.P) {
    profile_.fwd_ms.resize(ops.size());
    profile_.bwd_ms.resize(ops.size());
  }
  lap.stage(ProfileRecord::Plan);
  if (!planned || lap.P) {
    TM_PARALLEL_FOR_IF(10. * E)
    for (int64_t q = 0; q < n_some; ++q) harmonics_of(q * kSome, std::min(E, (q + 1) * kSome));
  }
  lap.stage(ProfileRecord::Harmonics);

  // ------------------------------------------------------------ forward
  // one op's time (profiling on): recorded, and printed with TM_PROFILE=1 (the printing is its own stage)
  auto op_time = [&](const char* dir, size_t i, std::vector<double>& rec) {
    const double ms = lap.mark();
    rec[i] += ms;
    if (prof_print) {
      fprintf(stderr, "%s %-12s %8.3f ms\n", dir, ops[i]->name().c_str(), ms);
      lap.stage(ProfileRecord::Output);
    }
  };
  // rows per op: all up to the first interaction layer (its senders' inputs include ghosts), then the owned rows
  const size_t first_conv = first_conv_ == size_t(-1) ? ops.size() : first_conv_;
  const bool skip = owned_rows >= 0 && skip_ghosts();
  auto rows_for = [&](size_t i) { return skip && i >= first_conv ? owned_rows : N; };
  for (size_t i = 0; i < ops.size(); ++i) {
    auto& op = ops[i];
    g.NA = rows_for(i);
    if (plan_.on && plan_.start[0][i] == i && plan_.end[0][i] > i + 1) {
      lap.stage(ProfileRecord::Halo);
      profile_op_ = int(i);
      run_nodes(i, plan_.end[0][i], true);
      if (along && int(i) == plan_.edges_first) check_edges();
      if (lap.P) op_time("fwd", i, profile_.fwd_ms);
      i = plan_.end[0][i] - 1;
      continue;
    }
    for (int hv : halo_values(i)) halo_exchange(hv, false);  // this layer's inputs at ghosts from their owners
    lap.stage(ProfileRecord::Halo);
    profile_op_ = int(i);
    op->forward(*this, g);
    if (lap.P) op_time("fwd", i, profile_.fwd_ms);
  }

  g.NA = N;
  std::fill(energy, energy + S, 0.0);
  if (alch)
    for (int64_t j = 0; j < N; ++j) energy[g.system[j]] += alch_wn[size_t(j)] * final_node_energy[j];
  else
    for (int64_t j = 0; j < N; ++j) energy[g.system[j]] += final_node_energy[j];
  if (node_energy)
    for (int64_t j = 0; j < N; ++j) node_energy[node_perm[j]] = final_node_energy[j];
  outputs_ready = true;  // add_output values are complete (and kept through the backward pass)
  lap.stage(ProfileRecord::Energy);
  if (stage_hook_) stage_hook_(1);  // the forward pass is done
  if (!need_forces && !need_virial) return;

  // ------------------------------------------------------------ backward
  if (!plan_.on)
    for (auto& v : values) {
      if (!v.needs_grad) continue;
      if (v.grad.size() != v.data.size()) v.grad.resize(v.data.size());
      zero_grad(v);
    }
  if (!values[E_id].needs_grad) {  // energy independent of positions
    if (forces) std::fill(forces, forces + 3 * N, 0.0);
    if (virial) std::fill(virial, virial + 9 * S, 0.0);
    if (atom_vir_out_) std::fill(atom_vir_out_, atom_vir_out_ + 9 * N, 0.0);
    alch_grad_ready_ = alch;  // no edge reaches the energy: dE/dedge_w = 0
    return;
  }
  std::fill(values[E_id].grad.begin(), values[E_id].grad.end(), real(1));
  if (alch)  // dE/dE_j is the node's weight
    for (int64_t j = 0; j < N; ++j) values[E_id].grad[size_t(j)] = real(alch_wn[size_t(j)]);
  if (need_positions) {
    g_pos.assign(size_t(3 * N), 0.0);
    g_strain.assign(size_t(9 * S), 0.0);
  }
  if (halo.on)  // ghosts carry no energy
    for (int64_t j = 0; j < N; ++j)
      if (halo.ghost[size_t(j)]) values[E_id].grad[size_t(j)] = real(0);
  const int64_t K2 = 2 * int64_t(ops.size());
  // dE/dvec per edge from dE/dY and dE/dr, for the edges of the nodes [lo, hi), and each node's sum of vec (x) dE/dvec
  // for the virial, while an edge's vectors are in the caches
  double* const g_vec = dvec_rows(E);
  const bool sum_virial = need_virial && virial;
  if (sum_virial && int64_t(node_vir_.size()) < 9 * N) node_vir_.resize(size_t(9 * N));
  const auto edge_forces = [&, c0 = sh_yzx ? 1 : 0, c1 = sh_yzx ? 2 : 1, c2 = sh_yzx ? 0 : 2](int64_t lo, int64_t hi) {
    const Value& Y = values[Y_id];
    const int64_t nY = Y.cols;
    const real* gY = Y.grad.data();
    const real* gr = values[r_id].grad.data();
    const int frame[3] = {c0, c1, c2};  // as in the forward
    int64_t e = g.row_ptr[lo];
    const int64_t end = g.row_ptr[hi];
#ifdef TM_LANES
    for (; !alch && e < end; e += kLanes)
      edge_gradients(sh_lmax, nY, frame, g.vec.data() + 3 * e, g.r.data() + e, int(std::min<int64_t>(kLanes, end - e)),
                     gY + e * nY, gr + e, g_vec + 3 * e);
#endif
    for (; e < end; ++e) {
      real Yb[(sph::kMaxL + 1) * (sph::kMaxL + 1)];
      real G[3 * (sph::kMaxL + 1) * (sph::kMaxL + 1)];
      const double r = g.r[e];
      double out[3] = {0, 0, 0};  // accumulate dE/dvec in float64
      if (r > 0) {
        const double inv = 1.0 / r;
        const double unit[3] = {g.vec[3 * e] * inv, g.vec[3 * e + 1] * inv, g.vec[3 * e + 2] * inv};
        sph::eval_grad<real>(sh_lmax, real(unit[c0]), real(unit[c1]), real(unit[c2]), real(inv), Yb, G);
        double o0 = 0, o1 = 0, o2 = 0;  // gradient in the harmonics' frame, permuted once below
        if (alch) {  // gY is dE/d(w Y): dE/dY = w gY, and dE/dw = gY. Y
          const double aw = alch_we[size_t(e)];
          double ga = 0;
          for (int64_t k = 0; k < nY; ++k) {
            const double gy = gY[e * nY + k];
            const double w = aw * gy;
            ga += gy * double(Yb[k]);
            o0 += w * G[3 * k];
            o1 += w * G[3 * k + 1];
            o2 += w * G[3 * k + 2];
          }
          alch_ge[size_t(e)] += ga;
        } else {
          for (int64_t k = 0; k < nY; ++k) {
            const double w = gY[e * nY + k];
            o0 += w * G[3 * k];
            o1 += w * G[3 * k + 1];
            o2 += w * G[3 * k + 2];
          }
        }
        out[c0] += o0;
        out[c1] += o1;
        out[c2] += o2;
        for (int k = 0; k < 3; ++k) out[k] += double(gr[e]) * unit[k];
      }
      for (int k = 0; k < 3; ++k) g_vec[3 * e + k] = out[k];
    }
    for (int64_t n = lo; sum_virial && n < hi; ++n) {
      double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      for (e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) W[3 * a + b] += g.vec[3 * e + a] * g_vec[3 * e + b];
      std::copy(W, W + 9, node_vir_.data() + 9 * n);
    }
  };
  constexpr int64_t kRows = 8;  // nodes at a time, in a loop over all of them
  const int64_t n_rows = (N + kRows - 1) / kRows;
  bool edges_done = false;
  for (size_t i = ops.size(); i-- > 0;) {
    auto& op = ops[i];
    g.NA = rows_for(i);
    const size_t at = plan_.on ? plan_.start[1][i] : i;  // the op that runs now, and then the run with its first input
    may_owe = plan_.on && at > 0 && node_op_[at - 1] && plan_.end[1][at - 1] == at && plan_.start[1][at - 1] + 1 < at &&
              !halo.on && g.NA == N && !ops[at]->in.empty() && made_in(plan_.start[1][at - 1], at, ops[at]->in[0]);
    if (plan_.on && plan_.end[1][i] == i + 1 && plan_.start[1][i] < i) {
      lap.stage(ProfileRecord::ZeroGrad);
      const size_t a = plan_.start[1][i];
      profile_op_ = int(a);
      if (int(a) == plan_.edges_last && !lap.P) {
        edges_done = true;  // unless a gradient is zeroed later, which no op writes
        for (size_t t = size_t(K2 - int64_t(a)); t < plan_.zero_at.size(); ++t) edges_done = edges_done && plan_.zero_at[t].empty();
        if (edges_done) closing = edge_forces;
      }
      run_nodes(a, i + 1, false);
      if (lap.P) op_time("bwd", a, profile_.bwd_ms);
      i = a;
      continue;
    }
    if (plan_.on)  // gradients whose lifetime starts here (their first writer is this op's backward)
      for (int v : plan_.zero_at[size_t(K2 - 1 - int64_t(i))]) zero_grad(values[size_t(v)]);
    lap.stage(ProfileRecord::ZeroGrad);
    bool any = false;
    for (int k : op->in) any = any || values[k].needs_grad;
    if (any) {
      profile_op_ = int(i);
      op->backward(*this, g);
      if (lap.P) op_time("bwd", i, profile_.bwd_ms);
    }
    for (int hv : halo_values(i)) halo_exchange(hv, true);  // ghost rows' gradients to their owners
    lap.stage(ProfileRecord::Halo);
  }
  g.NA = N;
  if (plan_.on)  // gradients no op writes (read only at the end)
    for (int v : plan_.zero_at[size_t(K2)]) zero_grad(values[size_t(v)]);
  lap.stage(ProfileRecord::ZeroGrad);

  if (!edges_done) {
    TM_PARALLEL_FOR_IF(20. * E)
    for (int64_t q = 0; q < n_rows; ++q) edge_forces(q * kRows, std::min(N, (q + 1) * kRows));
  }
  alch_grad_ready_ = alch;
  lap.stage(ProfileRecord::DEdVec);
  if (need_forces && forces) {
    TM_PARALLEL_FOR_IF(5. * E)
    for (int64_t j = 0; j < N; ++j) {
      double f[3] = {0, 0, 0};
      for (int64_t e = g.row_ptr[j]; e < g.row_ptr[j + 1]; ++e)
        for (int k = 0; k < 3; ++k) f[k] -= g_vec[3 * e + k];
      for (int64_t q = g.send_ptr[j]; q < g.send_ptr[j + 1]; ++q) {
        const int64_t e = g.send_edges[q];
        for (int k = 0; k < 3; ++k) f[k] += g_vec[3 * e + k];
      }
      if (need_positions)
        for (int k = 0; k < 3; ++k) f[k] -= g_pos[size_t(3 * j + k)];
      const int64_t u = node_perm[j];
      for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
    }
  }
  if (atom_vir_out_) {  // per-atom virials: half of each edge's symmetrised vec (x) dE/dvec to each end
    // each pair (a, b) is computed once and written to both entries: computed twice, a compiler that contracts to FMA
    // (clang on arm64) rounds x_a g_b + x_b g_a and x_b g_a + x_a g_b differently and W is not exactly symmetric
    auto half = [&](double* W, int64_t e) {
      for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b) {
          const double w = 0.25 * (g.vec[3 * e + a] * g_vec[3 * e + b] + g.vec[3 * e + b] * g_vec[3 * e + a]);
          W[3 * a + b] += w;
          if (b != a) W[3 * b + a] += w;
        }
    };
    TM_PARALLEL_FOR
    for (int64_t j = 0; j < N; ++j) {
      double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      for (int64_t e = g.row_ptr[j]; e < g.row_ptr[j + 1]; ++e) half(W, e);
      for (int64_t q = g.send_ptr[j]; q < g.send_ptr[j + 1]; ++q) half(W, g.send_edges[q]);
      const int64_t u = node_perm[j];
      for (int k = 0; k < 9; ++k) atom_vir_out_[9 * u + k] = W[k];
    }
  }
  lap.stage(ProfileRecord::Forces);
  if (sum_virial) {
    // The sum has fixed parts, added in their order, so that it does not depend on the threads; a part has no cache
    // line with another one's sums.
    const int64_t nchunk = std::clamp<int64_t>(N / 1024, 1, std::max<int64_t>(64, 4096 / std::max<int64_t>(S, 1)));
    const int64_t stride = (9 * S + 15) / 8 * 8;
    std::vector<double> part(size_t(nchunk * stride), 0.0);
    TM_PARALLEL_FOR_IF(5. * N)
    for (int64_t c = 0; c < nchunk; ++c)
      for (int64_t n = N * c / nchunk; n < N * (c + 1) / nchunk; ++n)
        for (int k = 0; k < 9; ++k) part[size_t(c * stride + 9 * g.system[size_t(n)] + k)] += node_vir_[size_t(9 * n + k)];
    std::fill(virial, virial + 9 * S, 0.0);
    for (int64_t c = 0; c < nchunk; ++c)
      for (int64_t s = 0; s < S; ++s)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            const double* W = part.data() + c * stride + 9 * s;
            virial[9 * s + 3 * a + b] += 0.5 * (W[3 * a + b] + W[3 * b + a]);
          }
    if (need_positions)  // the long-range ops' strain derivatives
      for (int64_t s = 0; s < S; ++s)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b)
            virial[9 * s + 3 * a + b] +=
                0.5 * (g_strain[size_t(9 * s + 3 * a + b)] + g_strain[size_t(9 * s + 3 * b + a)]);
  }
  lap.stage(ProfileRecord::Virial);
}
TM_PREC_END

}  // namespace turbomace

#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>

namespace turbomace::hip_detail {

// Estimate the same two exact allocations counted in conv_spline_loc. Use a
// single cubic provider. A second provider could evict the first one's rows
// on every pass, and needs a separate experiment.
template <class Real, class Conv, class Radial, class Engine>
int64_t conv_location_bytes(const Engine& e, int64_t edges) {
  constexpr int64_t stride = sizeof(int32_t) + 2 * sizeof(Real);
  if (edges <= 0 || edges > INT32_MAX || edges > e.hip_loc_budget / stride ||
      !e.opt.spline || e.mixed || e.alch || e.halo.on || e.owned_rows >= 0 ||
      e.repeated_weights || e.g.counts_only || e.g.counts_built)
    return 0;
  const Radial* shared = nullptr;
  for (const auto& op : e.ops) {
    if (op->tag != "conv") continue;
    const auto* cv = dynamic_cast<const Conv*>(op.get());
    if (!cv || !cv->rtc_conv.uses_locations()) return 0;
    const auto* rad = static_cast<const Radial*>(e.values.at(size_t(cv->in[2])).provider);
    if (!rad || (shared && rad != shared)) return 0;
    shared = rad;
  }
  if (!shared || shared->exact || !shared->sp.table || shared->sp.n_out <= 0 ||
      shared->sp.short_lo || shared->sp.mxt ||
      shared->table.n / 4 / size_t(shared->sp.n_out) > INT32_MAX)
    return 0;
  return edges * stride;
}

// Retire stale capacity before planning the arena, then acquire new storage
// only after the normal graph and gradient buffers. Never keep half a cache.
template <class Engine>
void plan_conv_locations(Engine& e, int64_t edges, bool eligible) {
  e.loc_key.seq = -1;
  e.hip_loc_rows = eligible ? edges : 0;
  if (!eligible && edges > 0) ++e.hip_loc_refusals;
  if (e.loc_q.n != size_t(e.hip_loc_rows) || e.loc_t.n != 2 * size_t(e.hip_loc_rows)) {
    e.stale_graph();
    e.loc_q.release();
    e.loc_t.release();
  }
}

template <class OutOfMemory, class Engine>
void reserve_conv_locations(Engine& e) {
  if (!e.hip_loc_rows || e.loc_q.p) return;
  try {
    e.loc_q.ensure_exact(size_t(e.hip_loc_rows));
    e.loc_t.ensure_exact(2 * size_t(e.hip_loc_rows));
  } catch (const OutOfMemory&) {
    plan_conv_locations(e, e.hip_loc_rows, false);
  }
}

// loc_seq advances on every pipeline invocation, even when the graph and
// all device addresses stay the same. A grid is immutable during that run.
template <class Real, class Engine, class Input, class Spline, class Fill>
std::pair<const int32_t*, const Real*> conv_locations(Engine& e, const Input& hi, const Spline& sp, Fill fill) {
  if (!e.loc_q.p || !e.loc_t.p || !sp.table || e.gv.n0 || e.gv.N != e.g.N ||
      e.gv.N <= 0 || e.gv.N > UINT32_MAX / 128 || e.gv.E != e.hip_loc_rows || e.gv.E != e.g.E ||
      e.geo_tiled || e.y_tiled || e.skin_rows || !e.tsegs.empty() || !e.h_list.empty())
    return {};
  auto& key = e.loc_key;
  if (key.seq == e.loc_seq && key.R == sp.table && key.snd == hi.snd && key.sp == hi.sp && key.q == e.loc_q.p) {
    ++e.hip_loc_hits;
  } else {
    key.seq = -1;
    fill();
    key = {e.loc_seq, sp.table, hi.snd, hi.sp, e.loc_q.p};
    ++e.hip_loc_fills;
  }
  return {e.loc_q.p, e.loc_t.p};
}

}  // namespace turbomace::hip_detail

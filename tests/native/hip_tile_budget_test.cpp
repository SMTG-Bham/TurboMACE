// The generated chooser runs unchanged. Supply deterministic free-memory and plan sizes in place of a GPU.
#include "hip_memory.hpp"

#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <vector>

using fp = double;
constexpr int64_t GiB = int64_t(1) << 30;
namespace hip_detail = turbomace::hip_detail;
namespace turbomace::hip_detail {
struct OutOfMemory : std::runtime_error { using std::runtime_error::runtime_error; };
}

static int64_t free_now = 10 * GiB;
void hipMemGetInfo(size_t* available, size_t* total) { *available = free_now; *total = 16 * GiB; }
#define CK(expr) expr
bool env_flag(const char*) { return false; }

struct HipNativeEngineImpl {
  hip_detail::TileBudget hip_tile_budget;
  int64_t choose_key[4] = {-1}, plan_key[8] = {-1};
  int64_t last_free_after = -1, reserve_ext = 0, reusable = 0;
  int64_t chosen_rows = 0, est_S = 1, h_host_need = 0;
  bool host_room = false, h_refuse = false, h_refuse_key = false;
  bool est_f_given = false, est_wnode_free = false;
  bool h_offload = false, h_chosen = false, regrow_tiles = false, regrown = false, chosen_fallback = false;
  bool checkpoint = false;
  int h_mode = 0, node_virial = 1, regen_mode = 0, Y_id = 0;
  int64_t version = 0, cells_version = 0;
  uint32_t tile_keep = 0;
  struct DValue { int cols = 1; } values[1];
  struct Buffer { size_t n = 0; int* p = nullptr; } cl_xw;
  struct Graph {
    bool counts_only = false;
    Buffer receiver, send_edges32, send_ptr, sys_edges, sys_edge_ptr, sender, ishp, ish8, ish32;
    bool internal_shifts = false;
  } g;
  int plans = 0;
  void forget_choices() { choose_key[0] = -1; last_free_after = -1; regrown = chosen_fallback = false; }
  int64_t room_held(const char*, size_t) { return reusable - reserve_ext; }
  int64_t plan(int64_t, bool, int, bool) { ++plans; return 8 * GiB / sizeof(fp); }
  int64_t tiled_need(int64_t, int64_t, bool, int64_t rows) { return GiB * (1 + rows / 1024) / (h_offload ? 4 : 1); }
  bool choose_lazy(int64_t, int64_t, bool, int64_t, bool) { return false; }
  bool h_host_room(int64_t) { return host_room; }
  void materialise_edges() { assert(false); }
  double tile_regrow_share() { return .9; }
  int64_t lr_need_new(int64_t) { return 0; }
  int64_t sph_need(int64_t, int64_t Ne, bool grads) { return Ne * int64_t(sizeof(fp)) * (grads ? 2 : 1); }
  template <class F> bool blocks_fit(const F& need, double avail, int&) { return double(need()) <= avail; }
  bool domain_fits(int64_t, int64_t, bool, double) { return true; }
  int64_t edges_missing(int64_t) { return 0; }
  int untiled_way = -1;
  int64_t choose_tile_rows(int64_t, int64_t, bool);
};

template <class... T> int64_t rex_need(const T&...) { return 0; }
template <class... T> int64_t conv_loc_bytes(const T&...) { return 0; }
template <class... T> int64_t zbl_dv_bytes(const T&...) { return 0; }
template <class... T> int64_t conv_gx_bytes(const T&...) { return 0; }

#define __HIPCC__ 1
#include "tile_chooser.inc"

int main() {
  HipNativeEngineImpl m;
  auto select = [&] { return m.choose_tile_rows(8192, 16384, true); };
  assert(select() == 0 && select() == 0 && m.plans == 1);
  m.reserve_ext = 4 * GiB;
  assert(select() == 4096);
  free_now = 8 * GiB;
  assert(select() == 2048);
  free_now = 7 * GiB;
  assert(select() == 1024);
  free_now = 6 * GiB;
  try { select(); assert(false); } catch (const hip_detail::OutOfMemory&) {}
  m.forget_choices();  // abort_compute resets the failed plan
  free_now = 10 * GiB;
  m.reserve_ext = 0;
  assert(select() == 0);

  // Simulate 4 GiB in the planner, 3 GiB now in reusable buffers.
  m.regrow_tiles = true;
  free_now = 4 * GiB;
  assert(select() == 2048);
  m.last_free_after = 4 * GiB;
  m.reusable = 3 * GiB;
  free_now = GiB;
  assert(select() == 2048 && m.regrown);  // the stale 4 GiB reading alone would have doubled it
  m.forget_choices();
  m.reusable = 0;
  free_now = 4 * GiB;
  assert(select() == 2048);
  m.last_free_after = free_now;
  assert(select() == 4096 && m.regrown);

  // No tiles fit in 1 GiB without the host offload, which a caller that has another way refuses.
  m.forget_choices();
  m.h_mode = -1;
  m.host_room = true;
  m.tile_keep = 7;
  free_now = GiB;
  assert(select() == 2048 && m.h_offload);
  m.h_refuse = true;  // another rule: the choice above does not stand
  for (int call = 0; call < 2; ++call) {
    std::string what;
    try { select(); } catch (const hip_detail::OutOfMemory& e) { what = e.what(); }
    assert(what.find("out of memory") != std::string::npos);  // what the drivers look for
    assert(!m.h_offload && m.tile_keep == 7);
  }
  m.est_S = 2;  // several structures
  assert(select() > 0 && m.h_offload);
  m.est_S = 1;
  m.h_refuse = false;
  assert(select() > 0 && m.h_offload);
}

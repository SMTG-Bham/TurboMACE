#include "hip_conv_buffer.hpp"
#include <cassert>
#include <vector>

using namespace turbomace::hip_detail;

struct Engine {
  int64_t gh_cols = 24, hip_gh_budget = 1920, gh_chunk = 7, gh_rows = 4, hip_gh_refusals = 0;
  int64_t gh_key[7] = {};
  int gh_mode = 0, owned_rows = -1, active_tile_rows = 0, sender_chunk = 0;
  bool checkpoint = false, geo_tiled = false, y_tiled = false, energy_tiled = false;
  bool h_offload = false, gx_plan = false, regen_active = false;
  struct { bool on = false; } halo;
  struct { bool counts_only = false, counts_built = false; } g;
  int result = 0;
  bool choose_ghbuf(int64_t, int64_t edges, bool grads) {
    assert(gh_mode == -1 && gh_key[0] == -1 && grads);
    gh_key[0] = 32;
    if (result == 3) throw std::runtime_error("device lost");
    gh_rows = result == 2 ? edges / 2 : edges;
    gh_chunk = result == 2 ? 1 : 0;
    return result != 1;
  }
};

#define __global__
struct Dim { int x; } threadIdx, blockIdx, blockDim;
using fp = double;
struct ConvDev {
  int C = 2, in_dim = 8;
  int ic_off[4] = {0,2,2,2}, ic_d[4] = {1,3,3,3}, ic_m[4] = {0,0,1,2};
};
#include "hip_conv_gather.cuh"

int main() {
  assert(conv_buffer_budget(nullptr) == INT64_MAX && conv_buffer_budget("") == INT64_MAX);
  assert(conv_buffer_budget("1920") == 1920 && conv_buffer_budget("0") == 0);
  for (const char* value : {"-1","1.5","1000 ","1k","9223372036854775808"}) {
    bool rejected = false;
    try { (void)conv_buffer_budget(value); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  Engine e;
  auto plan = [&] { return plan_conv_buffer<double>(e, 32, 10, true); };
  assert(!plan_conv_buffer<double>(e, 32, 10, false));
  assert(!plan_conv_buffer<double>(e, 32, 0, true));
  assert(!plan_conv_buffer<double>(e, 32, INT64_MAX, true));
  assert(!plan_conv_buffer<double>(e, INT64_MAX, 10, true));
  assert(e.gh_mode == 0 && e.gh_rows == 0 && e.gh_chunk == 0 && e.hip_gh_refusals == 2);
  assert(plan() && e.gh_mode == 0 && e.gh_rows == 10);
  e.hip_gh_budget = 1919;
  assert(!plan() && e.hip_gh_refusals == 3);
  assert(plan_conv_buffer<float>(e, 32, 10, true));
  e.hip_gh_budget = 1920;
  for (bool* flag : {&e.g.counts_only, &e.g.counts_built, &e.halo.on, &e.checkpoint, &e.geo_tiled,
                     &e.y_tiled, &e.energy_tiled, &e.h_offload, &e.gx_plan, &e.regen_active}) {
    *flag = true;
    assert(!plan() && !e.gh_rows);
    *flag = false;
  }
  for (int* field : {&e.owned_rows,&e.sender_chunk,&e.active_tile_rows}) {
    int previous = *field;
    *field = 4;
    assert(!plan());
    *field = previous;
  }
  e.result = 1;
  assert(!plan() && !e.gh_rows && e.hip_gh_refusals == 4);
  e.result = 2;
  assert(!plan() && !e.gh_rows && !e.gh_chunk && e.hip_gh_refusals == 5);
  e.result = 3;
  bool lost = false;
  try { (void)plan(); } catch (const std::runtime_error&) { lost = true; }
  assert(lost && e.gh_mode == 0);

  // A scalar block followed by a vector block. The first sender loses
  // the unit contribution if the cancellation order ever changes.
  ConvDev c;
  std::vector<fp> rows(5*8), grad(3*8, 0.5);
  for (int col=0; col<8; ++col) {
    rows[8+col] = 1e20;
    rows[16+col] = col+1;
    rows[24+col] = -1e20;
    rows[32+col] = 10+col;
  }
  int32_t senders[] = {2,0,1}, edges[] = {0,2,1,3};
  int64_t ptr[] = {0,3,3,4};
  blockDim.x = 3;
  for (blockIdx.x=0; blockIdx.x<3; ++blockIdx.x)
    for (threadIdx.x=0; threadIdx.x<blockDim.x; ++threadIdx.x)
      k_conv_gather(3,senders,c,ptr,edges,1,rows.data(),grad.data());
  for (int n=0; n<3; ++n) {
    for (int col=0; col<8; ++col) {
      const int out = col < 2 ? n*2+col : 6+n*6+col-2;
      assert(grad[out] == 0.5 + (n == 2 ? col+1 : n == 1 ? col+10 : 0));
    }
  }
}

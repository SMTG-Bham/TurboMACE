#include "hip_conv_buffer.hpp"
#include "hip_conv_locations.hpp"
#include <cassert>
#include <memory>
#include <string>
#include <vector>

using namespace turbomace::hip_detail;

struct Oom {};
template <class T> struct Buffer {
  T* p = nullptr;
  size_t n = 0;
  bool fail = false;
  std::vector<T> data;
  void release() { data.clear(); n = 0; p = nullptr; }
  void ensure_exact(size_t size) {
    if (fail) throw Oom{};
    data.resize(size);
    p = data.data();
    n = size;
  }
};

struct Op {
  virtual ~Op() = default;
  std::string tag = "conv";
};

struct Conv : Op {
  int in[3] = {};
  struct {
    bool both = true;
    bool uses_locations() const { return both; }
  } rtc_conv;
};

struct Radial {
  bool exact = false;
  struct {
    const void* table;
    int64_t n_out = 5;
    int short_lo = 0;
    const void* mxt = nullptr;
  } sp;
  struct { size_t n = 80; } table;
};

struct Engine {
  int64_t hip_loc_budget = 60, hip_loc_rows = 0, hip_loc_fills = 0, hip_loc_hits = 0, hip_loc_refusals = 0;
  int64_t loc_seq = 1, owned_rows = -1;
  struct { bool spline = true; } opt;
  struct { bool on = false; } halo;
  bool alch = false, mixed = false, repeated_weights = false, skin_rows = false;
  bool geo_tiled = false, y_tiled = false;
  std::vector<int> tsegs, h_list;
  struct { int64_t N = 2, E = 3; bool counts_only = false, counts_built = false; } g;
  struct { int64_t N = 2, E = 3, n0 = 0; } gv;
  struct { int64_t seq = -1; const void *R = nullptr, *snd = nullptr, *sp = nullptr, *q = nullptr; } loc_key;
  struct Value { const void* provider = nullptr; };
  std::vector<Value> values;
  std::vector<std::shared_ptr<Op>> ops;
  Buffer<int32_t> loc_q;
  Buffer<double> loc_t;
  int invalidations = 0;
  void stale_graph() { ++invalidations; }
};

int main() {
  constexpr const char* option = "TM_HIP_CONV_LOC_BYTES";
  assert(conv_buffer_budget(nullptr,option,64LL<<20) == 64LL<<20);
  assert(conv_buffer_budget("0",option,1024) == 0);
  try {
    (void)conv_buffer_budget("-3",option,64);
    assert(false);
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find(option) != std::string::npos);
  }
  Engine e;
  Radial r{}, other{};
  r.sp.table = &r;
  auto a = std::make_shared<Conv>(), b = std::make_shared<Conv>();
  auto bytes = [&](int64_t n) { return conv_location_bytes<double,Conv,Radial>(e,n); };
  assert(!bytes(3));
  e.ops = {a,b};
  e.values = {{&r},{&other}};
  assert(!bytes(0) && bytes(3) == 60 && !bytes(4) && !bytes(INT64_MAX));
  assert((conv_location_bytes<float,Conv,Radial>(e,5) == 60));
  b->in[2] = 1;
  assert(!bytes(3));
  b->in[2] = 0;
  for (auto* flag : {&r.exact, &e.alch, &e.mixed, &e.g.counts_only, &e.g.counts_built, &e.halo.on,
                     &e.repeated_weights, &a->rtc_conv.both, &e.opt.spline}) {
    *flag = !*flag;
    assert(!bytes(3));
    *flag = !*flag;
  }
  r.table.n = 20ULL * (uint64_t(INT32_MAX)+1);
  assert(!bytes(3));
  r.table.n = 80;
  assert(bytes(3) == 60);

  auto prepare = [&](int64_t edges) {
    plan_conv_locations(e,edges,bytes(edges)>0);
    reserve_conv_locations<Oom>(e);
  };
  prepare(3);
  assert(e.loc_q.n == 3 && e.loc_t.n == 6 && e.invalidations == 1);
  prepare(3);
  assert(e.invalidations == 1);
  struct { const void* snd; const void* sp; } hi{a.get(),b.get()};
  int launched = 0;
  bool fail = false;
  auto apply = [&]() {
    return conv_locations<double>(e,hi,r.sp,[&] {
      if (fail) throw 13;
      ++launched;
    });
  };
  assert(apply().first == e.loc_q.p && apply().second == e.loc_t.p);
  assert(launched == 1 && e.hip_loc_fills == 1 && e.hip_loc_hits == 1);
  ++e.loc_seq;  // Same graph, different positions
  apply();
  hi.snd = &r;
  apply();
  hi.sp = &other;
  apply();
  r.sp.table = &other;
  apply();
  assert(launched == 5 && e.hip_loc_fills == 5);
  ++e.loc_seq;
  fail = true;
  try { apply(); assert(false); } catch (int error) { assert(error == 13); }
  assert(e.loc_key.seq == -1 && e.hip_loc_fills == 5);
  fail = false;
  apply();
  e.gv.n0 = 1;
  assert(!apply().first);
  e.gv.n0 = 0;
  e.tsegs.push_back(2);
  assert(!apply().first);
  e.tsegs.clear();
  e.gv.E = 2;
  assert(!apply().first && launched == 6);
  prepare(2);
  assert(e.loc_q.n == 2 && e.loc_t.n == 4);
  prepare(4);
  assert(!e.loc_q.p && !e.loc_t.p && e.hip_loc_refusals == 1);
  e.loc_t.fail = true;
  prepare(3);
  assert(!e.loc_q.p && !e.loc_t.p && !e.hip_loc_rows && e.hip_loc_refusals == 2);
  e.loc_t.fail = false;
  e.loc_q.fail = true;
  prepare(3);
  assert(!e.loc_q.p && !e.loc_t.p && !e.hip_loc_rows && e.hip_loc_refusals == 3);
  e.loc_q.fail = false;
  e.gv.E = 3;
  prepare(3);
  assert(apply().first && launched == 7);
}

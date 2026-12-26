// Use the compiler, module and stream stand-ins from hip_rtc_test.cpp.
#include "hip_rtc_symcon.hpp"

namespace symcon_test {
using namespace turbomace::hip_detail;
using namespace turbomace::hip_detail::rtc;

struct Array { void* p = nullptr; };

struct Engine {
  struct Value { Array data, grad; };
  struct Graph { Array species; int64_t N = 5; } gv;
  Value values[2];
  Value& val(int id) { return values[id]; }
  int device = 0;
  hipStream_t stream = nullptr;
  std::vector<std::string> notices;
  Family rtc_symcon;
  int hip_symcon_nodes = 0;
  void notify(const std::string& message) { notices.push_back(message); }
};

struct Op {
  struct Walk { int pb, pe; };
  struct Host {
    int n_comp = 3, n_out = 2;
    std::vector<int> blocks{0,1}, wpairs{0,1};
    std::vector<Walk> walk{{0,1},{1,2}};
  } host;
  struct Block { Array coef; };
  struct Device { int C = 32; } d;
  Block blks[2];
  Array el_slot;
  int in[1] = {0}, out = 1;
  bool dfs = true, overwrite = true;
  bool use_walk() const { return dfs; }
  bool ovw(int index) const { assert(index == 0); return overwrite; }
  std::vector<std::pair<int,int>> dfs_parts(size_t) const { return {{0,1}, {1,2}}; }
  std::string gen_part_dfs(int begin, int, bool fwd, int nodes) const {
    return std::string(fwd ? "forward" : "backward") + std::to_string(begin) + "-" + std::to_string(nodes);
  }
};

inline void run(const std::shared_ptr<CompilerLibrary>& library, const cache::Fingerprints& fingerprints) {
  Stream stream(0);
  Engine e;
  e.stream = stream.handle;
  auto& family = e.rtc_symcon;
  family.tried = true;
  family.context = std::make_shared<ProgramContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
  Op op;
  setenv("TM_HIP_RTC_SYMCON","1",1);
  unsetenv("TM_HIP_SYMCON_NODES");
  setenv("TM_JIT","0",1);
  SymconKernels ready;
  ready.prepare(e,op,false);
  assert(!ready.launch(e,op,true));
  unsetenv("TM_JIT");
  op.dfs = false;
  SymconKernels per_block;
  per_block.prepare(e,op,false);
  assert(!per_block.launch(e,op,true) && family.fallbacks == 1);
  op.dfs = true;
  const int prior = compiler_calls;
  for (auto option : {"TM_SYMCON_JIT_MAX", "TM_SYMCON_JIT_PART"}) {
    for (auto value : {"-1", "0", "1", "8oops"}) {
      setenv(option,value,1);
      SymconKernels oversized;
      oversized.prepare(e,op,true);
      assert(!oversized.launch(e,op,true));
    }
    unsetenv(option);
  }
  assert(compiler_calls == prior && family.fallbacks == 9 && e.notices.size() == 1);
  ready.prepare(e,op,false);
  assert(compiler_calls == prior+4 && modules.size() == 4 && e.hip_symcon_nodes == 1);
  bool forward = true;
  int seen = 0;
  inspect_launch = [&](unsigned grid, unsigned threads, hipStream_t s, void** args) {
    ++seen;
    assert(grid == (e.hip_symcon_nodes == 2 ? 1u : 2u) && threads == 128 && s == stream.handle);
    assert(*static_cast<int64_t*>(args[0]) == e.gv.N && *static_cast<int*>(args[1]) == 32);
    assert(args[2] == &e.gv.species.p && args[3] == &op.el_slot.p);
    assert(args[4] == &e.val(0).data.p);
    if (forward) assert(args[5] == &e.val(1).data.p);
    else {
      assert(args[5] == &e.val(1).grad.p && args[6] == &e.val(0).grad.p);
      assert(*static_cast<int*>(args[9]) == int(op.overwrite));
    }
    assert(args[forward ? 6 : 7] == &op.blks[0].coef.p);
    assert(args[forward ? 7 : 8] == &op.blks[1].coef.p);
  };
  assert(ready.launch(e,op,true));
  forward = false;
  op.blks[0].coef.p = &op;
  ready.prepare(e,op,false);
  assert(compiler_calls == prior+4 && ready.launch(e,op,false));
  op.overwrite = false;
  assert(ready.launch(e,op,false));
  assert(seen == 6 && family.context->launches == 6);
  e.gv.N = 0;
  assert(ready.launch(e,op,false) && seen == 6);
  e.gv.N = INT64_MAX;
  assert(!ready.launch(e,op,true) && seen == 6);
  e.gv.N = 5;
  setenv("TM_HIP_SYMCON_NODES","3",1);
  SymconKernels invalid;
  invalid.prepare(e,op,false);
  assert(!invalid.launch(e,op,false) && family.fallbacks == 10 && seen == 6);
  setenv("TM_HIP_SYMCON_NODES","2",1);
  SymconKernels pair;
  pair.prepare(e,op,false);
  assert(e.hip_symcon_nodes == 2 && compiler_calls == prior+8);
  assert(pair.launch(e,op,false) && seen == 8);
  unsetenv("TM_HIP_SYMCON_NODES");
  inspect_launch = {};
  unsetenv("TM_HIP_RTC_SYMCON");
}
}  // namespace symcon_test

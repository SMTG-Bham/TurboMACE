// Tiny two-output DFS forest. Exercise the actual emitter without a HIP driver.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

struct SymconOp {
  struct WalkNode { int last, depth, pb, pe; };
  struct WalkPair { int slot, blk, q; };
  struct Block { int L; std::vector<int> pM; };
  struct Irreps {
    struct Ir { int off, l; };
    std::vector<Ir> b;
  };
  // y0 = c00*a + c01*a*b, y1 = c10*a*b*a + c11*b. Input c is unused.
  std::vector<WalkNode> walk{{0,0,0,1}, {1,1,1,2}, {0,2,2,3}, {1,0,3,4}};
  std::vector<WalkPair> wpairs{{0,0,0}, {0,0,1}, {1,1,0}, {1,1,1}};
  std::vector<Block> blocks{{0,{0,0}}, {0,{0,0}}};
  std::vector<int> comp_block{0,1,2}, comp_m{0,0,0}, slot_base{0,1};
  Irreps ir_in{{{0,0},{3,0},{6,0}}}, ir_out{{{0,0},{3,0}}};
  int n_comp = 3, n_out = 2;
  bool agnostic = false;
};

template <typename fp> struct Emitter {
  SymconOp host;
#include "symcon_emit.inc"

  void emit(int nodes, size_t budget, bool agnostic) {
    host.agnostic = agnostic;
    for (bool fwd : {true, false})
      for (auto [begin,end] : dfs_parts(budget)) {
        std::cout << "// part\n" << gen_part_dfs(begin, end, fwd, nodes);
      }
  }
};

int main(int argc, char** argv) {
  if (argc != 5) return 1;
  int nodes = std::stoi(argv[2]), budget = std::stoi(argv[3]), agnostic = std::stoi(argv[4]);
  if (std::string(argv[1]) == "fp32") Emitter<float>().emit(nodes, budget, agnostic);
  else Emitter<double>().emit(nodes, budget, agnostic);
}

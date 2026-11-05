#include "conv_schedule.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

namespace {

// A hand-built host schedule: three paths, including an empty path, an unused
// input component, and two paths contributing to the same output component.
struct Block { int l; int64_t off; };
struct Irreps { int64_t dim; std::vector<Block> b; };
struct Instruction {
  int in_block, out_block, sh_off, d1;
  std::vector<int32_t> pM, pm1, pair_k, tm2;
  std::vector<double> tcg;
  std::vector<int32_t> grp_M, grp_p, mm_ptr, mm_pairs;
};
struct Host {
  int64_t C = 2, n_pairs_total = 4;
  Irreps ir_in{8, {{0, 0}, {1, 2}}}, ir_out = ir_in;
  std::vector<int64_t> t_off{0, 3, 3};
  std::vector<Instruction> ins{
      {1, 1, 4, 3, {0, 0, 2}, {0, 2, 0}, {0, 2, 3, 4}, {1, 0, 2, 1},
       {0.1, 0.2, 0.3, 0.4}, {0, 2}, {0, 2, 3}, {0, 2, 2, 3}, {0, 2, 1}},
      {0, 0, 0, 1, {}, {}, {0}, {}, {}, {}, {0}, {0, 0}, {}},
      {0, 1, 0, 1, {0}, {0}, {0, 1}, {0}, {0.5}, {0}, {0, 1}, {0, 1}, {0}},
  };
};

template <class Real>
void check() {
  const auto p = turbomace::detail::pack_conv_schedule<Real>(Host{});
  assert(p.nT == 4 && p.nci == 4 && p.nco == 4 && p.slabs == 1);
  assert((p.tptr == std::vector<int32_t>{0, 2, 3, 4, 5}));
  assert((p.pm2 == std::vector<int32_t>{5, 4, 6, 5, 0}));
  assert((p.pcg == std::vector<Real>{Real(0.1), Real(0.2), Real(0.3), Real(0.4), Real(0.5)}));
  assert((p.gk == std::vector<int32_t>{0, 2, 2, 3}));
  assert((p.gM == std::vector<int32_t>{0, 2, 0}));
  assert((p.gt == std::vector<int32_t>{0, 2, 3, 4}));
  assert((p.tm1 == std::vector<int32_t>{1, 3, 1, 0}));
  assert((p.sk == std::vector<int32_t>{0, 2, 2, 3}));
  assert((p.sm1 == std::vector<int32_t>{0, 2, 0}));
  assert((p.sg == std::vector<int32_t>{0, 2, 3, 4}));
  assert((p.sord_t == std::vector<int32_t>{0, 2, 1, 3}));
  assert((p.sord_M == std::vector<int32_t>{0, 2, 0, 0}));
  assert((p.comp_ptr == std::vector<int32_t>{0, 0, 2, 2, 3}));
  assert((p.grp_k == std::vector<int32_t>{0, 2, 0}));
  assert((p.grp_t0 == std::vector<int32_t>{0, 3, 2}));
  assert((p.grp_t1 == std::vector<int32_t>{2, 4, 3}));
  assert((p.ic_off == std::vector<int64_t>{0, 2, 2, 2}));
  assert((p.ic_d == std::vector<int32_t>{1, 3, 3, 3}));
  assert((p.ic_m == std::vector<int32_t>{0, 0, 1, 2}));
  assert(p.oc_off == p.ic_off && p.oc_d == p.ic_d && p.oc_m == p.ic_m);
}

}  // namespace

int main() {
  check<float>();
  check<double>();
}

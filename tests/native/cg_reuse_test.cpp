#include "cuda/cg_reuse.hpp"

#include <cassert>
#include <initializer_list>

namespace {
using namespace turbomace::cg_reuse;

struct Block { int l, mul = 64; };
struct Irreps { std::vector<Block> b; };
struct Entry { int h, y, m; double c; };
struct Path {
  int out_block, sh_off, in_block = 0;
  std::vector<int> m1, m2, M;
  std::vector<double> cg;
  Path(int out, int offset, std::initializer_list<Entry> entries) : out_block(out), sh_off(offset) {
    for (auto e : entries) {
      m1.push_back(e.h);
      m2.push_back(e.y);
      M.push_back(e.m);
      cg.push_back(e.c);
    }
  }
};

// Exported doubles from the ten-path CUDA receiver, with local harmonic indices.
struct Conv {
  int C = 64;
  Irreps ir_in{{{1}, {1}}}, ir_out{{{0}, {1}, {2}}};
  std::vector<Path> ins{
      {0, 1, {
          {0, 0, 0, 0.57735026918962584}, {1, 1, 0, 0.57735026918962584}, {2, 2, 0, 0.57735026918962584},
      }},
      {1, 0, {
          {0, 0, 0, 1}, {1, 0, 1, 1}, {2, 0, 2, 1},
      }},
      {1, 4, {
          {0, 0, 2, 0.54772255750516663}, {0, 1, 1, 0.54772255750516585}, {0, 2, 0, -0.31622776601683766},
          {0, 4, 0, -0.54772255750516652}, {1, 1, 0, 0.54772255750516585}, {1, 2, 1, 0.63245553203367566},
          {1, 3, 2, 0.54772255750516696}, {2, 0, 0, 0.54772255750516652}, {2, 2, 2, -0.316227766016838},
          {2, 3, 1, 0.54772255750516574}, {2, 4, 2, 0.54772255750516652},
      }},
      {2, 1, {
          {0, 0, 2, -0.40824829046386268}, {0, 0, 4, -0.70710678118654813}, {0, 1, 1, 0.70710678118654724},
          {0, 2, 0, 0.70710678118654824}, {1, 0, 1, 0.70710678118654735}, {1, 1, 2, 0.81649658092772592},
          {1, 2, 3, 0.70710678118654868}, {2, 0, 0, 0.70710678118654813}, {2, 1, 3, 0.70710678118654713},
          {2, 2, 2, -0.40824829046386313}, {2, 2, 4, 0.70710678118654813},
      }},
      {2, 9, {
          {0, 0, 4, 0.59761430466719712}, {0, 1, 3, 0.48795003647426671}, {0, 2, 2, 0.53452248382484902},
          {0, 2, 4, 0.15430334996209166}, {0, 3, 1, -0.37796447300922692}, {0, 4, 0, -0.15430334996209183},
          {0, 5, 1, -0.48795003647426688}, {0, 6, 0, -0.59761430466719723}, {1, 1, 0, 0.48795003647426671},
          {1, 2, 1, 0.61721339984836754}, {1, 3, 2, 0.65465367070797709}, {1, 4, 3, 0.61721339984836743},
          {1, 5, 4, 0.48795003647426677}, {2, 0, 0, 0.59761430466719778}, {2, 1, 1, 0.48795003647426693},
          {2, 2, 0, -0.15430334996209186}, {2, 3, 3, -0.37796447300922714}, {2, 4, 2, 0.53452248382484902},
          {2, 4, 4, -0.15430334996209186}, {2, 5, 3, 0.48795003647426721}, {2, 6, 4, 0.59761430466719789},
      }},
  };
};

template <class Real>
void check() {
  const Conv model;
  const std::vector<int> paths{0, 1, 2, 3, 4};
  auto full = [&](const Conv& c) { return make_plan<Real>(c, 16, paths); };
  const auto p = full(model);
  assert(p.high.size() == 2 && p.high.at(2).lower == 1 && p.high.at(4).lower == 3);
  assert(p.high.at(2).dot == 0 && p.high.at(4).dot == 0);
  assert(make_plan<Real>(model, 9, paths).high.size() == 1);
  assert(make_plan<Real>(model, 16, {1, 2, 3, 4}).high.empty());
  assert(make_plan<Real>(model, 16, {0, 2, 4}).high.empty());
  assert(make_plan<Real>(model, 16, {2, 0, 1}).high.empty());
  for (int i : paths) {
    const size_t remaining = i == 0 ? 0 : 1;
    Conv c = model;
    c.ins[i].in_block = 1;
    assert(full(c).high.size() == remaining);
    c = model;
    ++c.ins[i].sh_off;
    assert(full(c).high.size() == remaining);
    c = model;
    c.ins[i].M[0] = 99;
    assert(full(c).high.size() == remaining);
    c = model;
    c.ins[i].cg.back() *= 1.00001;
    assert(full(c).high.size() == remaining);
    c = model;
    c.ins[i].cg[0] = std::numeric_limits<double>::quiet_NaN();
    assert(full(c).high.size() == remaining);
  }
  Conv c = model;
  c.ins[1].m1[1] = c.ins[1].M[1] = 0;  // duplicate sparse coordinate
  assert(!full(c).high.count(2));
  c = model;
  c.ir_in.b[0].l = 2;
  assert(full(c).high.empty());
  c = model;
  c.ir_out.b[1].mul = 32;
  assert(!full(c).high.count(2));
}
}  // namespace

int main() {
  unsetenv("TM_CG_REUSE");
  assert(!requested());
  for (const char* v : {"0", "true", "01", "1 "}) {
    setenv("TM_CG_REUSE", v, 1);
    assert(!requested());
  }
  setenv("TM_CG_REUSE", "1", 1);
  assert(requested());
  assert(standard(true, false, false));
  assert(!standard(false, false, false));
  assert(!standard(true, true, false));
  assert(!standard(true, false, true));
  check<float>();
  check<double>();
}

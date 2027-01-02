// The shorter forward convolution (conv_lean.hpp) against the coupling table of MACE-MPA-0's second layer.
#include "cuda/conv_lean.hpp"

#include <cassert>
#include <initializer_list>
#include <limits>

namespace {
using namespace turbomace::conv_lean;

struct Block { int l, mul = 128; };
struct Irreps { std::vector<Block> b; };
struct Entry { int out, in, y; double c; };
struct Path {
  int in_block, out_block, sh_off;
  std::vector<int> M, m1, m2;
  std::vector<double> cg;
  Path(int in, int out, int offset, std::initializer_list<Entry> entries) : in_block(in), out_block(out), sh_off(offset) {
    for (auto e : entries) {
      M.push_back(e.out);
      m1.push_back(e.in);
      m2.push_back(e.y);
      cg.push_back(e.c);
    }
  }
};

struct Conv {
  int C = 128;
  Irreps ir_in{{{0}, {1}}}, ir_out{{{0}, {0}, {1}, {1}, {1}, {2}, {2}, {2}, {3}, {3}}};
  std::vector<Path> ins{
      {0, 0, 0, {
        {0, 0, 0, 1.0}}},
      {1, 1, 1, {
        {0, 0, 0, 0.5773502691896258}, {0, 1, 1, 0.5773502691896258}, {0, 2, 2, 0.5773502691896258}}},
      {0, 2, 1, {
        {0, 0, 0, 1.0}, {1, 0, 1, 1.0}, {2, 0, 2, 1.0}}},
      {1, 3, 0, {
        {0, 0, 0, 1.0}, {1, 1, 0, 1.0}, {2, 2, 0, 1.0}}},
      {1, 4, 4, {
        {2, 0, 0, 0.5477225575051666}, {1, 0, 1, 0.5477225575051659}, {0, 0, 2, -0.31622776601683766},
        {0, 0, 4, -0.5477225575051665}, {0, 1, 1, 0.5477225575051659}, {1, 1, 2, 0.6324555320336757},
        {2, 1, 3, 0.547722557505167}, {0, 2, 0, 0.5477225575051665}, {2, 2, 2, -0.316227766016838},
        {1, 2, 3, 0.5477225575051657}, {2, 2, 4, 0.5477225575051665}}},
      {0, 5, 4, {
        {0, 0, 0, 1.0}, {1, 0, 1, 1.0}, {2, 0, 2, 1.0}, {3, 0, 3, 1.0}, {4, 0, 4, 1.0}}},
      {1, 6, 1, {
        {2, 0, 0, -0.4082482904638627}, {4, 0, 0, -0.7071067811865481}, {1, 0, 1, 0.7071067811865472},
        {0, 0, 2, 0.7071067811865482}, {1, 1, 0, 0.7071067811865474}, {2, 1, 1, 0.8164965809277259},
        {3, 1, 2, 0.7071067811865487}, {0, 2, 0, 0.7071067811865481}, {3, 2, 1, 0.7071067811865471},
        {2, 2, 2, -0.40824829046386313}, {4, 2, 2, 0.7071067811865481}}},
      {1, 7, 9, {
        {4, 0, 0, 0.5976143046671971}, {3, 0, 1, 0.4879500364742667}, {2, 0, 2, 0.534522483824849},
        {4, 0, 2, 0.15430334996209166}, {1, 0, 3, -0.3779644730092269}, {0, 0, 4, -0.15430334996209183},
        {1, 0, 5, -0.4879500364742669}, {0, 0, 6, -0.5976143046671972}, {0, 1, 1, 0.4879500364742667},
        {1, 1, 2, 0.6172133998483675}, {2, 1, 3, 0.6546536707079771}, {3, 1, 4, 0.6172133998483674},
        {4, 1, 5, 0.48795003647426677}, {0, 2, 0, 0.5976143046671978}, {1, 2, 1, 0.48795003647426693},
        {0, 2, 2, -0.15430334996209186}, {3, 2, 3, -0.37796447300922714}, {2, 2, 4, 0.534522483824849},
        {4, 2, 4, -0.15430334996209186}, {3, 2, 5, 0.4879500364742672}, {4, 2, 6, 0.5976143046671979}}},
      {0, 8, 9, {
        {0, 0, 0, 1.0}, {1, 0, 1, 1.0}, {2, 0, 2, 1.0}, {3, 0, 3, 1.0}, {4, 0, 4, 1.0}, {5, 0, 5, 1.0},
        {6, 0, 6, 1.0}}},
      {1, 9, 4, {
        {4, 0, 0, -0.18257418583505527}, {6, 0, 0, -0.707106781186548}, {3, 0, 1, -0.44721359549995754},
        {5, 0, 1, -0.5773502691896261}, {2, 0, 2, 0.6324555320336762}, {1, 0, 3, 0.5773502691896258},
        {0, 0, 4, 0.7071067811865479}, {2, 0, 4, 0.18257418583505508}, {1, 1, 0, 0.5773502691896258},
        {2, 1, 1, 0.7302967433402214}, {3, 1, 2, 0.7745966692414833}, {4, 1, 3, 0.7302967433402212},
        {5, 1, 4, 0.577350269189626}, {0, 2, 0, 0.7071067811865486}, {2, 2, 0, -0.1825741858350553},
        {1, 2, 1, 0.5773502691896262}, {4, 2, 2, 0.6324555320336762}, {3, 2, 3, -0.44721359549995787},
        {5, 2, 3, 0.5773502691896265}, {4, 2, 4, -0.1825741858350553}, {6, 2, 4, 0.7071067811865488}}},
  };
};

// The output components of one pair: from the program's sums, and from the table
double difference(const Conv& c, const Program& p, std::array<double, 3> n, const std::array<double, 4>& h) {
  const double r = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  const auto y = harmonics(n[0] / r, n[1] / r, n[2] / r);
  const auto sums = program_sums(p, y, h);
  double worst = 0;
  for (size_t k = 0; k < 10; ++k) {
    const auto& path = c.ins[size_t(p.paths[k])];
    for (size_t m = 0; m < p.out[k].size(); ++m) {
      double x = 0;
      for (size_t q = 0; q < path.cg.size(); ++q)
        if (path.M[q] == int(m))
          x -= path.cg[q] * y[size_t(path.sh_off + path.m2[q])] * h[size_t(c.ir_in.b[size_t(path.in_block)].l + path.m1[q])];
      for (const auto& [i, f] : p.out[k][m]) x += f * sums[size_t(i)];
      worst = std::max(worst, std::abs(x));
    }
  }
  return worst;
}
}  // namespace

int main() {
  const Conv model;
  for (const bool folded : {false, true})
    for (const bool more_sums : {false, true}) {
      const auto p = make_program(model, 16, folded, more_sums);
      assert(p && p.sums == (more_sums ? 44 : 42) && p.pair.size() == 18);
      int products = 0;
      for (const auto& l : p.lines)
        for (const auto& t : l.sum) products += !t.b.empty();
      assert(products == (more_sums ? 77 : 79) - folded);  // 98 over the table
      assert(difference(model, p, {.3, -.7, .2}, {.5, 1.5, -2., .25}) < 1e-13);
      assert(difference(model, p, {0, 0, 1}, {0, 1, 1, 1}) < 1e-13);
      // Another order of the paths and blocks
      Conv c = model;
      std::swap(c.ins[1], c.ins[8]);
      std::swap(c.ir_in.b[0], c.ir_in.b[1]);
      for (auto& path : c.ins) path.in_block = 1 - path.in_block;
      const auto q = make_program(c, 16, folded, more_sums);
      assert(q && q.paths[1] == 8 && difference(c, q, {.3, -.7, .2}, {.5, 1.5, -2., .25}) < 1e-13);
    }
  auto refused = [&](auto change, int ny = 16) {
    Conv c = model;
    change(c);
    return !make_program(c, ny, true, true);
  };
  assert(refused([](Conv&) {}, 9));
  assert(refused([](Conv& c) { c.ins.pop_back(); }));
  assert(refused([](Conv& c) { c.ins[2] = c.ins[1]; }));
  assert(refused([](Conv& c) { c.ir_out.b[3].mul = 64; }));
  assert(refused([](Conv& c) { c.ir_in.b[1].l = 2; }));
  for (size_t i = 0; i < 10; ++i) {
    assert(refused([&](Conv& c) { c.ins[i].M[0] = 99; }));
    assert(refused([&](Conv& c) { c.ins[i].cg[0] = std::numeric_limits<double>::quiet_NaN(); }));
    // Another factor is refused where the program forms the terms together, and else taken behind the loop
    Conv c = model;
    c.ins[i].cg.back() *= 1.00001;
    const auto p = make_program(c, 16, true, true);
    const bool together = i == 1 || i == 4 || i == 6 || i == 7;
    assert(bool(p) != together && (!p || difference(c, p, {.3, -.7, .2}, {.5, 1.5, -2., .25}) < 1e-13));
  }
}

// A shape with two paths, three output components, repeated input channels
// and a component with no terms. Emit the production kernels for CPU replay.
#include "hip_conv_receiver.hpp"
#include <cassert>
#include <iostream>

struct Host {
  struct Block { int l = 1, off = 0; };
  struct Irreps { int dim; std::vector<Block> b{{}}; };
  struct Path {
    int w_off;
    int in_block = 0, out_block = 0, d1 = 3, d2 = 3, sh_off = 0;
    std::vector<int> M, m1, m2, pM, pm1, pair_k, tm2, grp_M, grp_p;
    std::vector<double> cg, tcg;
    std::vector<int> mm_ptr{0,0,0,0}, mm_pairs;
  };
  int C, n_pairs_total = 4;
  Irreps ir_in, ir_out;
  std::vector<Path> ins;
  std::vector<int> t_off{0,2};

  explicit Host(int channels) : C(channels), ir_in{3*C}, ir_out{3*C}, ins(2) {
    auto& a = ins[0];
    a.w_off = 0;
    a.M = {0,0,0}; a.m1 = {0,0,1}; a.m2 = a.tm2 = {0,1,1};
    a.cg = a.tcg = {.5,-.25,.75};
    a.pM = {0,0}; a.pm1 = {0,1}; a.pair_k = {0,2,3};
    a.mm_ptr = {0,1,2,2}; a.mm_pairs = {0,1};
    a.grp_M = {0}; a.grp_p = {0,2};
    auto& b = ins[1];
    b.w_off = C;
    b.M = b.pM = {0,1}; b.m1 = b.pm1 = {0,1}; b.m2 = b.tm2 = {0,1};
    b.cg = b.tcg = {1.,.5}; b.pair_k = {0,1,2};
    b.mm_ptr = {0,1,2,2}; b.mm_pairs = {0,1};
    b.grp_M = {0,1}; b.grp_p = {0,1,2};
  }
};

template <class Real> void emit(int c, bool locations) {
  namespace src = turbomace::hip_detail::rtc::conv;
  assert(src::partition_size(nullptr,32,16) == 16 && src::partition_size("",32,16) == 16);
  assert(src::partition_size("32",32,16) == 32 && src::partition_size("1",32,16) == 1);
  assert(src::partition_size("64",64,16) == 64);
  for (const char* invalid : {"-1","0","2x","+3"," 4","33","9999999999999999999999999"}) {
    bool rejected = false;
    try { (void)src::partition_size(invalid,32,16); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  Host h(c);
  src::validate(h);
  const auto p = turbomace::detail::pack_conv_schedule<Real>(h);
  const char* math =
#include "conv_types.inc"
  ;
  src::Layout layout{32,768,40,16,locations};
  for (int i : {0,1}) {
    std::cout << "// part\n" << src::forward(h,p,math,layout,i,i ? 3 : 1);
  }
  auto pieces = src::receiver_parts(h,4);
  assert(pieces.size() == 2);
  for (auto [a,b] : pieces)
    std::cout << "// receiver\n" << src::receiver<Real>(h,4,math,layout,a,b);
  for (auto [a,b] : pieces)
    std::cout << "// buffered\n" << src::receiver<Real>(h,4,math,layout,a,b,true);
  if (!locations)
    for (auto [a,b] : pieces)
      std::cout << "// reverse\n" << src::receiver<Real>(h,4,math,layout,a,b,false,true);
  bool rejected = false;
  try { (void)src::receiver<Real>(h,4,math,layout,0,2,true,true); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { (void)src::forward(h,p,math,layout,1,4); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { (void)src::receiver_parts(h,3); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { (void)src::receiver<Real>(h,1,math,layout,0,2); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  h.ins[1].w_off = c - 1;
  rejected = false;
  try { (void)src::receiver_parts(h,128); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  h.ins[0].w_off = -1;
  rejected = false;
  try { src::validate(h); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 1;
  if (std::string(argv[1]) == "fp64") emit<double>(std::stoi(argv[2]), argc == 4);
  else emit<float>(std::stoi(argv[2]), argc == 4);
}

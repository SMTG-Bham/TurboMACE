#include "hip_conv_reverse.hpp"
#include <cassert>
#include <limits>

using namespace turbomace::hip_detail;

int main() {
  ReversePairs proof;
  int32_t s[] = {0,1,1,0,2,2}, t[] = {1,0,0,1,2,2};
  double h[][3] = {{1,0,-2},{-1,0,2},{0,0,0},{0,0,0},{0,2,0},{0,-2,0}};
  auto valid = [&](int64_t serial, int64_t edges = 6) {
    return proof.check(serial,3,edges,s,t,&h[0][0]);
  };
  assert(valid(0) && proof.sorts == 1 && proof.bytes() >= 6*8);
  assert(valid(0) && proof.sorts == 1);
  assert(valid(1) && proof.sorts == 2);
  h[0][0] = 2;
  assert(!valid(1));
  h[1][0] = -2;
  assert(valid(1));
  h[0][0] = -2;
  h[1][0] = 2;
  assert(valid(1));  // Images re-ordered by a cell change
  h[0][0] = h[1][0] = h[0][2] = h[1][2] = 0;
  assert(!valid(1));  // Both directions duplicated
  assert(!valid(2,5) && !valid(2,0) && !valid(2,INT64_MAX));
  assert(valid(2,2));
  s[1] = 2;
  assert(!valid(3,2));
  s[1] = 3;
  assert(!valid(4,2));
  s[1] = 1;
  h[0][0] = std::numeric_limits<double>::quiet_NaN();
  assert(!valid(5,2));
  h[0][0] = 0;
  t[0] = 0;
  t[1] = 1;
  assert(!valid(6,2));  // Zero self images
  proof.release();
  assert(proof.bytes() == 0 && proof.rejected == 9 && proof.checks == 15);

  struct Radial {
    bool exact = false;
    struct { const void* table; } sp;
    struct { int n_el = 2; std::vector<int32_t> pair_table{0,1,1,2}; } host;
  } r{};
  assert(!reciprocal_spline(&r));
  r.sp.table = &r;
  assert(reciprocal_spline(&r));
  r.exact = true;
  assert(!reciprocal_spline(&r));
  r.exact = false;
  r.host.pair_table[2] = 3;
  assert(!reciprocal_spline(&r));
  r.host.pair_table.clear();
  assert(!reciprocal_spline(&r));
}

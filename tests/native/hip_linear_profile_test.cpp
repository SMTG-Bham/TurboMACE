#include "hip_linear_profile.hpp"
#include <cassert>

using turbomace::hip_detail::LinearProfile;

int main() {
  LinearProfile p;
  std::map<std::string, int64_t> m;
  auto element = [&]() { p.product(true, false, true, 3, 5, 2, 2, 2, 5, true); };
  element();
  p.bias(true, 3, 5);
  p.report(m);
  assert(m.empty() && p.shapes.empty());
  p.enabled = true;
  p.product(false, false, false, 0, 5, 2, 2, 5, 5, false);
  p.bias(true, 0, 5);
  element();
  p.bias(false, 1, 5);
  p.bias(true, 1, 5);
  assert(p.shapes.size() == 3);
  for (int i = 1; i < 1000; ++i) p.product(false, false, false, i, 5, 2, 2, 5, 5, false);
  element();
  p.report(m);
  assert(m.size() == LinearProfile::capacity + 1);
  assert(m.at("hip_linear_shape/0/1/0/1/3/5/2/2/2/5/1") == 2);
  assert(m.at("hip_linear_shape/1/1/0/0/1/5/0/0/0/5/1") == 1);
  assert(m.at("hip_linear_shape/1/0/0/0/1/5/0/0/0/5/1") == 1);
  assert(m.at("hip_linear_dropped") == 1002 - int(LinearProfile::capacity));
}

// The elastic band step of turbomace/band.hpp as a loop over the images.
#include "turbomace/band.hpp"

#include "turbomace/math/band_step.hpp"

namespace turbomace {
namespace {

struct One {
  static constexpr int size = 1;
  static constexpr int id = 0;
  void sum(double*, int) const {}
  double worst(double v) const { return v; }
};

}  // namespace

void band_step_host(const BandStepArgs& a) {
  for (int64_t s = 0; s < a.images; ++s) band::project(a, s, One{});
  double system[kBandMaxPairs][kBandMaxPairs + 1];
  band::mix(a, system);
  for (int64_t s = 0; a.pairs && s < a.images; ++s) band::combine(a, s, One{});
  if (a.pairs) band::limit(a);
  for (int64_t s = 0; s < a.images; ++s) band::move(a, s, One{});
  band::finish(a);
}

}  // namespace turbomace

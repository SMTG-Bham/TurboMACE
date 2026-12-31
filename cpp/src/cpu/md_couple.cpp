// Thermostats and barostats of whole systems on the CPU (turbomace/md_couple.hpp). Compiled with -ffp-contract=off
// (CMakeLists.txt).
#include "turbomace/md_couple.hpp"

#include <stdexcept>

namespace turbomace::md_couple {
namespace {

struct Loop {
  const Args& a;
  template <int64_t K, int D>
  void go() const {
    using T = Traits<K, D>;
    const int64_t* off = ptr<const int64_t>(a.offsets);
    for (int64_t s = 0; s < a.n_systems; ++s) {
      double sum[T::kSums + 1] = {};
      const double dof = K == kBussi ? ptr<const double>(a.dof)[s] : 0.0;
      Move move;
      before<K, D>(a, s, move);
      if constexpr (T::kFirst || T::kSums > 0)
        for (int64_t i = off[s]; i < off[s + 1]; ++i) {
          if constexpr (T::kFirst) move_atom<K, D>(a, i, move);
          if constexpr (T::kSums > 0) add_atom<K, D>(a, i, off[s], off[s + 1], dof, sum);
        }
      after<K, D>(a, s, sum, move);
      if constexpr (T::kLast)
        for (int64_t i = off[s]; i < off[s + 1]; ++i) move_atom<K, D>(a, i, move);
    }
  }
};

}  // namespace

void check(const Args& a) {
  const int64_t k = a.kind;
  const bool mtk = k == kMtkBefore || k == kMtkMove || k == kMtkAfter, piston = k == kPistonMove || k == kPistonKick;
  const bool melchionna = k == kMelchionnaKick || k == kMelchionnaMove, cell = k == kRescale || mtk || piston || melchionna;
  bool ok = k >= kBussi && k <= kHoover && a.offsets && a.mass && a.kt && a.vel && a.dof;
  ok = ok && (melchionna ? a.dims == 9 : a.dims == 1 || (a.dims == 3 && (mtk || piston)) || (a.dims == 9 && (mtk || k == kRescale)));
  if (k == kBussi) ok = ok && a.noise && a.kinetic && a.factor && bool(a.normals) != bool(a.chi);
  if (cell) ok = ok && a.pos && a.virial && a.cell && a.volume && (a.dims != 9 || a.cell_ref);
  if (k == kRescale) ok = ok && a.noise && a.tau > 0 && (a.dims == 1 || a.forces);
  if (mtk || piston || melchionna) ok = ok && a.momentum && a.bath_mass && (k != kPistonMove || a.noise);
  if (melchionna || (mtk && a.dims == 3)) ok = ok && a.mask;
  if (k == kHoover) ok = ok && a.xi && a.p_xi && a.q;
  if (mtk || k == kChain)
    ok = ok && a.xi && a.p_xi && a.q && a.chain_length > 0 && a.chain_steps > 0 && a.n_sub > 0 &&
         a.n_sub <= md_chain::kMaxWeights;
  if (!ok) throw std::invalid_argument("invalid step of a thermostat or barostat");
}

void apply(const Args& a) {
  check(a);
  dispatch(a, Loop{a});
}

}  // namespace turbomace::md_couple

#include "pair_constants.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "d2_data.hpp"

namespace vanderfast {

namespace {

// mctc-lib's D4 electronegativity factor of the coordination number.
constexpr double kK4 = 4.10451;
constexpr double kK5 = 19.08857;

}  // namespace

std::vector<PairConstants> make_d3_pair_constants(const ReferenceData& reference, const std::vector<int>& species_z,
                                                  const D3Parameters& parameters) {
  const std::size_t n = species_z.size();
  std::vector<PairConstants> pair(n * n);
  for (std::size_t s = 0; s < n; ++s) {
    for (std::size_t t = 0; t <= s; ++t) {
      const int zi = species_z[s];
      const int zj = species_z[t];
      PairConstants value{};
      value.rc_cn = reference.rcov(zi) + reference.rcov(zj);
      value.kappa = 3 * reference.r4r2(zi) * reference.r4r2(zj);
      value.r0_atm = D3Parameters::kRs9 * reference.rvdw(zi, zj);
      if (parameters.damping == D3Parameters::kZero || parameters.damping == D3Parameters::kZeroModified) {
        // zero damping: the radii s_r,n R0_ab of the exponent (R0_ab is the reference van der Waals radius);
        // D3M(0) also shifts the argument by beta R0_ab (``aux``, free in D3)
        value.r0_6 = parameters.rs6 * reference.rvdw(zi, zj);
        value.r0_8 = parameters.rs8 * reference.rvdw(zi, zj);
        if (parameters.damping == D3Parameters::kZeroModified) value.aux = parameters.bet * reference.rvdw(zi, zj);
      } else if (parameters.damping == D3Parameters::kD2) {
        value.rc_cn = 0.0;
        value.kappa = 0.0;
        value.r0_6 = (d2::kElements[zi].r0 + d2::kElements[zj].r0) / d2::kBohrAngstrom;
        value.r0_8 = 0.0;
        value.r0_atm = 0.0;
      } else {
        const double r0 = parameters.a1 * std::sqrt(value.kappa) + parameters.a2;
        const double r0_2 = r0 * r0;
        value.r0_6 = r0_2 * r0_2 * r0_2;
        value.r0_8 = value.r0_6 * r0_2;
      }
      pair[s * n + t] = value;
      pair[t * n + s] = value;
    }
  }
  return pair;
}

std::vector<PairConstants> make_d4_pair_constants(const D4SpeciesTables& t, const D4Parameters& parameters) {
  const std::size_t n = t.z.size();
  const double k6 = 2 * std::pow(11.28174, 2.0);
  std::vector<PairConstants> pair(n * n);
  for (std::size_t s = 0; s < n; ++s) {
    for (std::size_t u = 0; u <= s; ++u) {
      PairConstants value{};
      value.rc_cn = t.rcov[s] + t.rcov[u];
      value.kappa = 3 * t.r4r2[s] * t.r4r2[u];
      const double r0 = parameters.a1 * std::sqrt(value.kappa) + parameters.a2;
      const double r0_2 = r0 * r0;
      value.r0_6 = r0_2 * r0_2 * r0_2;
      value.r0_8 = value.r0_6 * r0_2;
      value.r0_atm = r0;
      const double x = std::fabs(t.en[s] - t.en[u]) + kK5;
      value.aux = kK4 * std::exp(-(x * x) / k6);
      pair[s * n + u] = value;
      pair[u * n + s] = value;
    }
  }
  return pair;
}

D3SpeciesTables make_d2_species(const std::vector<int>& species_z) {
  constexpr int P = D3SpeciesTables::kPad;
  const std::size_t n = species_z.size();
  D3SpeciesTables t;
  t.nref.assign(n, 1);
  t.cnref.assign(n * P, 0.0);
  t.maxmask.assign(n, 1u);
  t.c6ref.assign(n * n * P * P, 0.0);
  for (std::size_t s = 0; s < n; ++s) {
    for (std::size_t u = 0; u < n; ++u) {
      const double c6 = std::sqrt(d2::kElements[species_z[s]].c6 * d2::kElements[species_z[u]].c6);
      t.c6ref[(s * n + u) * P * P] = d2::c6_atomic(c6);
    }
  }
  return t;
}

D3SpeciesTables make_d3_species(const ReferenceData& reference, const std::vector<int>& species_z) {
  constexpr int P = D3SpeciesTables::kPad;
  const std::size_t n = species_z.size();
  D3SpeciesTables t;
  t.nref.resize(n);
  t.cnref.assign(n * P, 0.0);
  t.maxmask.assign(n, 0u);
  t.c6ref.assign(n * n * P * P, 0.0);
  for (std::size_t s = 0; s < n; ++s) {
    const int z = species_z[s];
    const int nref = reference.nref(z);
    t.nref[s] = nref;
    t.max_nref = std::max(t.max_nref, nref);
    double maximum = reference.reference_cn(z, 0);
    for (int a = 0; a < nref; ++a) {
      t.cnref[s * P + static_cast<std::size_t>(a)] = reference.reference_cn(z, a);
      maximum = std::max(maximum, reference.reference_cn(z, a));
    }
    for (int a = 0; a < nref; ++a) {
      if (reference.reference_cn(z, a) == maximum) t.maxmask[s] |= 1u << a;
    }
  }
  for (std::size_t s = 0; s < n; ++s) {
    for (std::size_t u = 0; u < n; ++u) {
      double* block = t.c6ref.data() + (s * n + u) * P * P;
      for (int a = 0; a < t.nref[s]; ++a) {
        for (int b = 0; b < t.nref[u]; ++b) block[a * P + b] = reference.c6(species_z[s], species_z[u], a, b);
      }
    }
  }
  return t;
}

}  // namespace vanderfast

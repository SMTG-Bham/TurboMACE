// Host setup of the species tables and species-pair constants shared by the host and CUDA contexts.
#pragma once

#include <vector>

#include "d4_model.hpp"
#include "vanderfast/d4_parameters.hpp"
#include "vanderfast/parameters.hpp"
#include "vanderfast/reference_data.hpp"

namespace vanderfast {

// Species-pair constants, computed once on the host in upstream operation order. The host context
// uses them directly; the CUDA models copy them into the 16-byte aligned cuda::PairConst.
struct PairConstants {
  double rc_cn;   // rcov_i + rcov_j (bohr)
  double kappa;   // 3 r4r2_i r4r2_j
  double r0_6;    // (a1 sqrt(kappa) + a2)^6
  double r0_8;    // (a1 sqrt(kappa) + a2)^8
  double r0_atm;  // ATM radius: rs9 rvdw_ij (D3) or a1 sqrt(kappa) + a2 (D4)
  double aux;     // model-specific: the D4 electronegativity factor of the CN; zero for D3
};

// [S * S] D3 pair constants of the species ``species_z`` (ascending atomic numbers).
std::vector<PairConstants> make_d3_pair_constants(const ReferenceData& reference, const std::vector<int>& species_z,
                                                  const D3Parameters& parameters);

// [S * S] D4 pair constants of the species tables ``t``.
std::vector<PairConstants> make_d4_pair_constants(const D4SpeciesTables& t, const D4Parameters& parameters);

// D3 reference tables restricted to the species ``species_z``; reference arrays are padded to kPad entries.
struct D3SpeciesTables {
  static constexpr int kPad = 8;

  int max_nref = 1;
  std::vector<int> nref;          // [S]
  std::vector<double> cnref;      // [S * kPad]
  std::vector<unsigned> maxmask;  // [S] bit a set iff cnref[a] equals the maximum reference CN
  std::vector<double> c6ref;      // [S * S * kPad * kPad], block (s, t) rows for s
};

D3SpeciesTables make_d3_species(const ReferenceData& reference, const std::vector<int>& species_z);

// DFT-D2 tables (#550): one reference per species, no coordination-number dependence; the C6 of a pair is
// sqrt(C6_i C6_j) in hartree bohr^6. The species must be H to Xe.
D3SpeciesTables make_d2_species(const std::vector<int>& species_z);

}  // namespace vanderfast

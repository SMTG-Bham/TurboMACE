// DFT-D2 constants (Grimme, J. Comput. Chem. 27, 1787 (2006), Table 1): the C6 coefficient (J nm^6 mol^-1) and
// the van der Waals radius R0 (Angstrom) of H to Xe. The pair coefficients are C6_ij = sqrt(C6_i C6_j) and the
// pair radii R0_ij = R0_i + R0_j. Elements without an entry are not supported.
#pragma once

namespace vanderfast::d2 {

constexpr int kMaxZ = 54;

struct Element {
  double c6;  // J nm^6 / mol
  double r0;  // Angstrom
};

// index = atomic number
constexpr Element kElements[kMaxZ + 1] = {
    {0.00, 0.000},                                                                   // (unused)
    {0.14, 1.001}, {0.08, 1.012},                                                    // H He
    {1.61, 0.825}, {1.61, 1.408}, {3.13, 1.485}, {1.75, 1.452}, {1.23, 1.397},       // Li Be B C N
    {0.70, 1.342}, {0.75, 1.287}, {0.63, 1.243},                                     // O F Ne
    {5.71, 1.144}, {5.71, 1.364}, {10.79, 1.639}, {9.23, 1.716}, {7.84, 1.705},      // Na Mg Al Si P
    {5.57, 1.683}, {5.07, 1.639}, {4.61, 1.595},                                     // S Cl Ar
    {10.80, 1.485}, {10.80, 1.474},                                                  // K Ca
    {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562},  // Sc Ti V Cr Mn
    {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562}, {10.80, 1.562},  // Fe Co Ni Cu Zn
    {16.99, 1.650}, {17.10, 1.727}, {16.37, 1.760}, {12.64, 1.771}, {12.47, 1.749},  // Ga Ge As Se Br
    {12.01, 1.727},                                                                  // Kr
    {24.67, 1.628}, {24.67, 1.606},                                                  // Rb Sr
    {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639},  // Y Zr Nb Mo Tc
    {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639}, {24.67, 1.639},  // Ru Rh Pd Ag Cd
    {37.32, 1.672}, {38.71, 1.804}, {38.44, 1.881}, {31.74, 1.892}, {31.50, 1.892},  // In Sn Sb Te I
    {29.99, 1.881},                                                                  // Xe
};

// Unit conversions (ASE CODATA 2014, as the bridges' kBohr and kHartree): J/mol per hartree and Angstrom per bohr.
constexpr double kBohrAngstrom = 0.5291772105638411;
constexpr double kJmolPerHartree = 27.211386024367243 * 96485.33289;

// C6 in hartree bohr^6 of a J nm^6 mol^-1 value.
constexpr double c6_atomic(double c6) {
  const double bohr6 = kBohrAngstrom * kBohrAngstrom * kBohrAngstrom * kBohrAngstrom * kBohrAngstrom * kBohrAngstrom;
  return c6 * 1.0e6 / bohr6 / kJmolPerHartree;
}

}  // namespace vanderfast::d2
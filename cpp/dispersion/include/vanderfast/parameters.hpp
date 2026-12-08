// Resolved D3(BJ) damping parameters and real-space cutoffs (atomic units).
#pragma once

#include <cstdint>

namespace vanderfast {

struct Cutoffs {
  double cn = 40.0;     // bohr
  double disp2 = 60.0;  // bohr
  double disp3 = 40.0;  // bohr
};

struct D3Parameters {
  double s6 = 1.0;
  double s8 = 0.0;
  double a1 = 0.0;
  double a2 = 0.0;   // bohr
  double s9 = 0.0;   // zero disables ATM
  double alp = 14.0; // public exponent; the BJ ATM kernel uses alp + 2
  Cutoffs cutoffs{};
  // Pair damping (#550): rational (BJ, a1/a2; D3M(BJ) is this form with its own parameters), zero (rs6/rs8,
  // exponents alp and alp + 2), modified zero (D3M(0): the zero damping with the argument r / (s_r,n R0) + bet R0)
  // or DFT-D2 (fixed C6 and R0 per element, Fermi damping of steepness d, s6 only, no coordination numbers and no
  // ATM).
  enum Damping : int { kRational = 0, kZero = 1, kD2 = 2, kZeroModified = 3 };
  int damping = kRational;
  double rs6 = 1.0;
  double rs8 = 1.0;
  double d = 20.0;
  double bet = 0.0;  // D3M(0) shift, in units of R0_ab

  static constexpr double kRs9 = 4.0 / 3.0;
  static constexpr double kWf = 4.0;
  static constexpr double kKcn = 16.0;

  void validate() const;
  bool pair_active() const noexcept;
  bool atm_active() const noexcept;
  double atm_exponent() const noexcept { return alp + 2.0; }
  std::uint64_t fingerprint() const noexcept;
};

}  // namespace vanderfast

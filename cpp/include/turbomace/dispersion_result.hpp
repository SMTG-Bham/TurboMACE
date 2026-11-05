#pragma once
// Host result of a dispersion evaluation (CUDA and host contexts).

#include <vector>

namespace turbomace {

struct DispersionResult {
  double energy = 0.0;              // eV
  std::vector<double> forces;       // [N,3], eV/Angstrom
  std::vector<double> virial;       // [3,3], dE/dstrain in eV
  std::vector<double> node_energy;  // [N], eV
  std::vector<double> charges;      // [N], D4 EEQ charges (empty for D3)
};

}  // namespace turbomace

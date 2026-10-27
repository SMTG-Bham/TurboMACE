#pragma once
#include <cstdint>
#include <vector>

namespace turbomace {
// Full neighbour list of one system (row-vector cell [3,3]); pairs i -> j with
// vec = pos[j] - pos[i] + shift @ cell, |vec| < cutoff.
void neighbor_list(int64_t N, const double* pos, const double* cell, const bool* pbc,
                   double cutoff, std::vector<int32_t>& sender, std::vector<int32_t>& receiver,
                   std::vector<int32_t>& shift);
}  // namespace turbomace

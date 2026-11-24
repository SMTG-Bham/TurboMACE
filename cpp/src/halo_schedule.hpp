#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "turbomace/env.hpp"

namespace turbomace::detail {

// TM_HALO_PAR=0 (#312): the serial halo exchange (the CPU engine's reverse pack, zeroing and owner sums in one
// thread, the element address searched per element; the LAMMPS CPU glue's image-row copies in one thread).
// Default: every pass parallel, the owner sums per distinct owned row in the same slot order, so the results are
// the same bytes. Read once per process, for the engine and the glue alike.
inline bool halo_par() {
  static const bool on = env_on("TM_HALO_PAR");
  return on;
}

inline std::vector<int> sender_reads(std::string_view kind, const std::vector<int>& inputs) {
  if (kind == "conv") return {inputs[0]};
  if (kind == "edge_mlp") return {inputs[1]};
  return {};
}

// Exchange a node value once, before its first sender-side reader after an
// interaction layer. Reverse exchange uses the same boundary after backward.
// Transport, ghost-row layouts and halo enablement belong to each backend.
template <class Ops, class Kind>
std::vector<int> halo_values(const Ops& ops, std::size_t op, Kind kind) {
  std::vector<int> out;
  const auto mine = sender_reads(kind(*ops[op]), ops[op]->in);
  if (mine.empty()) return out;
  bool layer = false;
  for (std::size_t j = 0; j < op; ++j) layer = layer || kind(*ops[j]) == "conv";
  if (!layer) return out;
  for (int value : mine) {
    bool first = true;
    for (std::size_t j = 0; j < op && first; ++j)
      for (int earlier : sender_reads(kind(*ops[j]), ops[j]->in)) first = first && earlier != value;
    if (first && std::find(out.begin(), out.end(), value) == out.end()) out.push_back(value);
  }
  return out;
}

// Floats per row of the widest value a halo exchanges (buffer sizing): the widest value that values_of(op), the
// backend's halo_values(op, any = true), names over the n_ops ops; width(value) is its row width.
template <class ValuesOf, class Width>
int64_t halo_width(std::size_t n_ops, ValuesOf&& values_of, Width&& width) {
  int64_t w = 0;
  for (std::size_t i = 0; i < n_ops; ++i)
    for (int v : values_of(i)) w = std::max(w, int64_t(width(v)));
  return w;
}

}  // namespace turbomace::detail

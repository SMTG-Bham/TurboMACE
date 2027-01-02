// D3 without a neighbour list: atoms in the order of a fine grid, whose bins along one direction form pencils, and
// kernels that find every site within a cutoff from the geometry (k_pencils.cu).
//
// A list out to 60 bohr takes 20 bytes for each of some 14,000 sites per atom, and reading it costs more time than the
// terms of a pair. Here the sites come as runs of consecutive atoms in memory. Each pair is evaluated from both ends, as
// with the list, so no atom's result depends on the order of other threads and every sum is reproducible.
#pragma once

#include "../common/pencils.hpp"
#include "../core/lattice.hpp"
#include "kernels.cuh"
#include "resources.cuh"

namespace vanderfast::cuda {

struct PencilView {
  PencilGrid grid;
  const double4_32a* pos;  // [n] in the grid's order, moved into the box; w is the species
  const int* atom;         // [n] the atom of each place in that order
  const int* bin_start;    // [bins + 1]
  std::int32_t n;
};

// What the evaluation found wrong with the positions, as bits of flags().
constexpr unsigned long long kNotFinite = 1, kFarOutside = 2, kCoincident = 4;

class PencilSearch {
 public:
  PencilSearch() = default;
  PencilSearch(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters);

  // Sort the atoms for cutoffs up to ``cutoff`` (bohr). False if the cell is too thin for it. Waits for the stream only
  // where the cell has an open direction, whose grid depends on the positions.
  bool sort(const GeometryView& geometry, const Lattice& lattice, double cutoff);

  PencilView view() const noexcept;
  unsigned long long* flags() noexcept { return scalars_.data(); }

  // Copy the flags at this point of the stream, and wait until they are there.
  void send_flags();
  unsigned long long wait_flags();

 private:
  cudaStream_t stream_ = nullptr;
  PencilGrid grid_{};
  std::int32_t n_ = 0;
  Event sent_;
  DeviceBuffer<unsigned long long> scalars_;  // the flags, and the ends of the open directions
  PinnedBuffer<unsigned long long> host_scalars_;
  DeviceBuffer<int> key_, sorted_key_, index_, atom_, bin_start_;
  DeviceBuffer<double4_32a> pos_;
  DeviceBuffer<unsigned char> sort_temp_;
};

// The stages of k_rows.cu. Arrays named here are in the grid's order, and ``acc`` is in the order of the atoms.
// Coordination numbers, and kCoincident in ``flags`` if two sites lie on each other.
void launch_pencil_cn(const PencilView& v, const ModelView& m, double cutoff, double* cn, unsigned long long* flags,
                      cudaStream_t stream);

// The references of species t for the C6 coefficient with each atom: u[(t n + j) stride + a] is the sum over the
// references b of atom j of its weight times C6(t a, s_j b).
VF_HD constexpr int reference_stride(int max_nref) { return max_nref < 2 ? max_nref : (max_nref + 1) / 2 * 2; }
void launch_pencil_contract(const PencilView& v, const ModelView& m, const double* w, double* u, cudaStream_t stream);

// The pair term: e_pair, and with ``dw`` also grad, vir and ``dEdcn``.
void launch_pencil_pair(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                        const double* u, double* dEdcn, const AccumView& acc, cudaStream_t stream);

// The gradient and virial through the coordination numbers.
void launch_pencil_cn_reverse(const PencilView& v, const ModelView& m, double cutoff, const double* dEdcn,
                              const AccumView& acc, cudaStream_t stream);

}  // namespace vanderfast::cuda

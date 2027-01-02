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
  const int4* whole;       // [n] the same as whole multiples of grid.unit, for pairs in single precision; null without
  const int* atom;         // [n] the atom of each place in that order
  const int* bin_start;    // [bins + 1]
  std::int32_t n;
  const int* rows;         // [count] the places of the atoms to evaluate; null for all
  std::int32_t count;

  // The place of the atom that a warp evaluates, or -1 beyond the last one.
  __device__ __forceinline__ int place(int warp) const { return warp >= count ? -1 : rows == nullptr ? warp : rows[warp]; }
};

// What the evaluation found wrong with the positions, as bits of flags().
constexpr unsigned long long kNotFinite = 1, kFarOutside = 2, kCoincident = 4;

class PencilSearch {
 public:
  PencilSearch() = default;
  PencilSearch(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters);

  // Sort the atoms for cutoffs up to ``cutoff`` (bohr). False if the cell is too thin for it. Waits for the stream only
  // where the cell has an open direction, whose grid depends on the positions.
  // ``single``: also the coordinates for the kernels in single precision.
  bool sort(const GeometryView& geometry, const Lattice& lattice, double cutoff, bool single);

  // The view for the ``count`` atoms of ``atoms`` (on the device) alone, or for all without.
  PencilView view() const noexcept;
  PencilView view_of(const int* atoms, std::int32_t count);
  unsigned long long* flags() noexcept { return scalars_.data(); }

  // Copy the flags at this point of the stream, and wait until they are there.
  void send_flags();
  unsigned long long wait_flags();

 private:
  cudaStream_t stream_ = nullptr;
  PencilGrid grid_{};
  std::int32_t n_ = 0;
  bool single_ = false;
  Event sent_;
  DeviceBuffer<unsigned long long> scalars_;  // the flags, and the ends of the open directions
  PinnedBuffer<unsigned long long> host_scalars_;
  DeviceBuffer<int> key_, sorted_key_, index_, atom_, bin_start_, rows_;
  DeviceBuffer<double4_32a> pos_;
  DeviceBuffer<int4> whole_;
  DeviceBuffer<unsigned char> sort_temp_;
};

// The stages of k_rows.cu. Arrays named here are in the grid's order, and ``acc`` is in the order of the atoms. With
// ``Real`` = float the terms of a pair are in single precision, and their sums in double precision but for runs of 32.
// Coordination numbers, and kCoincident in ``flags`` if two sites lie on each other.
template <class Real>
void launch_pencil_cn(const PencilView& v, const ModelView& m, double cutoff, double* cn, unsigned long long* flags,
                      cudaStream_t stream);

// The references of species t for the C6 coefficient with each atom: u[(t n + j) stride + a] is the sum over the
// references b of atom j of its weight times C6(t a, s_j b).
// Strides let one load take up to 16 bytes.
template <class Real>
VF_HD constexpr int reference_stride(int max_nref) {
  if (sizeof(Real) == sizeof(double) || max_nref < 3) return max_nref < 2 ? max_nref : (max_nref + 1) / 2 * 2;
  return max_nref <= 4 ? 4 : 8;
}
template <class Real>
void launch_pencil_contract(const PencilView& v, const ModelView& m, const double* w, Real* u, cudaStream_t stream);

// The pair term: e_pair, and with ``dw`` also grad, vir and ``dEdcn``.
template <class Real>
void launch_pencil_pair(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                        const Real* u, Real* dEdcn, const AccumView& acc, cudaStream_t stream);

// The pair term of D4, whose weights also depend on the charges (``dwq`` is their derivative), in double precision. With
// ``dw`` the derivatives by coordination number and charge are added to acc.g and acc.gq, in the order of the atoms.
void launch_pencil_pair_d4(const PencilView& v, const ModelView& m, double cutoff, const double* w, const double* dw,
                           const double* dwq, const double* u, const AccumView& acc, cudaStream_t stream);

// ``values`` with ``kRefPad`` numbers for each atom in the grid's order, from ``by_atom``.
void launch_to_grid(const PencilView& v, const double* by_atom, double* values, cudaStream_t stream);

// ``by_atom`` from ``values`` in the grid's order, and the sum of both in that order.
void launch_to_atoms(const PencilView& v, const double* values, double* by_atom, cudaStream_t stream);
template <class Real>
void launch_add_by_atom(const PencilView& v, const double* by_atom, Real* values, cudaStream_t stream);

// The gradient and virial through the coordination numbers.
template <class Real>
void launch_pencil_cn_reverse(const PencilView& v, const ModelView& m, double cutoff, const Real* dEdcn,
                              const AccumView& acc, cudaStream_t stream);

}  // namespace vanderfast::cuda

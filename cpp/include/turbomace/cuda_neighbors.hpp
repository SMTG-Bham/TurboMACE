#pragma once
// Batched CUDA cell-list neighbour search (plain C++ interface; implementation in
// cpp/src/cuda/cuda_neighbors.cu). All pointers are device pointers, ``stream`` is a cudaStream_t.
//
// The Python layer (turbomace.neighbors.cuda_neighbor_list) builds one NlSys per system on the host
// (frame, bin grid, reach), assigns atoms to bins, sorts them by bin (stable, hence
// deterministic) and calls cuda_nl_pairs twice: once to count the neighbours of each atom and once
// to fill the edges. Edge order is therefore fixed: atoms in index order, then neighbouring bins in
// loop order, then atoms in a bin in index order.
#include <cstddef>
#include <cstdint>

namespace turbomace {

// Per-system search frame. The layout is mirrored by a numpy dtype in neighbors.py (240 bytes).
struct NlSys {
  double cell[9];    // row-vector cell of the frame (identity if the system is not periodic)
  double cinv[9];    // its inverse: frac = pos @ cinv
  double fmin[3];    // first bin edge along non-periodic axes (fractional coordinate)
  double fscale[3];  // bins per unit fractional coordinate along non-periodic axes
  int64_t bin_off;   // first global bin id of this system
  int32_t n[3];      // bins per axis
  int32_t reach[3];  // neighbouring bins to scan on each side
  int32_t periodic[3];
  int32_t pad;
};
static_assert(sizeof(NlSys) == 240, "NlSys must match the numpy dtype in neighbors.py");

// error bits written to ``err`` (int32[1]): 1 nonfinite position, 2 periodic wrap overflows int32,
// 4 coincident atoms (``bad_pair`` holds the smallest i * n_atoms + j), 8 image shift overflows int32
void cuda_nl_assign(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
                    uintptr_t wrap, uintptr_t xw, uintptr_t err, uintptr_t stream);

// fill == false: write the neighbour count of every atom to ``counts_or_offsets`` (int64[n_atoms]);
// fill == true: read the exclusive scan of those counts from it and write snd/rcv (int32[E]) and
// shift (int32[E, 3]); vec = pos[rcv] - pos[snd] + shift @ cell.
void cuda_nl_pairs(bool fill, int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab,
                   uintptr_t bin_id, uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start,
                   double cutoff, bool self_interaction, uintptr_t counts_or_offsets, uintptr_t snd,
                   uintptr_t rcv, uintptr_t shift, uintptr_t err, uintptr_t bad_pair, uintptr_t stream,
                   int64_t receiver_limit = -1);  // >= 0: only pairs whose receiver index is below it

// Systems of up to 4096 atoms: assignment, stable sort by bin and bin offsets in one block (``status`` int64[4] is set up
// here: [0] error bits, [2] smallest coincident pair; see cuda_nl_pairs for ``err`` = (int32*)status, ``bad_pair`` =
// status + 2), then ``cuda_nl_scan``: exclusive scan of the counts into ``starts`` and the edge total into status[1].
void cuda_nl_prep_small(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab, int64_t total_bins,
                        uintptr_t bin_id, uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start,
                        uintptr_t status, uintptr_t stream);
// Medium-size lists on SM80 and SM100. Query scratch storage with workspace=0.
// Reuse counts and starts as sorted keys and input indices before the pair pass.
size_t cuda_nl_radix(int n, int bins, uintptr_t keys, uintptr_t sorted, uintptr_t ids, uintptr_t order,
                     uintptr_t offsets, uintptr_t status, uintptr_t workspace, size_t bytes, uintptr_t stream);
// The stable bin order of any number of atoms below 2^31 and the bins' first positions in it: ``bin_id`` int64 [n] is
// read, ``order`` int64 [n] and ``bin_start`` int64 [bins + 1] are written. Allocates 16 bytes per atom of scratch and
// frees it (synchronizes).
void cuda_nl_sort(int64_t n, int64_t bins, uintptr_t bin_id, uintptr_t order, uintptr_t bin_start, uintptr_t stream);
// A domain's counts-only search: from the neighbours of every row (``counts``) and those below row ``n_owned``
// (``ghosts``), both int64 [n], to the owned rows' neighbours and how many of them are ghosts, 0 in the ghosts' rows.
void cuda_nl_ghosts(int64_t n, int64_t n_owned, uintptr_t counts, uintptr_t ghosts, uintptr_t stream);
// ``total`` (int64) = the sum of ``counts`` [n].
void cuda_nl_total(int64_t n, uintptr_t counts, uintptr_t total, uintptr_t stream);
void cuda_nl_scan(int64_t n_atoms, uintptr_t counts, uintptr_t starts, uintptr_t status, uintptr_t stream);

// The engine's own search (prepare_graph_search), after cuda_nl_prep_small and the count pass of cuda_nl_pairs: the row
// offsets of its receivers (row n is input atom perm[n], int64; ``row_ptr`` int64 [N + 1]; the total in status[1], the
// largest degree in status[3]), then every row's edges in the order of the stored graph. ``snd``/``rcv`` int32 [E] in
// internal ids (``inv``: internal id of an input atom, int32), image indices as one byte (``shift1``) or, when that is 0,
// three int8 per edge (``shift8``). Nothing is written for a list of more than ``capacity`` edges. ``err`` bits: 32 a row
// with more than 256 edges or another count, 64 an index outside [-1, 1], 128 an index outside int8.
void cuda_nl_row_scan(int64_t n_atoms, uintptr_t counts, uintptr_t perm, uintptr_t row_ptr, uintptr_t status,
                      uintptr_t stream);
void cuda_nl_rows(int64_t n_atoms, uintptr_t system, uintptr_t tab, uintptr_t bin_id, uintptr_t wrap, uintptr_t xw,
                  uintptr_t order, uintptr_t bin_start, double cutoff, uintptr_t perm, uintptr_t inv, uintptr_t row_ptr,
                  int64_t capacity, uintptr_t snd, uintptr_t rcv, uintptr_t shift1, uintptr_t shift8, uintptr_t err,
                  uintptr_t stream);

// Up to 262144 atoms: the fractional extent of every system's atoms in one block. ``cinv`` is float64
// [n_systems, 9] (frac = pos @ cinv), ``out`` uint64 [7 n_systems + 1]: minima and maxima per system and axis as
// float64 bit patterns, the atom counts, and a flag for a nonfinite coordinate.
void cuda_nl_extent(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t cinv, int64_t n_systems,
                    uintptr_t out, uintptr_t stream);

#ifdef __CUDACC__
// The pair test of the search, shared with the engine's per-tile edge regeneration: explicit rounding
// (no contraction into FMAs), so both evaluate it bit for bit alike. ``q`` is the bin wrap seen from the
// sender ``i``, ``xi``/``xj`` the wrapped positions; returns |xj + q @ cell - xi|^2.
__device__ __forceinline__ double nl_pair_r2(const NlSys& T, int q0, int q1, int q2, const double* xj,
                                             const double* xi) {
  double d[3];
  for (int k = 0; k < 3; ++k) {
    const double sk = __dadd_rn(__dadd_rn(__dmul_rn(double(q0), T.cell[k]), __dmul_rn(double(q1), T.cell[3 + k])),
                                __dmul_rn(double(q2), T.cell[6 + k]));
    d[k] = __dsub_rn(__dadd_rn(xj[k], sk), xi[k]);
  }
  return __dadd_rn(__dadd_rn(__dmul_rn(d[0], d[0]), __dmul_rn(d[1], d[1])), __dmul_rn(d[2], d[2]));
}
#endif

}  // namespace turbomace

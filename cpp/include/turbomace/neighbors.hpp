#pragma once
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace turbomace {
// An allocator that leaves elements uninitialised on resize (default-initialisation): the neighbour list
// writes its output arrays in parallel, so a serial zero fill first would only cost time.
template <class T>
struct NoInitAlloc : std::allocator<T> {
  template <class U>
  struct rebind {
    using other = NoInitAlloc<U>;
  };
  NoInitAlloc() = default;
  template <class U>
  NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
  template <class U>
  void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
    ::new (static_cast<void*>(p)) U;
  }
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
  }
};
using NlVec = std::vector<int32_t, NoInitAlloc<int32_t>>;

// Full neighbour list of one system (row-vector cell [3,3]); pairs i -> j with
// vec = pos[j] - pos[i] + shift @ cell, |vec| < cutoff. The edge order (and the error reported for a bad
// input) does not depend on the number of threads. TM_NL_PAR=0 selects the earlier implementation (serial
// setup and concatenation), which returns the same edges in the same order. A periodic cell must be invertible,
// except that a partially periodic one may be singular along its non-periodic directions (a zero c vector of a
// slab, #490): the search then completes those rows with unit vectors orthogonal to the periodic ones; the shifts
// along them are zero, so the edges do not depend on those rows.
void neighbor_list(int64_t N, const double* pos, const double* cell, const bool* pbc,
                   double cutoff, NlVec& sender, NlVec& receiver, NlVec& shift);

// Neighbour lists of `nsys` systems in one call: system s holds atoms [atom_off[s], atom_off[s+1]) of `pos`,
// with cell cells[9 s ..] and periodicity pbc[3 s ..] (nonzero = periodic). Systems without atoms are
// skipped (not checked). The result is each system's neighbor_list, in system order, with atom indices offset
// by atom_off[s]; edge_off[s] .. edge_off[s+1] are the edges of system s. Systems under 256 atoms are searched
// in parallel, one per thread; larger ones one after another, each with all threads. An error is that of the
// lowest-numbered failing system.
void neighbor_list_batch(int64_t nsys, const int64_t* atom_off, const double* pos, const double* cells,
                         const uint8_t* pbc, double cutoff, NlVec& sender, NlVec& receiver, NlVec& shift,
                         std::vector<int64_t>& edge_off);

// Resource admission of the image enumeration (#490). The search takes every periodic image within the cutoff
// (ceil(cutoff / plane spacing) on each side of each periodic direction) of every atom as a candidate point. Before
// it allocates anything it raises std::runtime_error ("neighbour list: periodic image count exceeds ...") when the
// image count does not fit int32 ("... integer range") or images x atoms exceeds nl_point_limit(thin) ("... the
// enumeration limit"; up to 40 bytes per point). A thin cell (a periodic direction needs more than one image on each
// side: its plane spacing is below the cutoff) keeps nearly every enumerated point in the search box, so it is
// admitted up to kNlMaxThinPoints (2^28, about 11 GB at 40 bytes); any other cell keeps only the points within the
// cutoff of the box (its 27 x atoms enumeration is mostly discarded) and is admitted up to kNlMaxPoints, so a
// bulk structure of up to 79.5 million atoms is searched. TM_NL_MAX_POINTS replaces either limit when it is larger
// (read at every call; smaller values are ignored).
constexpr int64_t kNlMaxPoints = (int64_t(1) << 31) - 1;
constexpr int64_t kNlMaxThinPoints = int64_t(1) << 28;
int64_t nl_point_limit(bool thin = false);
}  // namespace turbomace

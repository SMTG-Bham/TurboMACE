// Directed, image-aware neighbour graph in banded CSR form.
#pragma once

#include <array>
#include <cstdint>

#include "resources.cuh"
#include "views.cuh"

namespace vanderfast::cuda {

enum View : int { kViewCn = 0, kViewPair = 1, kViewAtm = 2, kViewCount = 3 };

// Nested radius bands. Each row stores band 0 first, then band 1, ...; a
// view is the prefix of bands up to and including ``view_band[v]``.
struct BandSpec {
  int n_bands = 0;
  double radius2[3] = {0.0, 0.0, 0.0};
  int view_band[kViewCount] = {-1, -1, -1};  // -1: view inactive
  int canonical_atm = 0;  // ATM work items over upper sites only
  int whole = 2;          // the last band with all sites: beyond it a row holds only the upper ones
  int split = 0;          // the sites of band 0 that are not upper come first, so that the upper ones end the row
  double axis[3] = {0.0, 0.0, 0.0};  // x . axis: fractional coordinate along the first cell vector, for the order of sites
};

struct ImageBox {
  int range[3] = {0, 0, 0};
  long long images = 1;  // product of (2 range + 1)
};

// Parts of a row in their order, with their sizes in ``counts``: the bands, or with ``split`` the other sites of band 0, its
// upper ones, and band 1.
inline int parts_until(const BandSpec& bands, int band) { return bands.split != 0 ? band + 2 : band + 1; }

// Binning of the search basis for the cell-list builder. Active directions
// use wrapped fractional coordinates; inactive directions use the projection
// onto the orthonormal completion vectors (bohr).
struct CellGrid {
  double inverse[9] = {};  // search-basis inverse (row-vector convention)
  double origin[3] = {0.0, 0.0, 0.0};
  double scale[3] = {1.0, 1.0, 1.0};  // bins per unit of the coordinate
  int nb[3] = {1, 1, 1};
  int reach[3] = {0, 0, 0};
  int periodic[3] = {0, 0, 0};
  long long bins() const { return static_cast<long long>(nb[0]) * nb[1] * nb[2]; }
};

// Where the edges go.
struct SiteTarget {
  unsigned* sites;
  unsigned* high;  // null if their bits are all 0
  SiteCode code;
};

// Build bands from per-view radii (bohr); non-positive radii disable a view.
BandSpec make_bands(const std::array<double, kViewCount>& radius);

class NeighborGraph {
 public:
  NeighborGraph() = default;
  NeighborGraph(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters);

  // Move the atoms by ``shift`` [4 n], whole cell vectors: new ones at every build, and those of the last build for the
  // positions of the next evaluations. The edges belong to the moved atoms.
  void set_shift(const std::int32_t* shift, std::size_t n);
  void move(const GeometryView& geometry, double4_32a* positions);

  // The atoms whose triangles the next builds hold, those with a number other than 0 in ``own`` [n]; all for null. The rows
  // of the others end with the last band that has all sites (``BandSpec::whole``).
  void set_rows(const int* own) noexcept { own_ = own; }

  // The sites that each atom sees in the next brute-force builds: the atoms from partners[i].x up to partners[i].y. All for
  // null. ``partners`` [n].
  void set_partners(const int2* partners) noexcept { partners_ = partners; }
  bool has_partners() const noexcept { return partners_ != nullptr; }

  // Brute-force build over all atoms and images. Synchronises once to size
  // the edge array. Returns the minimum squared distance between distinct sites.
  double build_brute_force(const GeometryView& geometry, const ImageBox& box, const BandSpec& bands);

  // Cell-list build: bins of wrapped fractional coordinates and an unbounded
  // periodic stencil, so cutoffs larger than the cell yield every image once.
  double build_cell_bins(const GeometryView& geometry, const ImageBox& box, const CellGrid& grid, const BandSpec& bands);

  GraphView view() const noexcept;
  std::int64_t edges(View view) const noexcept { return view_edges_[view]; }
  std::int64_t total_edges() const noexcept { return total_edges_; }
  std::int64_t atm_items() const noexcept { return atm_items_total_; }
  std::int64_t cn_items() const noexcept { return cn_items_total_; }
  std::int64_t pair_items() const noexcept { return pair_items_total_; }
  const long long* cn_item_prefix() const noexcept { return cn_prefix_.data(); }
  const long long* pair_item_prefix() const noexcept { return pair_prefix_.data(); }
  const long long* atm_item_prefix() const noexcept { return item_prefix_.data(); }
  std::int64_t capacity() const noexcept { return static_cast<std::int64_t>(sites_.capacity()); }
  const BandSpec& bands() const noexcept { return bands_; }

  // Copy the full graph to the host, for the atoms before they moved (debugging and tests).
  void download(std::vector<long long>& row_ptr, std::vector<int4>& edges) const;

 private:
  cudaStream_t stream_ = nullptr;
  BandSpec bands_{};
  const int* own_ = nullptr;
  const int2* partners_ = nullptr;
  std::int64_t total_edges_ = 0;
  std::int64_t atm_items_total_ = 0;
  std::int64_t cn_items_total_ = 0;
  std::int64_t pair_items_total_ = 0;
  std::int64_t view_edges_[kViewCount] = {0, 0, 0};
  DeviceBuffer<int> counts_;
  DeviceBuffer<long long> totals_;
  DeviceBuffer<long long> row_ptr_;
  DeviceBuffer<long long> items_;
  DeviceBuffer<long long> item_prefix_;
  DeviceBuffer<long long> cn_items_;
  DeviceBuffer<long long> cn_prefix_;
  DeviceBuffer<long long> pair_items_;
  DeviceBuffer<long long> pair_prefix_;
  DeviceBuffer<unsigned> sites_, high_;
  SiteCode code_;
  DeviceBuffer<int4> shift_;
  DeviceBuffer<int> len_[kViewCount];
  DeviceBuffer<int> upper_;
  DeviceBuffer<unsigned long long> scalars_;  // band totals[3], min r2 bits
  DeviceBuffer<unsigned char> scan_temp_;
  DeviceBuffer<int> bin_key_;
  DeviceBuffer<int> sorted_key_;
  DeviceBuffer<int> atom_index_;
  DeviceBuffer<int> sorted_atom_;
  DeviceBuffer<int4> wrap_;
  DeviceBuffer<int> bin_start_;
  DeviceBuffer<unsigned char> sort_temp_;

  // Null where the upper sites are the end of each row.
  int* upper() const noexcept { return bands_.whole < 0 || bands_.split != 0 ? nullptr : const_cast<int*>(upper_.data()); }
  void begin_build(const GeometryView& geometry, const ImageBox& box, const BandSpec& bands);
  double finish_build(const GeometryView& geometry, const BandSpec& bands);
  SiteTarget target();
  void order_rows(const GeometryView& geometry);

  PinnedBuffer<unsigned long long> host_scalars_;
};

}  // namespace vanderfast::cuda

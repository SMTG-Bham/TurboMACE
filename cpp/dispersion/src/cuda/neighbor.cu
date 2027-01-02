#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/d3_math.hpp"
#include "../core/neighbor_reuse.hpp"
#include "cub_primitives.cuh"
#include "cuda_check.cuh"
#include "neighbor.cuh"

namespace vanderfast::cuda {

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kRowItems = 256;  // edges per row work item (kRowChunk)

__device__ __forceinline__ math::Vec3 load(const double4_32a* pos, int i) {
  const double4_32a p = pos[i];
  return {p.x, p.y, p.z};
}

__device__ __forceinline__ void decode_image(long long m, const ImageBox& box, int& a, int& b, int& c) {
  const long long s1 = 2 * box.range[1] + 1;
  const long long s2 = 2 * box.range[2] + 1;
  const long long m0 = m / (s1 * s2);
  const long long rest = m - m0 * s1 * s2;
  const long long m1 = rest / s2;
  a = static_cast<int>(m0) - box.range[0];
  b = static_cast<int>(m1) - box.range[1];
  c = static_cast<int>(rest - m1 * s2) - box.range[2];
}

// Canonical ATM anchor: site (j, n) is "upper" relative to centre (i, 0) when it lies further along the first cell
// vector, in whole steps of 2^-36 of it, or else when j > i, or j == i and n is lexicographically positive. The order
// is translation compatible, so each triangle has exactly one anchor at which both other vertices are upper. The upper
// sites of every centre fill one half of its sphere, in which five of eight pairs of sites are within the cutoff of
// each other. With j > i alone it would be fewer than half, as the sites of the first atoms fill the whole sphere.
__device__ __forceinline__ long long along(const BandSpec& bands, math::Vec3 x) {
  return llrint((x.x * bands.axis[0] + x.y * bands.axis[1] + x.z * bands.axis[2]) * 68719476736.0);
}
__device__ __forceinline__ bool upper_site(long long from, long long to, int i, int j, int a, int b, int c) {
  const long long site = to + static_cast<long long>(a) * 68719476736LL;
  if (site != from) return site > from;
  return j > i || (j == i && (a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0)))));
}

__device__ __forceinline__ bool in_atm_view(int band, const BandSpec& bands) {
  return band >= 0 && band <= bands.view_band[2];
}

__device__ __forceinline__ int band_of(double r2, const BandSpec& bands) {
  if (bands.n_bands > 0 && r2 <= bands.radius2[0]) return 0;
  if (bands.n_bands > 1 && r2 <= bands.radius2[1]) return 1;
  if (bands.n_bands > 2 && r2 <= bands.radius2[2]) return 2;
  return -1;
}

// Whether an atom's triangles are left out (NeighborGraph::set_rows).
__device__ __forceinline__ bool left_out(const int* own, int i) { return own != nullptr && own[i] == 0; }

// The part of a row that holds a site, or -1 if it has none (parts_until). ``others``: of an atom without triangles.
__device__ __forceinline__ int part_of(int band, bool up, bool others, const BandSpec& bands) {
  if (band > bands.whole && (!up || others)) return -1;
  return bands.split != 0 && (band > 0 || up) ? band + 1 : band;
}

__global__ void move_kernel(GeometryView g, const int4* __restrict__ shift, double4_32a* __restrict__ pos) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= g.n) return;
  const int4 s = shift[i];
  double4_32a p = pos[i];
  p.x += s.x * g.cell[0] + s.y * g.cell[3] + s.z * g.cell[6];
  p.y += s.x * g.cell[1] + s.y * g.cell[4] + s.z * g.cell[7];
  p.z += s.x * g.cell[2] + s.y * g.cell[5] + s.z * g.cell[8];
  pos[i] = p;
}

// The candidates of centre i: all atoms in every image, or the atoms of its own range.
__device__ __forceinline__ void candidates(const GeometryView& g, const ImageBox& box, const int2* partners, int i,
                                           long long& begin, long long& end) {
  begin = partners != nullptr ? partners[i].x : 0;
  end = partners != nullptr ? partners[i].y : box.images * g.n;
}

// Visit candidate (j, n) number t of centre i; returns its band or -1.
__device__ __forceinline__ int classify(const GeometryView& g, const ImageBox& box,
                                        const BandSpec& bands, int i, math::Vec3 xi, long long t,
                                        int& j, int& a, int& b, int& c, double& r2) {
  const long long m = t / g.n;
  j = static_cast<int>(t - m * g.n);
  decode_image(m, box, a, b, c);
  r2 = DBL_MAX;
  if (j == i && a == 0 && b == 0 && c == 0) return -1;
  r2 = math::norm2(math::site_displacement(xi, load(g.pos, j), a, b, c, g.cell));
  return band_of(r2, bands);
}

__global__ void count_kernel(GeometryView g, ImageBox box, BandSpec bands, const int* __restrict__ own,
                             const int2* __restrict__ partners, int* __restrict__ counts,
                             unsigned long long* __restrict__ scalars) {
  const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (warp >= g.n) return;
  const int i = warp;
  const math::Vec3 xi = load(g.pos, i);
  const long long from = along(bands, xi);
  const bool others = left_out(own, i);
  long long first, total;
  candidates(g, box, partners, i, first, total);
  if (others && bands.whole < 0) total = first;
  int count0 = 0, count1 = 0, count2 = 0, count3 = 0;
  double min_r2 = DBL_MAX;
  for (long long t = first + lane; t < total; t += kWarp) {
    int j, a, b, c;
    double r2;
    const int band = classify(g, box, bands, i, xi, t, j, a, b, c, r2);
    min_r2 = fmin(min_r2, r2);
    const bool up = in_atm_view(band, bands) && upper_site(from, along(bands, load(g.pos, j)), i, j, a, b, c);
    const int part = part_of(band, up, others, bands);
    count0 += part == 0;
    count1 += part == 1;
    count2 += part == 2;
    count3 += up && !others;
  }
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    count0 += __shfl_down_sync(kFullMask, count0, offset);
    count1 += __shfl_down_sync(kFullMask, count1, offset);
    count2 += __shfl_down_sync(kFullMask, count2, offset);
    count3 += __shfl_down_sync(kFullMask, count3, offset);
    min_r2 = fmin(min_r2, __shfl_down_sync(kFullMask, min_r2, offset));
  }
  if (lane == 0) {
    counts[4 * i] = count0;
    counts[4 * i + 1] = count1;
    counts[4 * i + 2] = count2;
    counts[4 * i + 3] = count3;
    atomicMin(scalars + 3, static_cast<unsigned long long>(__double_as_longlong(min_r2)));
  }
}

__global__ void totals_kernel(const int* __restrict__ counts, int n, BandSpec bands,
                              long long* __restrict__ totals, int* __restrict__ len_cn,
                              int* __restrict__ len_pair, int* __restrict__ len_atm,
                              long long* __restrict__ items, long long* __restrict__ cn_items,
                              long long* __restrict__ pair_items,
                              unsigned long long* __restrict__ scalars) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i > n) return;
  if (i == n) {
    totals[n] = 0;
    items[n] = 0;
    cn_items[n] = 0;
    pair_items[n] = 0;
    return;
  }
  int prefix[4] = {0, 0, 0, 0};
  for (int band = 0; band < 3; ++band) prefix[band + 1] = prefix[band] + counts[4 * i + band];
  totals[i] = prefix[3];
  int* lens[3] = {len_cn, len_pair, len_atm};
  for (int view = 0; view < 3; ++view) {
    lens[view][i] = bands.view_band[view] < 0 ? 0 : prefix[bands.split + bands.view_band[view] + 1];
  }
  long long atm = (len_atm[i] + kAtmItemWidth - 1) / kAtmItemWidth;
  if (bands.canonical_atm) {
    atm = 0;
    const int sites = counts[4 * i + 3];
    for (int first = 0; first < sites; first += kAtmCanonicalWidth) atm += atm_pieces(sites, first);
  }
  items[i] = atm;
  // Every centre gets at least one CN item so that its CN is always written.
  cn_items[i] = max(1, (len_cn[i] + kRowItems - 1) / kRowItems);
  pair_items[i] = (len_pair[i] + kRowItems - 1) / kRowItems;
  for (int band = 0; band < 3; ++band) {
    if (counts[4 * i + band] != 0) {
      atomicAdd(scalars + band, static_cast<unsigned long long>(counts[4 * i + band]));
    }
  }
}

// Warp-aggregated append of one candidate per lane into its part of the row, recording
// upper ATM sites (row-relative edge offsets) in the canonical-anchor list,
// unless ``upper`` is null because they end the row.
__device__ __forceinline__ void append(int part, int4 record, bool up, long long row, unsigned below,
                                       long long& cursor0, long long& cursor1, long long& cursor2,
                                       long long& cursor_up, const SiteTarget& target,
                                       int* __restrict__ upper) {
  const unsigned mask0 = __ballot_sync(kFullMask, part == 0);
  const unsigned mask1 = __ballot_sync(kFullMask, part == 1);
  const unsigned mask2 = __ballot_sync(kFullMask, part == 2);
  const unsigned mask_up = __ballot_sync(kFullMask, up);
  long long position = -1;
  if (part == 0) position = cursor0 + __popc(mask0 & below);
  if (part == 1) position = cursor1 + __popc(mask1 & below);
  if (part == 2) position = cursor2 + __popc(mask2 & below);
  if (position >= 0) {
    const unsigned long long word = target.code.encode(record);
    target.sites[position] = static_cast<unsigned>(word);
    if (target.high != nullptr) target.high[position] = static_cast<unsigned>(word >> 32);
  }
  if (up && upper != nullptr) upper[row + cursor_up + __popc(mask_up & below)] = static_cast<int>(position - row);
  cursor0 += __popc(mask0);
  cursor1 += __popc(mask1);
  cursor2 += __popc(mask2);
  cursor_up += __popc(mask_up);
}

__global__ void fill_kernel(GeometryView g, ImageBox box, BandSpec bands, const int* __restrict__ own,
                            const int2* __restrict__ partners,
                            const long long* __restrict__ row_ptr, const int* __restrict__ counts,
                            SiteTarget target, int* __restrict__ upper) {
  const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (warp >= g.n) return;
  const bool others = left_out(own, warp);
  if (others && bands.whole < 0) return;
  const int i = warp;
  const math::Vec3 xi = load(g.pos, i);
  const long long from = along(bands, xi);
  long long cursor0 = row_ptr[i];
  long long cursor1 = cursor0 + counts[4 * i];
  long long cursor2 = cursor1 + counts[4 * i + 1];
  long long cursor_up = 0;
  long long first, total;
  candidates(g, box, partners, i, first, total);
  const unsigned below = (1u << lane) - 1u;
  for (long long base = first; base < total; base += kWarp) {
    const long long t = base + lane;
    int j = 0, a = 0, b = 0, c = 0;
    double r2;
    const int band = t < total ? classify(g, box, bands, i, xi, t, j, a, b, c, r2) : -1;
    const int4 record = make_int4(j, a, b, c);
    const bool up = in_atm_view(band, bands) && upper_site(from, along(bands, load(g.pos, j)), i, j, a, b, c);
    append(part_of(band, up, others, bands), record, up, row_ptr[i], below, cursor0, cursor1, cursor2, cursor_up, target, upper);
  }
}


__device__ __forceinline__ int floor_div(int a, int b) {
  const int q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

__global__ void bin_kernel(GeometryView g, CellGrid grid, int* __restrict__ key,
                           int* __restrict__ atom, int4* __restrict__ wrap) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= g.n) return;
  const double4_32a p = g.pos[i];
  int bin[3];
  int shift[3];
  for (int k = 0; k < 3; ++k) {
    const double s = p.x * grid.inverse[k] + p.y * grid.inverse[3 + k] + p.z * grid.inverse[6 + k];
    double f;
    if (grid.periodic[k]) {
      const double w = floor(s);
      shift[k] = static_cast<int>(w);
      f = (s - w) * grid.scale[k];
    } else {
      shift[k] = 0;
      f = (s - grid.origin[k]) * grid.scale[k];
    }
    const int b = static_cast<int>(floor(f));
    bin[k] = b < 0 ? 0 : (b >= grid.nb[k] ? grid.nb[k] - 1 : b);
  }
  key[i] = (bin[0] * grid.nb[1] + bin[1]) * grid.nb[2] + bin[2];
  atom[i] = i;
  wrap[i] = make_int4(shift[0], shift[1], shift[2], 0);
}

__global__ void bin_start_kernel(const int* __restrict__ sorted_key, int n, long long bins,
                                 int* __restrict__ bin_start) {
  const long long b = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b > bins) return;
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (sorted_key[mid] < b) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  bin_start[b] = lo;
}

// Walk the stencil of centre i and call visit(t, j, a, b, c) for every
// candidate site in a fixed, warp-uniform order (t indexes sorted_atom).
template <class Visit>
__device__ __forceinline__ void walk_stencil(const CellGrid& grid, int key_i, Visit&& visit) {
  const int bi2 = key_i % grid.nb[2];
  const int bi1 = (key_i / grid.nb[2]) % grid.nb[1];
  const int bi0 = key_i / (grid.nb[2] * grid.nb[1]);
  for (int d0 = -grid.reach[0]; d0 <= grid.reach[0]; ++d0) {
    const int c0 = bi0 + d0;
    if (!grid.periodic[0] && (c0 < 0 || c0 >= grid.nb[0])) continue;
    const int s0 = grid.periodic[0] ? floor_div(c0, grid.nb[0]) : 0;
    const int w0 = c0 - s0 * grid.nb[0];
    for (int d1 = -grid.reach[1]; d1 <= grid.reach[1]; ++d1) {
      const int c1 = bi1 + d1;
      if (!grid.periodic[1] && (c1 < 0 || c1 >= grid.nb[1])) continue;
      const int s1 = grid.periodic[1] ? floor_div(c1, grid.nb[1]) : 0;
      const int w1 = c1 - s1 * grid.nb[1];
      for (int d2 = -grid.reach[2]; d2 <= grid.reach[2]; ++d2) {
        const int c2 = bi2 + d2;
        if (!grid.periodic[2] && (c2 < 0 || c2 >= grid.nb[2])) continue;
        const int s2 = grid.periodic[2] ? floor_div(c2, grid.nb[2]) : 0;
        const int w2 = c2 - s2 * grid.nb[2];
        visit((w0 * grid.nb[1] + w1) * grid.nb[2] + w2, s0, s1, s2);
      }
    }
  }
}

__global__ void cell_count_kernel(GeometryView g, CellGrid grid, BandSpec bands, const int* __restrict__ own,
                                  const int* __restrict__ key, const int* __restrict__ sorted_atom,
                                  const int4* __restrict__ wrap, const int* __restrict__ bin_start,
                                  int* __restrict__ counts, unsigned long long* __restrict__ scalars) {
  const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (warp >= g.n) return;
  const int i = warp;
  const math::Vec3 xi = load(g.pos, i);
  const long long from = along(bands, xi);
  const int4 wi = wrap[i];
  int count0 = 0, count1 = 0, count2 = 0, count3 = 0;
  double min_r2 = DBL_MAX;
  const bool others = left_out(own, i);
  walk_stencil(grid, key[i], [&](int bin, int s0, int s1, int s2) {
    if (others && bands.whole < 0) return;
    for (int t = bin_start[bin] + lane; t < bin_start[bin + 1]; t += kWarp) {
      const int j = sorted_atom[t];
      const int4 wj = wrap[j];
      const int a = s0 + wi.x - wj.x;
      const int b = s1 + wi.y - wj.y;
      const int c = s2 + wi.z - wj.z;
      if (j == i && a == 0 && b == 0 && c == 0) continue;
      const double r2 = math::norm2(math::site_displacement(xi, load(g.pos, j), a, b, c, g.cell));
      min_r2 = fmin(min_r2, r2);
      const int band = band_of(r2, bands);
      const bool up = in_atm_view(band, bands) && upper_site(from, along(bands, load(g.pos, j)), i, j, a, b, c);
      const int part = part_of(band, up, others, bands);
      count0 += part == 0;
      count1 += part == 1;
      count2 += part == 2;
      count3 += up && !others;
    }
  });
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    count0 += __shfl_down_sync(kFullMask, count0, offset);
    count1 += __shfl_down_sync(kFullMask, count1, offset);
    count2 += __shfl_down_sync(kFullMask, count2, offset);
    count3 += __shfl_down_sync(kFullMask, count3, offset);
    min_r2 = fmin(min_r2, __shfl_down_sync(kFullMask, min_r2, offset));
  }
  if (lane == 0) {
    counts[4 * i] = count0;
    counts[4 * i + 1] = count1;
    counts[4 * i + 2] = count2;
    counts[4 * i + 3] = count3;
    atomicMin(scalars + 3, static_cast<unsigned long long>(__double_as_longlong(min_r2)));
  }
}

__global__ void cell_fill_kernel(GeometryView g, CellGrid grid, BandSpec bands, const int* __restrict__ own,
                                 const int* __restrict__ key, const int* __restrict__ sorted_atom,
                                 const int4* __restrict__ wrap, const int* __restrict__ bin_start,
                                 const long long* __restrict__ row_ptr,
                                 const int* __restrict__ counts, SiteTarget target, int* __restrict__ upper) {
  const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarp);
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (warp >= g.n) return;
  const bool others = left_out(own, warp);
  if (others && bands.whole < 0) return;
  const int i = warp;
  const math::Vec3 xi = load(g.pos, i);
  const long long from = along(bands, xi);
  const int4 wi = wrap[i];
  long long cursor0 = row_ptr[i];
  long long cursor1 = cursor0 + counts[4 * i];
  long long cursor2 = cursor1 + counts[4 * i + 1];
  long long cursor_up = 0;
  const unsigned below = (1u << lane) - 1u;
  walk_stencil(grid, key[i], [&](int bin, int s0, int s1, int s2) {
    const int start = bin_start[bin];
    const int stop = bin_start[bin + 1];
    for (int base = start; base < stop; base += kWarp) {
      const int t = base + lane;
      int band = -1;
      int4 record = make_int4(0, 0, 0, 0);
      if (t < stop) {
        const int j = sorted_atom[t];
        const int4 wj = wrap[j];
        record = make_int4(j, s0 + wi.x - wj.x, s1 + wi.y - wj.y, s2 + wi.z - wj.z);
        if (!(j == i && record.y == 0 && record.z == 0 && record.w == 0)) {
          const double r2 = math::norm2(
              math::site_displacement(xi, load(g.pos, j), record.y, record.z, record.w, g.cell));
          band = band_of(r2, bands);
        }
      }
      const bool up = in_atm_view(band, bands) &&
                      upper_site(from, along(bands, load(g.pos, record.x)), i, record.x, record.y, record.z, record.w);
      append(part_of(band, up, others, bands), record, up, row_ptr[i], below, cursor0, cursor1, cursor2, cursor_up, target, upper);
    }
  });
}

// The place of a cell on a Hilbert curve through 8 x 8 x 8 cells (J. Skilling, AIP Conf. Proc. 707, 381 (2004)).
__device__ __forceinline__ unsigned along_curve(unsigned x, unsigned y, unsigned z) {
  unsigned at[3] = {x, y, z};
#pragma unroll
  for (unsigned bit = 4; bit > 1; bit /= 2) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const unsigned swap = at[k] & bit ? 0 : (at[0] ^ at[k]) & (bit - 1);
      at[0] ^= at[k] & bit ? bit - 1 : swap;
      at[k] ^= swap;
    }
  }
  at[1] ^= at[0];
  at[2] ^= at[1];
  const unsigned flip = (at[2] & 4 ? 3 : 0) ^ (at[2] & 2 ? 1 : 0);
  unsigned place = 0;
#pragma unroll
  for (int bit = 2; bit >= 0; --bit) {
#pragma unroll
    for (int k = 0; k < 3; ++k) place = place << 1 | ((at[k] ^ flip) >> bit & 1);
  }
  return place;
}

// Put the upper sites of every row in the order of their species, and those of a species along a curve through the
// sphere around the centre, for the three-body term: it compares 32 sites with 32 others at a time, and keeps what it
// needs for a species. With ``upper`` it is the offsets there that move. One warp sorts runs of kSorted sites, by digits
// of kDigit bits from the lowest on.
constexpr int kSorted = 2048, kDigit = 5, kDigits = 3, kBuckets = 1 << kDigit;
static_assert(kBuckets == kWarp, "a lane counts the sites of a digit");

__global__ void __launch_bounds__(kWarp)
order_kernel(GeometryView g, BandSpec bands, const long long* __restrict__ row_ptr, const int* __restrict__ counts,
             SiteTarget target, int* __restrict__ upper) {
  __shared__ unsigned word[kSorted], key[2][kSorted];
  __shared__ int bucket[kBuckets];
  const int i = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
  const unsigned below = (1u << lane) - 1u;
  const math::Vec3 xi = load(g.pos, i);
  const double scale = 4.0 / sqrt(bands.radius2[bands.view_band[kViewAtm]]);  // cells per bohr
  const auto cell = [&](double d) {
    return static_cast<unsigned>(max(0, min(7, static_cast<int>(floor(d * scale)) + 4)));
  };
  const long long row = row_ptr[i], first_upper = upper != nullptr ? row : row_ptr[i + 1] - counts[4 * i + 3];
  long long part = row;
  for (int p = 0; p < (upper != nullptr ? 1 : 3); ++p) {
    const long long part_end = part + counts[4 * i + (upper != nullptr ? 3 : p)];
    for (long long first = part; part >= first_upper && first < part_end; first += kSorted) {
      const int count = static_cast<int>(min(part_end - first, static_cast<long long>(kSorted)));
      unsigned* moving = upper != nullptr ? reinterpret_cast<unsigned*>(upper) : target.sites;
      for (int t = lane; t < count; t += kWarp) {
        word[t] = moving[first + t];
        const long long edge = upper != nullptr ? row + word[t] : first + t;
        const unsigned long long high = target.high == nullptr ? 0 : target.high[edge];
        const int4 site = target.code.decode(high << 32 | target.sites[edge]);
        const math::Vec3 d = math::site_displacement(xi, load(g.pos, site.x), site.y, site.z, site.w, g.cell);
        const unsigned species = static_cast<unsigned>(g.pos[site.x].w) & 63u;
        key[0][t] = (species << 9 | along_curve(cell(d.x), cell(d.y), cell(d.z))) << 16 | static_cast<unsigned>(t);
      }
      __syncthreads();
      int from = 0;
      for (int shift = 16; shift < 16 + kDigits * kDigit; shift += kDigit) {
        bucket[lane] = 0;
        __syncthreads();
        for (int t = lane; t < count; t += kWarp) atomicAdd(bucket + (key[from][t] >> shift & (kBuckets - 1)), 1);
        __syncthreads();
        const int own = bucket[lane];
        int sum = own;
        for (int offset = 1; offset < kWarp; offset *= 2) {
          const int other = __shfl_sync(kFullMask, sum, (lane - offset) & (kWarp - 1));
          if (lane >= offset) sum += other;
        }
        bucket[lane] = sum - own;
        __syncthreads();
        for (int base = 0; base < count; base += kWarp) {
          const bool valid = base + lane < count;
          const unsigned moved = valid ? key[from][base + lane] : 0u;
          const unsigned digit = moved >> shift & (kBuckets - 1);
          unsigned same = __ballot_sync(kFullMask, valid);  // the lanes with this digit
          for (int bit = 0; bit < kDigit; ++bit) {
            const bool set = digit >> bit & 1u;
            const unsigned with = __ballot_sync(kFullMask, set);
            same &= set ? with : ~with;
          }
          const int to = bucket[digit];
          __syncthreads();
          if (valid) {
            key[1 - from][to + __popc(same & below)] = moved;
            if ((same & below) == 0) bucket[digit] = to + __popc(same);
          }
          __syncthreads();
        }
        from = 1 - from;
      }
      for (int t = lane; t < count; t += kWarp) moving[first + t] = word[key[from][t] & 0xffffu];
      if (target.high != nullptr && upper == nullptr) {
        __syncthreads();
        for (int t = lane; t < count; t += kWarp) word[t] = target.high[first + t];
        __syncthreads();
        for (int t = lane; t < count; t += kWarp) target.high[first + t] = word[key[from][t] & 0xffffu];
      }
      __syncthreads();
    }
    part = part_end;
  }
}

int warp_blocks(int n) { return (n + kWarpsPerBlock - 1) / kWarpsPerBlock; }

int bits_of(unsigned long long values) {
  int bits = 0;
  while ((1ULL << bits) < values) ++bits;
  return bits;
}

int code_bits(const SiteCode& code) { return code.atom + code.bits[0] + code.bits[1] + code.bits[2]; }

SiteCode site_code(int atoms, const ImageBox& box) {
  SiteCode code;
  code.atom = bits_of(static_cast<unsigned long long>(atoms));
  int at = code.atom;
  for (int k = 0; k < 3; ++k) {
    code.range[k] = box.range[k];
    code.bits[k] = bits_of(2ULL * static_cast<unsigned long long>(box.range[k]) + 1);
    code.at[k] = code.bits[k] > 0 ? at : 0;
    at += code.bits[k];
  }
  if (at > 64) fail(ErrorCode::InvalidGeometry, "the cell is too thin for the cutoff (too many images of each atom)");
  return code;
}

}  // namespace

static_assert(kViewCount == kNeighborViews, "the device views are the shared radius bands");

BandSpec make_bands(const std::array<double, kViewCount>& radius) {
  const RadiusBands shared = make_radius_bands(radius);
  BandSpec bands;
  bands.n_bands = shared.n;
  for (int b = 0; b < kViewCount; ++b) bands.radius2[b] = shared.radius2[b];
  for (int v = 0; v < kViewCount; ++v) bands.view_band[v] = shared.view_band[v];
  return bands;
}

NeighborGraph::NeighborGraph(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters)
    : stream_(stream),
      counts_(pool, stream, counters),
      totals_(pool, stream, counters),
      row_ptr_(pool, stream, counters),
      items_(pool, stream, counters),
      item_prefix_(pool, stream, counters),
      cn_items_(pool, stream, counters),
      cn_prefix_(pool, stream, counters),
      pair_items_(pool, stream, counters),
      pair_prefix_(pool, stream, counters),
      sites_(pool, stream, counters),
      high_(pool, stream, counters),
      shift_(pool, stream, counters),
      len_{DeviceBuffer<int>(pool, stream, counters), DeviceBuffer<int>(pool, stream, counters),
           DeviceBuffer<int>(pool, stream, counters)},
      upper_(pool, stream, counters),
      scalars_(pool, stream, counters),
      scan_temp_(pool, stream, counters),
      bin_key_(pool, stream, counters),
      sorted_key_(pool, stream, counters),
      atom_index_(pool, stream, counters),
      sorted_atom_(pool, stream, counters),
      wrap_(pool, stream, counters),
      bin_start_(pool, stream, counters),
      sort_temp_(pool, stream, counters) {
  scalars_.resize(4);
  host_scalars_.reserve(8);
}

void NeighborGraph::set_shift(const std::int32_t* shift, std::size_t n) {
  shift_.upload_async(reinterpret_cast<const int4*>(shift), n);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void NeighborGraph::move(const GeometryView& g, double4_32a* positions) {
  if (g.n == 0) return;
  move_kernel<<<(g.n + 255) / 256, 256, 0, stream_>>>(g, shift_.data(), positions);
  VF_LAUNCH_CHECK(stream_);
}

void NeighborGraph::begin_build(const GeometryView& g, const ImageBox& box, const BandSpec& bands) {
  bands_ = bands;
  const auto n = static_cast<std::size_t>(g.n);
  code_ = site_code(g.n, box);
  counts_.resize(4 * n);
  totals_.resize(n + 1);
  row_ptr_.resize(n + 1);
  items_.resize(n + 1);
  item_prefix_.resize(n + 1);
  cn_items_.resize(n + 1);
  cn_prefix_.resize(n + 1);
  pair_items_.resize(n + 1);
  pair_prefix_.resize(n + 1);
  for (auto& len : len_) len.resize(n);
  long long max_bits;
  const double max_r2 = DBL_MAX;
  std::memcpy(&max_bits, &max_r2, sizeof(max_bits));
  const unsigned long long init[4] = {0, 0, 0, static_cast<unsigned long long>(max_bits)};
  std::memcpy(host_scalars_.data(), init, sizeof(init));
  scalars_.upload_async(host_scalars_.data(), 4);
}

double NeighborGraph::finish_build(const GeometryView& g, const BandSpec& bands) {
  const auto n = static_cast<std::size_t>(g.n);
  totals_kernel<<<(g.n + 1 + 255) / 256, 256, 0, stream_>>>(
      counts_.data(), g.n, bands, totals_.data(), len_[0].data(), len_[1].data(), len_[2].data(),
      items_.data(), cn_items_.data(), pair_items_.data(), scalars_.data());
  VF_LAUNCH_CHECK(stream_);
  std::size_t temp_bytes = 0;
  VF_CUDA_CHECK(exclusive_sum(nullptr, temp_bytes, totals_.data(), row_ptr_.data(),
                                              static_cast<long long>(n + 1), stream_));
  scan_temp_.resize(temp_bytes);
  VF_CUDA_CHECK(exclusive_sum(scan_temp_.data(), temp_bytes, totals_.data(),
                                              row_ptr_.data(), static_cast<long long>(n + 1), stream_));
  VF_CUDA_CHECK(exclusive_sum(scan_temp_.data(), temp_bytes, items_.data(),
                                              item_prefix_.data(), static_cast<long long>(n + 1),
                                              stream_));
  for (DeviceBuffer<long long>* source : {&cn_items_, &pair_items_}) {
    DeviceBuffer<long long>& target = source == &cn_items_ ? cn_prefix_ : pair_prefix_;
    VF_CUDA_CHECK(exclusive_sum(scan_temp_.data(), temp_bytes, source->data(),
                                                target.data(), static_cast<long long>(n + 1),
                                                stream_));
  }
  scalars_.download_async(host_scalars_.data(), 4);
  copy_to_host_async(reinterpret_cast<const unsigned long long*>(row_ptr_.data() + n),
                     host_scalars_.data() + 4, 1, stream_);
  copy_to_host_async(reinterpret_cast<const unsigned long long*>(item_prefix_.data() + n),
                     host_scalars_.data() + 5, 1, stream_);
  copy_to_host_async(reinterpret_cast<const unsigned long long*>(cn_prefix_.data() + n),
                     host_scalars_.data() + 6, 1, stream_);
  copy_to_host_async(reinterpret_cast<const unsigned long long*>(pair_prefix_.data() + n),
                     host_scalars_.data() + 7, 1, stream_);
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));

  const unsigned long long* scalars = host_scalars_.data();
  total_edges_ = static_cast<std::int64_t>(scalars[4]);
  atm_items_total_ = static_cast<std::int64_t>(scalars[5]);
  cn_items_total_ = static_cast<std::int64_t>(scalars[6]);
  pair_items_total_ = static_cast<std::int64_t>(scalars[7]);
  for (int v = 0; v < kViewCount; ++v) {
    view_edges_[v] = 0;
    if (bands.view_band[v] < 0) continue;
    for (int part = 0; part < parts_until(bands, bands.view_band[v]); ++part) {
      view_edges_[v] += static_cast<std::int64_t>(scalars[part]);
    }
  }
  double min_r2;
  const long long bits = static_cast<long long>(scalars[3]);
  std::memcpy(&min_r2, &bits, sizeof(min_r2));
  sites_.resize(static_cast<std::size_t>(total_edges_));
  high_.resize(code_bits(code_) > 32 ? static_cast<std::size_t>(total_edges_) : 0);
  upper_.resize(bands.view_band[kViewAtm] < 0 || bands.whole < 0 || bands.split != 0 ? 0
                                                                                     : static_cast<std::size_t>(total_edges_));
  return min_r2;
}

SiteTarget NeighborGraph::target() { return {sites_.data(), code_bits(code_) > 32 ? high_.data() : nullptr, code_}; }

void NeighborGraph::order_rows(const GeometryView& g) {
  // Each pair of atoms is in the rows of both, unless those have only upper sites. Rows of 32 have little to gain.
  const std::int64_t others = bands_.whole < 0 ? 0 : view_edges_[kViewAtm] / 2;
  if (bands_.canonical_atm == 0 || view_edges_[kViewAtm] - others <= 32LL * g.n) return;
  order_kernel<<<g.n, kWarp, 0, stream_>>>(g, bands_, row_ptr_.data(), counts_.data(), target(), upper());
  VF_LAUNCH_CHECK(stream_);
}

double NeighborGraph::build_brute_force(const GeometryView& g, const ImageBox& box,
                                        const BandSpec& bands) {
  begin_build(g, box, bands);
  const int threads = kWarp * kWarpsPerBlock;
  count_kernel<<<warp_blocks(g.n), threads, 0, stream_>>>(g, box, bands, own_, partners_, counts_.data(),
                                                          scalars_.data());
  VF_LAUNCH_CHECK(stream_);
  const double min_r2 = finish_build(g, bands);
  if (total_edges_ > 0) {
    fill_kernel<<<warp_blocks(g.n), threads, 0, stream_>>>(g, box, bands, own_, partners_, row_ptr_.data(),
                                                           counts_.data(), target(), upper());
    VF_LAUNCH_CHECK(stream_);
    order_rows(g);
  }
  return min_r2;
}

double NeighborGraph::build_cell_bins(const GeometryView& g, const ImageBox& box, const CellGrid& grid,
                                      const BandSpec& bands) {
  begin_build(g, box, bands);
  const auto n = static_cast<std::size_t>(g.n);
  const long long bins = grid.bins();
  bin_key_.resize(n);
  sorted_key_.resize(n);
  atom_index_.resize(n);
  sorted_atom_.resize(n);
  wrap_.resize(n);
  bin_start_.resize(static_cast<std::size_t>(bins) + 1);
  bin_kernel<<<(g.n + 255) / 256, 256, 0, stream_>>>(g, grid, bin_key_.data(), atom_index_.data(),
                                                    wrap_.data());
  VF_LAUNCH_CHECK(stream_);
  int end_bit = 1;
  while ((1LL << end_bit) <= bins && end_bit < 31) ++end_bit;
  std::size_t temp_bytes = 0;
  VF_CUDA_CHECK(sort_pairs(nullptr, temp_bytes, bin_key_.data(), sorted_key_.data(),
                                                atom_index_.data(), sorted_atom_.data(), g.n, 0, end_bit,
                                                stream_));
  sort_temp_.resize(temp_bytes);
  VF_CUDA_CHECK(sort_pairs(sort_temp_.data(), temp_bytes, bin_key_.data(),
                                                sorted_key_.data(), atom_index_.data(),
                                                sorted_atom_.data(), g.n, 0, end_bit, stream_));
  bin_start_kernel<<<static_cast<unsigned>((bins + 1 + 255) / 256), 256, 0, stream_>>>(
      sorted_key_.data(), g.n, bins, bin_start_.data());
  VF_LAUNCH_CHECK(stream_);

  const int threads = kWarp * kWarpsPerBlock;
  cell_count_kernel<<<warp_blocks(g.n), threads, 0, stream_>>>(
      g, grid, bands, own_, bin_key_.data(), sorted_atom_.data(), wrap_.data(), bin_start_.data(),
      counts_.data(), scalars_.data());
  VF_LAUNCH_CHECK(stream_);
  const double min_r2 = finish_build(g, bands);
  if (total_edges_ > 0) {
    cell_fill_kernel<<<warp_blocks(g.n), threads, 0, stream_>>>(
        g, grid, bands, own_, bin_key_.data(), sorted_atom_.data(), wrap_.data(), bin_start_.data(),
        row_ptr_.data(), counts_.data(), target(), upper());
    VF_LAUNCH_CHECK(stream_);
    order_rows(g);
  }
  return min_r2;
}

GraphView NeighborGraph::view() const noexcept {
  return {row_ptr_.data(), sites_.data(), code_bits(code_) > 32 ? high_.data() : nullptr, code_,
          len_[kViewCn].data(), len_[kViewPair].data(), len_[kViewAtm].data(), upper(), counts_.data()};
}

void NeighborGraph::download(std::vector<long long>& row_ptr, std::vector<int4>& edges) const {
  row_ptr.resize(row_ptr_.size());
  edges.resize(sites_.size());
  std::vector<unsigned> sites(sites_.size()), high(high_.size());
  std::vector<int4> shift(shift_.size());
  row_ptr_.download_async(row_ptr.data(), row_ptr.size());
  sites_.download_async(sites.data(), sites.size());
  if (!high.empty()) high_.download_async(high.data(), high.size());
  shift_.download_async(shift.data(), shift.size());
  VF_CUDA_CHECK(cudaStreamSynchronize(stream_));
  for (std::size_t i = 0; i + 1 < row_ptr.size(); ++i) {
    for (auto e = static_cast<std::size_t>(row_ptr[i]); e < static_cast<std::size_t>(row_ptr[i + 1]); ++e) {
      int4 site = code_.decode(static_cast<unsigned long long>(high.empty() ? 0U : high[e]) << 32 | sites[e]);
      const int4 from = shift[i], to = shift[static_cast<std::size_t>(site.x)];
      site.y += to.x - from.x;
      site.z += to.y - from.y;
      site.w += to.z - from.z;
      edges[e] = site;
    }
  }
}

}  // namespace vanderfast::cuda

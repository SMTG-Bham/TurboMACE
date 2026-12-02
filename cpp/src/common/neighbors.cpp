// Native neighbour list (one periodic or open system): binned cell list over
// the wrapped atoms plus every periodic image that can lie within the cutoff.
// Returns a full list: for each pair (i, j) within the cutoff (excluding the
// zero-shift self pair), vec = pos[j] - pos[i] + S @ cell with integer S.
//
// Edge order: for each atom i in index order, the half-cutoff bins around i in (a, b, c) order, and in each
// bin its points in (image, atom) order. The engine sums in edge order, so both paths below keep exactly
// this order at every thread count.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/env.hpp"
#include "turbomace/neighbors.hpp"

namespace turbomace {

namespace {
double det3(const double* A) {
  return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
         A[2] * (A[3] * A[7] - A[4] * A[6]);
}

void inv3(const double* A, double* B) {
  const double det = det3(A);
  if (!std::isfinite(det)) throw std::runtime_error("neighbour list: nonfinite cell determinant");
  if (std::abs(det) < 1e-12) throw std::runtime_error("neighbour list: singular cell");
  const double id = 1.0 / det;
  B[0] = (A[4] * A[8] - A[5] * A[7]) * id;
  B[1] = (A[2] * A[7] - A[1] * A[8]) * id;
  B[2] = (A[1] * A[5] - A[2] * A[4]) * id;
  B[3] = (A[5] * A[6] - A[3] * A[8]) * id;
  B[4] = (A[0] * A[8] - A[2] * A[6]) * id;
  B[5] = (A[2] * A[3] - A[0] * A[5]) * id;
  B[6] = (A[3] * A[7] - A[4] * A[6]) * id;
  B[7] = (A[1] * A[6] - A[0] * A[7]) * id;
  B[8] = (A[0] * A[4] - A[1] * A[3]) * id;
}

// The frame the search inverts (#490). It is the cell itself, except for a cell that inv3 rejects as singular (finite
// |det| below 1e-12) while some direction is not periodic (an ASE slab with a zero c vector, a wire): there every
// non-periodic row is replaced by a unit vector orthogonal to the periodic rows (a slab: the unit normal of its two
// periodic rows; a wire: two unit vectors orthogonal to its periodic row and to each other), as the dispersion's
// lattice basis is completed. Image and wrap counts along non-periodic directions are always zero, so those rows only
// set the fractional coordinates of the wrap and the bins: the periodic rows, the images and the shifts are those of
// the cell, and the edges are those of any invertible cell with the same periodic rows. A cell that inv3 accepts is
// used as it is (the same lists bit for bit).
void open_frame(const double* cell, const bool* pbc, double* frame) {
  std::copy(cell, cell + 9, frame);
  int act[3], ina[3], na = 0, ni = 0;
  for (int k = 0; k < 3; ++k) {
    if (pbc[k]) act[na++] = k;
    else ina[ni++] = k;
  }
  if (na == 0 || ni == 0) return;
  const double det = det3(cell);
  if (!std::isfinite(det) || std::abs(det) >= 1e-12) return;
  using V = std::array<double, 3>;
  const auto row = [&](int k) { return V{cell[3 * k], cell[3 * k + 1], cell[3 * k + 2]}; };
  const auto cross = [](const V& a, const V& b) {
    return V{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };
  const auto unit = [](const V& a, V& out) {
    const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (!(n > 0) || !std::isfinite(n)) return false;
    out = {a[0] / n, a[1] / n, a[2] / n};
    return true;
  };
  V comp[2];
  bool ok;
  if (na == 2) {
    ok = unit(cross(row(act[0]), row(act[1])), comp[0]);
  } else {
    V a;
    ok = unit(row(act[0]), a);
    if (ok) {
      int s = 0;  // the axis least aligned with the periodic row (the first such)
      for (int c = 1; c < 3; ++c)
        if (std::abs(a[c]) < std::abs(a[s])) s = c;
      V t{0, 0, 0};
      t[s] = 1;
      ok = unit(cross(a, t), comp[0]) && unit(cross(a, comp[0]), comp[1]);
    }
  }
  if (!ok) throw std::runtime_error("neighbour list: singular cell (the periodic cell vectors are linearly dependent)");
  for (int k = 0; k < ni; ++k)
    for (int c = 0; c < 3; ++c) frame[3 * ina[k] + c] = comp[k][c];
}

// TM_NL_PAR=0: the earlier implementation (read at every call, so tests can switch it).
bool par_path() {
  return env_on("TM_NL_PAR");
}

// body(c) for c in [0, n), in parallel when `par`. Each task stops at its first error; the error of the lowest
// failing task is rethrown, so the error reported does not depend on the thread count or the schedule. Serially
// the tasks run in order and the first error propagates at once.
template <class F>
void for_tasks(int64_t n, bool par, F&& body) {
  if (n <= 0) return;
  if (!par || n == 1) {
    for (int64_t c = 0; c < n; ++c) body(c);
    return;
  }
  std::vector<std::exception_ptr> err(static_cast<size_t>(n));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t c = 0; c < n; ++c) {
    try {
      body(c);
    } catch (...) {
      err[c] = std::current_exception();
    }
  }
  for (int64_t c = 0; c < n; ++c)
    if (err[c]) std::rethrow_exception(err[c]);
}

// The image enumeration (#490): every periodic image within the cutoff is a candidate point, so a thin or skewed
// cell with a large cutoff can ask for a huge (valid) enumeration. It is admitted only up to `limits.bulk` image
// points (images x atoms), or `limits.thin` when a direction needs more than one image on each side (nearly every
// point is then kept in the search box), checked in 64-bit integers before anything is allocated (no product can
// wrap), and the image count itself must fit the int32 image index of the search. Both are a few integer operations
// per call.
struct PointLimits {
  int64_t bulk, thin;  // nl_point_limit(false), nl_point_limit(true)
};

void check_images(int64_t N, const int* nrep, PointLimits limits, int64_t& nimg) {
  constexpr int64_t kMaxImages = std::numeric_limits<int32_t>::max();
  nimg = 1;
  if (N == 0) return;  // nothing is enumerated (the callers return at once)
  for (int k = 0; k < 3; ++k) {
    const int64_t f = 2 * int64_t(nrep[k]) + 1;  // nrep < INT_MAX: no overflow in 64 bits
    if (f > kMaxImages / nimg) throw std::runtime_error("neighbour list: periodic image count exceeds integer range");
    nimg *= f;
  }
  const bool thin = nrep[0] > 1 || nrep[1] > 1 || nrep[2] > 1;
  const int64_t limit = thin ? limits.thin : limits.bulk;
  if (nimg > limit / N) {
    const double pts = double(nimg) * double(N);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "neighbour list: periodic image count exceeds the enumeration limit: the cutoff spans %lld periodic "
                  "images (%d x %d x %d) of %lld atoms, %.3g candidate points (up to %.3g GB), more than %lld; %s "
                  "(TM_NL_MAX_POINTS raises the limit)",
                  (long long)nimg, 2 * nrep[0] + 1, 2 * nrep[1] + 1, 2 * nrep[2] + 1, (long long)N, pts, pts * 40e-9,
                  (long long)limit,
                  thin ? "the cell is too thin or too skewed for this cutoff" : "the structure has too many atoms for one search");
    throw std::runtime_error(buf);
  }
}

// Input checks and periodic repeat counts shared by both paths (they throw in this order). ``frame`` is the cell the
// wrap reconstructs positions with (open_frame), ``inv`` its inverse.
void check_inputs(int64_t N, const double* cell, const bool* pbc, double cutoff, PointLimits limit, double* frame,
                  double* inv, int* nrep, int64_t& nimg) {
  if (N < 0 || N > std::numeric_limits<int32_t>::max())
    throw std::runtime_error("neighbour list: atom count exceeds int32 index range");
  const double rc2 = cutoff * cutoff;
  if (!std::isfinite(cutoff) || cutoff <= 0 || !std::isfinite(rc2) || rc2 == 0)
    throw std::runtime_error("neighbour list: cutoff and its square must be finite and positive");
  for (int k = 0; k < 9; ++k)
    if (!std::isfinite(cell[k]))
      throw std::runtime_error("neighbour list: cell must contain only finite values");
  const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
  const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::copy(eye, eye + 9, inv);
  std::copy(cell, cell + 9, frame);
  nrep[0] = nrep[1] = nrep[2] = 0;
  if (any_pbc) {
    open_frame(cell, pbc, frame);
    inv3(frame, inv);  // row-vector cell: frac = pos @ inv(frame)
    for (int k = 0; k < 3; ++k) {
      if (!pbc[k]) continue;
      // interplanar spacing along k = 1 / |column k of inv(cell)|
      const double h = 1.0 / std::sqrt(inv[k] * inv[k] + inv[3 + k] * inv[3 + k] + inv[6 + k] * inv[6 + k]);
      const double repeats = std::ceil(cutoff / h);
      if (!std::isfinite(repeats) || repeats > std::numeric_limits<int>::max() - 1)
        throw std::runtime_error("neighbour list: periodic image count exceeds integer range");
      nrep[k] = int(repeats);
    }
  }
  check_images(N, nrep, limit, nimg);
}

// Wrap atoms [i0, i1) into the cell along periodic directions; remember the integer wrap.
void wrap_atoms(int64_t i0, int64_t i1, const double* pos, const double* cell, const bool* pbc, const double* inv,
                double* x, int32_t* wrap) {
  const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
  for (int64_t i = i0; i < i1; ++i) {
    for (int k = 0; k < 3; ++k)
      if (!std::isfinite(pos[3 * i + k]))
        throw std::runtime_error("neighbour list: nonfinite position for atom " + std::to_string(i));
    double f[3];
    for (int k = 0; k < 3; ++k)
      f[k] = pos[3 * i] * inv[k] + pos[3 * i + 1] * inv[3 + k] + pos[3 * i + 2] * inv[6 + k];
    for (int k = 0; k < 3; ++k)
      if (any_pbc && pbc[k]) {
        const double w = std::floor(f[k]);
        if (!std::isfinite(w) || w < std::numeric_limits<int32_t>::min() ||
            w > std::numeric_limits<int32_t>::max())
          throw std::runtime_error("neighbour list: periodic wrap count exceeds int32 range for atom " +
                                   std::to_string(i));
        wrap[3 * i + k] = int32_t(w);
        f[k] -= w;
      }
    if (any_pbc)
      for (int k = 0; k < 3; ++k)
        x[3 * i + k] = f[0] * cell[k] + f[1] * cell[3 + k] + f[2] * cell[6 + k];
    else
      for (int k = 0; k < 3; ++k) x[3 * i + k] = pos[3 * i + k];
  }
}

// Search box (bounding box of the wrapped atoms +- cutoff), bin counts and reach, as the earlier path.
struct Grid {
  double lo[3], hi[3];
  int nb[3], reach[3];
  int64_t nbins;
  void bin_of(const double* p, int* b) const {
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(p[k]))
        throw std::runtime_error("neighbour list: nonfinite wrapped or image position");
      // Classify outside points before subtraction/conversion can overflow.
      if (p[k] < lo[k]) b[k] = -1;
      else if (p[k] >= hi[k]) b[k] = nb[k];
      else b[k] = int((p[k] - lo[k]) / (hi[k] - lo[k]) * nb[k]);
    }
  }
  bool inside(const int* b) const {
    return !(b[0] < 0 || b[1] < 0 || b[2] < 0 || b[0] >= nb[0] || b[1] >= nb[1] || b[2] >= nb[2]);
  }
  // bin_of followed by inside, the flat bin index when inside: the same error and the same bins, but a point
  // outside the box costs no division (most image points of a small cell are outside, #507)
  bool bin_in(const double* p, int64_t& bin) const {
    for (int k = 0; k < 3; ++k)
      if (!std::isfinite(p[k])) throw std::runtime_error("neighbour list: nonfinite wrapped or image position");
    int b[3];
    for (int k = 0; k < 3; ++k) {
      if (p[k] < lo[k] || p[k] >= hi[k]) return false;
      b[k] = int((p[k] - lo[k]) / (hi[k] - lo[k]) * nb[k]);
      if (b[k] < 0 || b[k] >= nb[k]) return false;
    }
    bin = (int64_t(b[0]) * nb[1] + b[1]) * nb[2] + b[2];
    return true;
  }
};

void make_grid(int64_t N, const double* x, double cutoff, size_t npts, Grid& g) {
  for (int k = 0; k < 3; ++k) {
    g.lo[k] = g.hi[k] = x[k];
    for (int64_t i = 1; i < N; ++i) {
      g.lo[k] = std::min(g.lo[k], x[3 * i + k]);
      g.hi[k] = std::max(g.hi[k], x[3 * i + k]);
    }
    g.lo[k] -= cutoff;
    g.hi[k] += cutoff;
    if (!std::isfinite(g.lo[k]) || !std::isfinite(g.hi[k]) ||
        !std::isfinite(g.hi[k] - g.lo[k]) || g.hi[k] <= g.lo[k])
      throw std::runtime_error("neighbour list: coordinate range cannot represent a finite search box");
  }
  // Bins of half a cutoff (a full cutoff would scan about 6.5x more candidates than needed). The
  // number of bins is capped by the number of candidate points, so a very sparse system cannot
  // allocate an enormous grid; the number of neighbouring bins to scan follows from the bin width.
  constexpr double kSub = 2.0;
  for (int k = 0; k < 3; ++k) {
    const double count = (g.hi[k] - g.lo[k]) / (cutoff / kSub);
    g.nb[k] = count >= 1024 ? 1024 : std::max(1, int(count));
  }
  {
    const double max_bins = 8.0 * double(npts) + 64.0;
    const double total = double(g.nb[0]) * g.nb[1] * g.nb[2];
    if (total > max_bins) {
      const double f = std::cbrt(max_bins / total);
      for (int k = 0; k < 3; ++k) g.nb[k] = std::max(1, int(g.nb[k] * f));
    }
  }
  for (int k = 0; k < 3; ++k) {  // neighbouring bins to scan on each side: ceil(cutoff / bin width)
    const double width = (g.hi[k] - g.lo[k]) / g.nb[k];
    g.reach[k] = std::min(g.nb[k], std::max(1, int(std::ceil(cutoff / width))));
  }
  g.nbins = int64_t(g.nb[0]) * g.nb[1] * g.nb[2];
}

// ------------------------------------------------------------------------------------------------ earlier path
void neighbor_list_v0(int64_t N, const double* pos, const double* cell, const bool* pbc, double cutoff,
                      NlVec& snd, NlVec& rcv, NlVec& shift, PointLimits limit) {
  double frame[9], inv[9];
  int nrep[3];
  int64_t nimg = 1;
  check_inputs(N, cell, pbc, cutoff, limit, frame, inv, nrep, nimg);
  const double rc2 = cutoff * cutoff;
  if (N == 0) return;
  std::vector<double> x(3 * N);
  std::vector<int32_t> wrap(3 * N, 0);
  wrap_atoms(0, N, pos, frame, pbc, inv, x.data(), wrap.data());
  // candidate points: all atoms in all images within the repeat range
  struct Pt {
    double p[3];
    int32_t atom;
    int32_t S[3];
  };
  std::vector<Pt> pts;
  pts.reserve(size_t(nimg) * size_t(N));  // (checked: at most `limit` points)
  for (int a = -nrep[0]; a <= nrep[0]; ++a)
    for (int b = -nrep[1]; b <= nrep[1]; ++b)
      for (int c = -nrep[2]; c <= nrep[2]; ++c)
        for (int64_t i = 0; i < N; ++i) {
          Pt q;
          for (int k = 0; k < 3; ++k)
            q.p[k] = x[3 * i + k] + a * cell[k] + b * cell[3 + k] + c * cell[6 + k];
          q.atom = int32_t(i);
          q.S[0] = a, q.S[1] = b, q.S[2] = c;
          pts.push_back(q);
        }
  Grid g;
  make_grid(N, x.data(), cutoff, pts.size(), g);
  const int64_t nbins = g.nbins;
  std::vector<int64_t> head(nbins + 1, 0);
  std::vector<int64_t> pbin(pts.size(), -1);
  for (size_t q = 0; q < pts.size(); ++q) {
    int b[3];
    g.bin_of(pts[q].p, b);
    if (!g.inside(b)) continue;
    pbin[q] = (int64_t(b[0]) * g.nb[1] + b[1]) * g.nb[2] + b[2];
    head[pbin[q] + 1]++;
  }
  for (int64_t k = 0; k < nbins; ++k) head[k + 1] += head[k];
  std::vector<int64_t> items(head[nbins]);
  {
    std::vector<int64_t> cur(head.begin(), head.end() - 1);
    for (size_t q = 0; q < pts.size(); ++q)
      if (pbin[q] >= 0) items[cur[pbin[q]]++] = int64_t(q);
  }
  // Pair search, parallel over fixed chunks of atoms. The chunks do not depend on the number of
  // threads and are concatenated in order, so the edge order (and any error reported: the one of
  // the lowest chunk) is deterministic.
  const int64_t nchunk = std::min<int64_t>(N, 256);
  std::vector<std::vector<int32_t>> csnd(nchunk), crcv(nchunk), cshift(nchunk);
  std::vector<std::string> cerr(nchunk);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (N >= 256)
#endif
  for (int64_t chunk = 0; chunk < nchunk; ++chunk) {
    const int64_t i0 = N * chunk / nchunk, i1 = N * (chunk + 1) / nchunk;
    auto& csn = csnd[chunk];
    auto& crc = crcv[chunk];
    auto& csh = cshift[chunk];
    try {
      for (int64_t i = i0; i < i1; ++i) {
        int b[3];
        g.bin_of(&x[3 * i], b);
        for (int da = -g.reach[0]; da <= g.reach[0]; ++da)
          for (int db = -g.reach[1]; db <= g.reach[1]; ++db)
            for (int dc = -g.reach[2]; dc <= g.reach[2]; ++dc) {
              const int ba = b[0] + da, bb = b[1] + db, bc = b[2] + dc;
              if (ba < 0 || bb < 0 || bc < 0 || ba >= g.nb[0] || bb >= g.nb[1] || bc >= g.nb[2]) continue;
              const int64_t bin = (int64_t(ba) * g.nb[1] + bb) * g.nb[2] + bc;
              for (int64_t t = head[bin]; t < head[bin + 1]; ++t) {
                const Pt& q = pts[items[t]];
                const int64_t j = q.atom;
                if (j == i && q.S[0] == 0 && q.S[1] == 0 && q.S[2] == 0) continue;
                double d2 = 0;
                for (int k = 0; k < 3; ++k) {
                  const double d = q.p[k] - x[3 * i + k];
                  d2 += d * d;
                }
                if (d2 >= rc2) continue;
                int64_t S[3];
                for (int k = 0; k < 3; ++k)
                  S[k] = int64_t(q.S[k]) - wrap[3 * j + k] + wrap[3 * i + k];
                // Wrapping can round distinct input positions onto the same point.
                // Check the original displacement, not its squared norm (which can underflow).
                bool coincident = true;
                for (int k = 0; k < 3; ++k) {
                  const double image = S[0] * cell[k] + S[1] * cell[3 + k] + S[2] * cell[6 + k];
                  coincident = coincident && pos[3 * j + k] - pos[3 * i + k] + image == 0;
                }
                if (coincident)
                  throw std::runtime_error("neighbour list: coincident atoms " + std::to_string(i) +
                      " and " + std::to_string(j) + " with image shift [" + std::to_string(S[0]) +
                      ", " + std::to_string(S[1]) + ", " + std::to_string(S[2]) + "]");
                for (int k = 0; k < 3; ++k)
                  if (S[k] < std::numeric_limits<int32_t>::min() || S[k] > std::numeric_limits<int32_t>::max())
                    throw std::runtime_error("neighbour list: image shift exceeds int32 range");
                csn.push_back(int32_t(i));
                crc.push_back(int32_t(j));
                // shift for the *unwrapped* input positions
                for (int k = 0; k < 3; ++k) csh.push_back(int32_t(S[k]));
              }
            }
      }
    } catch (const std::exception& e) {
      cerr[chunk] = e.what();
    }
  }
  size_t total = 0;
  for (int64_t c = 0; c < nchunk; ++c) {
    if (!cerr[c].empty()) throw std::runtime_error(cerr[c]);
    total += csnd[c].size();
  }
  snd.reserve(total);
  rcv.reserve(total);
  shift.reserve(3 * total);
  for (int64_t c = 0; c < nchunk; ++c) {
    snd.insert(snd.end(), csnd[c].begin(), csnd[c].end());
    rcv.insert(rcv.end(), crcv[c].begin(), crcv[c].end());
    shift.insert(shift.end(), cshift[c].begin(), cshift[c].end());
  }
}

// ------------------------------------------------------------------------------------------------ default path
// The same points, bins, candidates and tests in the same order as neighbor_list_v0, with:
// - the wrap and the image points computed in parallel (fixed tasks, in index order); only points inside the
//   search box are kept, sorted by bin into one contiguous array (the old path kept every image as a 40-byte
//   point and gathered them through an index);
// - the bins of one (a, b) row scanned as one contiguous range (they are adjacent in the sorted array);
// - each search chunk's edges written into the output at their offset in parallel, instead of a serial
//   concatenation;
// - serially (small systems, and every system of a batch under 256 atoms) one candidate vector and one search
//   buffer instead of one per image and per chunk, and no division for a point outside the box (#507).
// Parallel thresholds only change who computes what, never the order.
constexpr int64_t kParWrap = 4096;     // atoms
constexpr int64_t kParPoints = 16384;  // image points
constexpr int64_t kParSearch = 64;     // atoms
constexpr int64_t kParCopy = 32768;    // edges

struct Hot {  // a candidate point in the sorted array
  double p[3];
  int32_t atom;
  int32_t img;  // index into the image table
};

void neighbor_list_v1(int64_t N, const double* pos, const double* cell, const bool* pbc, double cutoff,
                      NlVec& snd, NlVec& rcv, NlVec& shift, bool threads, PointLimits limit) {
  double frame[9], inv[9];
  int nrep[3];
  int64_t nimg64 = 1;
  check_inputs(N, cell, pbc, cutoff, limit, frame, inv, nrep, nimg64);
  const double rc2 = cutoff * cutoff;
  if (N == 0) return;
  std::vector<double> x(3 * N);
  std::vector<int32_t> wrap(3 * N, 0);
  {
    const bool par = threads && N >= kParWrap;
    const int64_t ntask = par ? std::min<int64_t>(N / 512, 256) : 1;
    for_tasks(ntask, par, [&](int64_t c) {
      wrap_atoms(N * c / ntask, N * (c + 1) / ntask, pos, frame, pbc, inv, x.data(), wrap.data());
    });
  }
  // image table in the order of the old point loop: a, then b, then c (check_inputs bounded nimg by INT32_MAX, the
  // int32 image index of Hot, and nimg N by the enumeration limit: neither product wraps)
  const size_t nimg = size_t(nimg64);
  const size_t npts = nimg * size_t(N);
  {
    // the old path reserved every point (40 bytes each) here and failed the same way when that was too many
    struct Pt40 { double p[3]; int32_t a, S[3]; };
    if (npts > std::vector<Pt40>().max_size()) throw std::length_error("vector::reserve");
  }
  std::vector<std::array<int32_t, 3>> img(nimg);
  {
    size_t m = 0;
    for (int a = -nrep[0]; a <= nrep[0]; ++a)
      for (int b = -nrep[1]; b <= nrep[1]; ++b)
        for (int c = -nrep[2]; c <= nrep[2]; ++c) img[m++] = {a, b, c};
  }
  Grid g;
  make_grid(N, x.data(), cutoff, npts, g);
  const int64_t nbins = g.nbins;
  // In-box points, per task over a fixed split of the (image, atom) range, in that order. Serially the tasks run in
  // order and append to one vector (a vector per task cost a few allocations per image: 3.8 of the 13.3 us of this
  // phase in an 8-atom cell with 125 images, #507; most of the rest is the arithmetic of its 1000 points).
  struct Cand {
    Hot h;
    int64_t bin;
  };
  const bool par_pts = threads && int64_t(npts) >= kParPoints;
  const int64_t nsub = par_pts ? std::max<int64_t>(1, std::min<int64_t>(N / 1024, int64_t(256 / nimg) + 1)) : 1;
  const int64_t ntask = int64_t(nimg) * nsub;
  std::vector<std::vector<Cand>> cand(par_pts ? ntask : 1);
  if (!par_pts) cand[0].reserve(std::min<size_t>(npts, 4096));
  for_tasks(ntask, par_pts, [&](int64_t t) {
    const int64_t m = t / nsub, sub = t % nsub;
    const int64_t i0 = N * sub / nsub, i1 = N * (sub + 1) / nsub;
    const int a = img[m][0], b = img[m][1], c = img[m][2];
    auto& out = cand[par_pts ? t : 0];
    for (int64_t i = i0; i < i1; ++i) {
      Cand q;
      for (int k = 0; k < 3; ++k)
        q.h.p[k] = x[3 * i + k] + a * cell[k] + b * cell[3 + k] + c * cell[6 + k];
      if (!g.bin_in(q.h.p, q.bin)) continue;
      q.h.atom = int32_t(i);
      q.h.img = int32_t(m);
      out.push_back(q);
    }
  });
  // counting sort by bin (stable: (image, atom) order within a bin)
  std::vector<int64_t> head(nbins + 1, 0);
  for (const auto& v : cand)
    for (const auto& q : v) head[q.bin + 1]++;
  for (int64_t k = 0; k < nbins; ++k) head[k + 1] += head[k];
  std::vector<Hot> hot(static_cast<size_t>(head[nbins]));
  {
    std::vector<int64_t> cur(head.begin(), head.end() - 1);
    for (auto& v : cand) {
      for (const auto& q : v) hot[size_t(cur[q.bin]++)] = q.h;
      std::vector<Cand>().swap(v);
    }
  }
  // Pair search over fixed chunks of atoms (as the old path: at most 256), each into its own buffer of
  // (i, j, S0, S1, S2) rows. A serial search is one chunk (the same rows in the same order, one growing buffer).
  const bool par_search = threads && N >= kParSearch;
  const int64_t nchunk = par_search ? std::min<int64_t>(N, 256) : 1;
  std::vector<std::vector<int32_t>> buf(nchunk);
  for_tasks(nchunk, par_search, [&](int64_t chunk) {
    const int64_t i0 = N * chunk / nchunk, i1 = N * (chunk + 1) / nchunk;
    auto& out = buf[chunk];
    for (int64_t i = i0; i < i1; ++i) {
      int b[3];
      g.bin_of(&x[3 * i], b);
      const double xi[3] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
      const int c_lo = std::max(0, b[2] - g.reach[2]), c_hi = std::min(g.nb[2] - 1, b[2] + g.reach[2]);
      if (c_lo > c_hi) continue;
      for (int da = -g.reach[0]; da <= g.reach[0]; ++da) {
        const int ba = b[0] + da;
        if (ba < 0 || ba >= g.nb[0]) continue;
        for (int db = -g.reach[1]; db <= g.reach[1]; ++db) {
          const int bb = b[1] + db;
          if (bb < 0 || bb >= g.nb[1]) continue;
          const int64_t row = (int64_t(ba) * g.nb[1] + bb) * g.nb[2];
          const int64_t t1 = head[row + c_hi + 1];
          for (int64_t t = head[row + c_lo]; t < t1; ++t) {
            const Hot& q = hot[size_t(t)];
            const int64_t j = q.atom;
            const int32_t* qS = img[size_t(q.img)].data();
            if (j == i && qS[0] == 0 && qS[1] == 0 && qS[2] == 0) continue;
            double d2 = 0;
            for (int k = 0; k < 3; ++k) {
              const double d = q.p[k] - xi[k];
              d2 += d * d;
            }
            if (d2 >= rc2) continue;
            int64_t S[3];
            for (int k = 0; k < 3; ++k)
              S[k] = int64_t(qS[k]) - wrap[3 * j + k] + wrap[3 * i + k];
            // Wrapping can round distinct input positions onto the same point.
            // Check the original displacement, not its squared norm (which can underflow).
            bool coincident = true;
            for (int k = 0; k < 3; ++k) {
              const double image = S[0] * cell[k] + S[1] * cell[3 + k] + S[2] * cell[6 + k];
              coincident = coincident && pos[3 * j + k] - pos[3 * i + k] + image == 0;
            }
            if (coincident)
              throw std::runtime_error("neighbour list: coincident atoms " + std::to_string(i) +
                  " and " + std::to_string(j) + " with image shift [" + std::to_string(S[0]) +
                  ", " + std::to_string(S[1]) + ", " + std::to_string(S[2]) + "]");
            for (int k = 0; k < 3; ++k)
              if (S[k] < std::numeric_limits<int32_t>::min() || S[k] > std::numeric_limits<int32_t>::max())
                throw std::runtime_error("neighbour list: image shift exceeds int32 range");
            // shift for the *unwrapped* input positions
            out.insert(out.end(), {int32_t(i), int32_t(j), int32_t(S[0]), int32_t(S[1]), int32_t(S[2])});
          }
        }
      }
    }
  });
  std::vector<size_t> off(nchunk + 1, 0);
  for (int64_t c = 0; c < nchunk; ++c) off[c + 1] = off[c] + buf[c].size() / 5;
  const size_t total = off[nchunk];
  snd.resize(total);
  rcv.resize(total);
  shift.resize(3 * total);
  for_tasks(nchunk, threads && int64_t(total) >= kParCopy, [&](int64_t c) {
    const int32_t* src = buf[c].data();
    const size_t n = buf[c].size() / 5, o = off[c];
    for (size_t e = 0; e < n; ++e) {
      snd[o + e] = src[5 * e];
      rcv[o + e] = src[5 * e + 1];
      std::memcpy(&shift[3 * (o + e)], src + 5 * e + 2, 3 * sizeof(int32_t));
    }
    std::vector<int32_t>().swap(buf[c]);
  });
}
}  // namespace

int64_t nl_point_limit(bool thin) {
  const int64_t base = thin ? kNlMaxThinPoints : kNlMaxPoints;
  const char* v = std::getenv("TM_NL_MAX_POINTS");
  if (v && *v) {
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end != v && *end == '\0' && x > base) return int64_t(x);
  }
  return base;
}

void neighbor_list(int64_t N, const double* pos, const double* cell, const bool* pbc,
                   double cutoff, NlVec& snd, NlVec& rcv, NlVec& shift) {
  snd.clear();
  rcv.clear();
  shift.clear();
  const PointLimits limit{nl_point_limit(false), nl_point_limit(true)};
  if (par_path())
    neighbor_list_v1(N, pos, cell, pbc, cutoff, snd, rcv, shift, true, limit);
  else
    neighbor_list_v0(N, pos, cell, pbc, cutoff, snd, rcv, shift, limit);
}

void neighbor_list_batch(int64_t nsys, const int64_t* atom_off, const double* pos, const double* cells,
                         const uint8_t* pbc, double cutoff, NlVec& snd, NlVec& rcv, NlVec& shift,
                         std::vector<int64_t>& edge_off) {
  constexpr int64_t kSmall = 256;  // systems below this many atoms: one per thread
  snd.clear();
  rcv.clear();
  shift.clear();
  edge_off.assign(size_t(std::max<int64_t>(nsys, 0)) + 1, 0);
  if (nsys <= 0) return;
  const bool v1 = par_path();
  const PointLimits limit{nl_point_limit(false), nl_point_limit(true)};
  std::vector<NlVec> s(nsys), r(nsys), sh(nsys);
  std::vector<std::exception_ptr> err(nsys);
  auto one = [&](int64_t k, bool threads) {
    const int64_t n = atom_off[k + 1] - atom_off[k];
    if (n == 0) return;
    const bool p[3] = {pbc[3 * k] != 0, pbc[3 * k + 1] != 0, pbc[3 * k + 2] != 0};
    try {
      if (v1)
        neighbor_list_v1(n, pos + 3 * atom_off[k], cells + 9 * k, p, cutoff, s[k], r[k], sh[k], threads, limit);
      else
        neighbor_list_v0(n, pos + 3 * atom_off[k], cells + 9 * k, p, cutoff, s[k], r[k], sh[k], limit);
    } catch (...) {
      err[k] = std::current_exception();
    }
  };
  int64_t nsmall = 0;
  for (int64_t k = 0; k < nsys; ++k) nsmall += atom_off[k + 1] - atom_off[k] < kSmall;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (nsmall > 1)
#endif
  for (int64_t k = 0; k < nsys; ++k)
    if (atom_off[k + 1] - atom_off[k] < kSmall) one(k, false);
  for (int64_t k = 0; k < nsys; ++k)
    if (atom_off[k + 1] - atom_off[k] >= kSmall) one(k, true);
  for (int64_t k = 0; k < nsys; ++k)
    if (err[k]) std::rethrow_exception(err[k]);
  for (int64_t k = 0; k < nsys; ++k) edge_off[k + 1] = edge_off[k] + int64_t(s[k].size());
  const int64_t total = edge_off[nsys];
  snd.resize(size_t(total));
  rcv.resize(size_t(total));
  shift.resize(size_t(3 * total));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (nsys > 1 && total >= kParCopy)
#endif
  for (int64_t k = 0; k < nsys; ++k) {
    const int64_t o = edge_off[k];
    const int32_t a0 = int32_t(atom_off[k]);
    for (size_t e = 0; e < s[k].size(); ++e) {
      snd[size_t(o) + e] = s[k][e] + a0;
      rcv[size_t(o) + e] = r[k][e] + a0;
    }
    if (!sh[k].empty()) std::memcpy(&shift[size_t(3 * o)], sh[k].data(), sh[k].size() * sizeof(int32_t));
  }
}

}  // namespace turbomace

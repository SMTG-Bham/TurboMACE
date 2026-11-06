// Native neighbour list (one periodic or open system): binned cell list over
// the wrapped atoms plus every periodic image that can lie within the cutoff.
// Returns a full list: for each pair (i, j) within the cutoff (excluding the
// zero-shift self pair), vec = pos[j] - pos[i] + S @ cell with integer S.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/neighbors.hpp"

namespace turbomace {

namespace {
void inv3(const double* A, double* B) {
  const double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
                     A[2] * (A[3] * A[7] - A[4] * A[6]);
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
}  // namespace

void neighbor_list(int64_t N, const double* pos, const double* cell, const bool* pbc,
                   double cutoff, std::vector<int32_t>& snd, std::vector<int32_t>& rcv,
                   std::vector<int32_t>& shift) {
  snd.clear();
  rcv.clear();
  shift.clear();
  if (N < 0 || N > std::numeric_limits<int32_t>::max())
    throw std::runtime_error("neighbour list: atom count exceeds int32 index range");
  const double rc2 = cutoff * cutoff;
  if (!std::isfinite(cutoff) || cutoff <= 0 || !std::isfinite(rc2) || rc2 == 0)
    throw std::runtime_error("neighbour list: cutoff and its square must be finite and positive");
  for (int k = 0; k < 9; ++k)
    if (!std::isfinite(cell[k]))
      throw std::runtime_error("neighbour list: cell must contain only finite values");
  const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
  // wrap into the cell along periodic directions; remember the integer wrap
  std::vector<double> x(3 * N);
  std::vector<int32_t> wrap(3 * N, 0);
  double inv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  int nrep[3] = {0, 0, 0};
  if (any_pbc) {
    inv3(cell, inv);  // row-vector cell: frac = pos @ inv(cell)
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
  if (N == 0) return;
  for (int64_t i = 0; i < N; ++i) {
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
  // candidate points: all atoms in all images within the repeat range
  struct Pt {
    double p[3];
    int32_t atom;
    int32_t S[3];
  };
  std::vector<Pt> pts;
  pts.reserve(size_t(2 * nrep[0] + 1) * size_t(2 * nrep[1] + 1) * size_t(2 * nrep[2] + 1) * size_t(N));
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
  // bin candidates (cartesian, bin = cutoff) over the bounding box of the real atoms +- cutoff
  double lo[3], hi[3];
  for (int k = 0; k < 3; ++k) {
    lo[k] = hi[k] = x[k];
    for (int64_t i = 1; i < N; ++i) {
      lo[k] = std::min(lo[k], x[3 * i + k]);
      hi[k] = std::max(hi[k], x[3 * i + k]);
    }
    lo[k] -= cutoff;
    hi[k] += cutoff;
    if (!std::isfinite(lo[k]) || !std::isfinite(hi[k]) ||
        !std::isfinite(hi[k] - lo[k]) || hi[k] <= lo[k])
      throw std::runtime_error("neighbour list: coordinate range cannot represent a finite search box");
  }
  // Bins of half a cutoff (a full cutoff would scan about 6.5x more candidates than needed). The
  // number of bins is capped by the number of candidate points, so a very sparse system cannot
  // allocate an enormous grid; the number of neighbouring bins to scan follows from the bin width.
  constexpr double kSub = 2.0;
  int nb[3];
  for (int k = 0; k < 3; ++k) {
    const double count = (hi[k] - lo[k]) / (cutoff / kSub);
    nb[k] = count >= 1024 ? 1024 : std::max(1, int(count));
  }
  {
    const double max_bins = 8.0 * double(pts.size()) + 64.0;
    const double total = double(nb[0]) * nb[1] * nb[2];
    if (total > max_bins) {
      const double f = std::cbrt(max_bins / total);
      for (int k = 0; k < 3; ++k) nb[k] = std::max(1, int(nb[k] * f));
    }
  }
  int reach[3];  // neighbouring bins to scan on each side: ceil(cutoff / bin width)
  for (int k = 0; k < 3; ++k) {
    const double width = (hi[k] - lo[k]) / nb[k];
    reach[k] = std::min(nb[k], std::max(1, int(std::ceil(cutoff / width))));
  }
  auto bin_of = [&](const double* p, int* b) {
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(p[k]))
        throw std::runtime_error("neighbour list: nonfinite wrapped or image position");
      // Classify outside points before subtraction/conversion can overflow.
      if (p[k] < lo[k]) b[k] = -1;
      else if (p[k] >= hi[k]) b[k] = nb[k];
      else b[k] = int((p[k] - lo[k]) / (hi[k] - lo[k]) * nb[k]);
    }
  };
  const int64_t nbins = int64_t(nb[0]) * nb[1] * nb[2];
  std::vector<int64_t> head(nbins + 1, 0);
  std::vector<int64_t> pbin(pts.size(), -1);
  for (size_t q = 0; q < pts.size(); ++q) {
    int b[3];
    bin_of(pts[q].p, b);
    if (b[0] < 0 || b[1] < 0 || b[2] < 0 || b[0] >= nb[0] || b[1] >= nb[1] || b[2] >= nb[2]) continue;
    pbin[q] = (int64_t(b[0]) * nb[1] + b[1]) * nb[2] + b[2];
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
        bin_of(&x[3 * i], b);
        for (int da = -reach[0]; da <= reach[0]; ++da)
          for (int db = -reach[1]; db <= reach[1]; ++db)
            for (int dc = -reach[2]; dc <= reach[2]; ++dc) {
              const int ba = b[0] + da, bb = b[1] + db, bc = b[2] + dc;
              if (ba < 0 || bb < 0 || bc < 0 || ba >= nb[0] || bb >= nb[1] || bc >= nb[2]) continue;
              const int64_t bin = (int64_t(ba) * nb[1] + bb) * nb[2] + bc;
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

}  // namespace turbomace

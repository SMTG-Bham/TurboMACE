// Native neighbour list (one periodic or open system): binned cell list over
// the wrapped atoms plus every periodic image that can lie within the cutoff.
// Returns a full list: for each pair (i, j) within the cutoff (excluding the
// zero-shift self pair), vec = pos[j] - pos[i] + S @ cell with integer S.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "turbomace/neighbors.hpp"

namespace turbomace {

namespace {
void inv3(const double* A, double* B) {
  const double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
                     A[2] * (A[3] * A[7] - A[4] * A[6]);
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
  if (N == 0) return;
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
      nrep[k] = int(std::ceil(cutoff / h));
    }
  }
  for (int64_t i = 0; i < N; ++i) {
    double f[3];
    for (int k = 0; k < 3; ++k)
      f[k] = pos[3 * i] * inv[k] + pos[3 * i + 1] * inv[3 + k] + pos[3 * i + 2] * inv[6 + k];
    for (int k = 0; k < 3; ++k)
      if (any_pbc && pbc[k]) {
        const double w = std::floor(f[k]);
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
  }
  int nb[3];
  for (int k = 0; k < 3; ++k) nb[k] = std::max(1, std::min(1024, int((hi[k] - lo[k]) / cutoff)));
  auto bin_of = [&](const double* p, int* b) {
    for (int k = 0; k < 3; ++k) {
      int v = int((p[k] - lo[k]) / (hi[k] - lo[k]) * nb[k]);
      b[k] = v < 0 ? -1 : (v >= nb[k] ? nb[k] : v);  // out of range => outside the box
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
  const double rc2 = cutoff * cutoff;
  for (int64_t i = 0; i < N; ++i) {
    int b[3];
    bin_of(&x[3 * i], b);
    for (int da = -1; da <= 1; ++da)
      for (int db = -1; db <= 1; ++db)
        for (int dc = -1; dc <= 1; ++dc) {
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
            snd.push_back(int32_t(i));
            rcv.push_back(int32_t(j));
            // shift for the *unwrapped* input positions
            for (int k = 0; k < 3; ++k) shift.push_back(q.S[k] - wrap[3 * j + k] + wrap[3 * i + k]);
          }
        }
  }
}

}  // namespace turbomace

// Bricks of one large structure: see turbomace/bricks.hpp.
#include "turbomace/bricks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "turbomace/parallel.hpp"

namespace turbomace {
namespace {

// rows i/span of the inverse of the lattice: fractional = r @ inverse
std::array<double, 9> invert(const double* a) {
  const double c00 = a[4] * a[8] - a[5] * a[7], c01 = a[5] * a[6] - a[3] * a[8], c02 = a[3] * a[7] - a[4] * a[6];
  const double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
  if (!(std::abs(det) > 1e-10) || !std::isfinite(det)) throw std::invalid_argument("bricks: the lattice has no volume");
  const double d = 1.0 / det;
  return {c00 * d, (a[2] * a[7] - a[1] * a[8]) * d, (a[1] * a[5] - a[2] * a[4]) * d,
          c01 * d, (a[0] * a[8] - a[2] * a[6]) * d, (a[2] * a[3] - a[0] * a[5]) * d,
          c02 * d, (a[1] * a[6] - a[0] * a[7]) * d, (a[0] * a[4] - a[1] * a[3]) * d};
}

inline double along(const std::array<double, 9>& inv, const double* r, int axis) {
  return r[0] * inv[size_t(axis)] + r[1] * inv[size_t(3 + axis)] + r[2] * inv[size_t(6 + axis)];
}

}  // namespace

Bricks::Bricks(int64_t n, const double* positions, const double* lattice, const std::array<bool, 3>& periodic,
               double width, double cutoff, int layers)
    : n_(n), layers_(layers), periodic_(periodic) {
  if (n < 0 || n >= int64_t(1) << 40) throw std::invalid_argument("bricks: unsupported number of atoms");
  if (!(width > 0) || !(cutoff > 0) || layers < 1) throw std::invalid_argument("bricks: invalid cutoff or layers");
  std::copy(lattice, lattice + 9, lattice_.begin());
  inverse_ = invert(lattice);
  const int threads = tm_max_threads();

  // extents along open axes, and a check of every coordinate
  std::vector<std::array<double, 7>> part(size_t(threads),
                                          {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, 0.0});
#pragma omp parallel num_threads(threads)
  {
    std::array<double, 7> p = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, 0.0};
#pragma omp for schedule(static)
    for (int64_t i = 0; i < n; ++i)
      for (int a = 0; a < 3; ++a) {
        const double f = along(inverse_, positions + 3 * i, a);
        if (!(std::abs(f) < 1e9)) p[6] = 1.0;  // also NaN
        p[size_t(a)] = std::min(p[size_t(a)], f);
        p[size_t(3 + a)] = std::max(p[size_t(3 + a)], f);
      }
    part[size_t(tm_thread_id())] = p;
  }
  for (const auto& p : part)
    if (p[6] != 0.0) throw std::invalid_argument("positions must be finite and near the cell");
  for (int a = 0; a < 3; ++a) {
    // distance between the faces that the axis crosses
    const double g = std::sqrt(inverse_[size_t(a)] * inverse_[size_t(a)] + inverse_[size_t(3 + a)] * inverse_[size_t(3 + a)] +
                               inverse_[size_t(6 + a)] * inverse_[size_t(6 + a)]);
    if (periodic[size_t(a)]) {
      lo_[size_t(a)] = 0.0;
      span_[size_t(a)] = 1.0;
    } else {
      double lo = INFINITY, hi = -INFINITY;
      for (const auto& p : part) lo = std::min(lo, p[size_t(a)]), hi = std::max(hi, p[size_t(3 + a)]);
      if (!(hi >= lo)) lo = hi = 0.0;
      lo_[size_t(a)] = lo;
      span_[size_t(a)] = std::max(hi - lo, 1e-3 * width * g) * (1.0 + 1e-12);
    }
    const double length = span_[size_t(a)] / g;
    dim_[size_t(a)] = std::max<int64_t>(1, int64_t(std::floor(length / width)));
  }
  // An almost empty box (a droplet far from others, a slab in vacuum) needs no fine grid: at most two cells per atom.
  while (double(dim_[0]) * double(dim_[1]) * double(dim_[2]) > 2.0 * double(n) + 64.0) {
    auto& big = *std::max_element(dim_.begin(), dim_.end());
    big = (big + 1) / 2;
  }
  for (int k = 1; k <= layers; ++k) {
    std::array<int64_t, 3> r{};
    for (int a = 0; a < 3; ++a) {
      const double g = std::sqrt(inverse_[size_t(a)] * inverse_[size_t(a)] + inverse_[size_t(3 + a)] * inverse_[size_t(3 + a)] +
                                 inverse_[size_t(6 + a)] * inverse_[size_t(6 + a)]);
      const double w = span_[size_t(a)] / g / double(dim_[size_t(a)]);
      r[size_t(a)] = std::max<int64_t>(1, int64_t(std::ceil(k * cutoff / w - 1e-12)));
    }
    reach_.push_back(r);
  }

  // counting sort of the atoms by cell, stable, so that the order does not depend on the number of threads
  const int64_t nc = dim_[0] * dim_[1] * dim_[2];
  start_.assign(size_t(nc + 1), 0);
  order_.resize(size_t(n));
  if (n >= int64_t(1) << 32) order_hi_.resize(size_t(n));
  // Two passes: atoms to slabs of cells by the blocks of each thread, then each slab by one thread. A thread then
  // needs no count array over the whole grid.
  const int64_t slabs = std::min<int64_t>(nc, 16 * int64_t(threads));  // (times nc far below 2^63)
  const auto slab_of = [&](int64_t c) { return c * slabs / nc; };
  std::vector<int64_t> at(size_t(threads + 1) * size_t(slabs), 0);
  std::vector<uint32_t> first(static_cast<size_t>(n));
  std::vector<uint8_t> first_hi(order_hi_.size());
#pragma omp parallel num_threads(threads)
  {
    const int t = tm_thread_id();
    std::vector<int64_t> mine(size_t(slabs), 0);
    std::array<int32_t, 3> image{};
#pragma omp for schedule(static)
    for (int64_t i = 0; i < n; ++i) ++mine[size_t(slab_of(cell_of(positions + 3 * i, image)))];
    for (int64_t s = 0; s < slabs; ++s) at[size_t(t) * size_t(slabs) + size_t(s)] = mine[size_t(s)];
#pragma omp barrier
#pragma omp single
    {
      int64_t sum = 0;
      for (int64_t s = 0; s < slabs; ++s)
        for (int u = 0; u <= threads; ++u) {
          int64_t& x = at[size_t(u) * size_t(slabs) + size_t(s)];
          const int64_t c = u < threads ? x : 0;
          x = sum;  // (the last row: the end of each slab)
          sum += c;
        }
    }
    for (int64_t s = 0; s < slabs; ++s) mine[size_t(s)] = at[size_t(t) * size_t(slabs) + size_t(s)];
#pragma omp for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      const int64_t k = mine[size_t(slab_of(cell_of(positions + 3 * i, image)))]++;
      first[size_t(k)] = uint32_t(i);
      if (!first_hi.empty()) first_hi[size_t(k)] = uint8_t(i >> 32);
    }
#pragma omp for schedule(dynamic, 1)
    for (int64_t s = 0; s < slabs; ++s) {
      const int64_t b0 = at[size_t(s)], b1 = at[size_t(threads) * size_t(slabs) + size_t(s)];
      // the cells of slab s
      int64_t c0 = (s * nc + slabs - 1) / slabs, c1 = ((s + 1) * nc + slabs - 1) / slabs;
      std::vector<int64_t> count(size_t(c1 - c0 + 1), 0), key(size_t(b1 - b0));
      for (int64_t k = b0; k < b1; ++k) {
        const int64_t i = int64_t(first[size_t(k)]) | (first_hi.empty() ? 0 : int64_t(first_hi[size_t(k)]) << 32);
        key[size_t(k - b0)] = cell_of(positions + 3 * i, image) - c0;
        ++count[size_t(key[size_t(k - b0)] + 1)];
      }
      for (size_t c = 1; c < count.size(); ++c) count[c] += count[c - 1];
      for (int64_t c = c0; c < c1; ++c) start_[size_t(c)] = b0 + count[size_t(c - c0)];
      for (int64_t k = b0; k < b1; ++k) {
        const int64_t d = b0 + count[size_t(key[size_t(k - b0)])]++;
        order_[size_t(d)] = first[size_t(k)];
        if (!first_hi.empty()) order_hi_[size_t(d)] = first_hi[size_t(k)];
      }
    }
  }
  start_[size_t(nc)] = n;
}

int64_t Bricks::cell_of(const double* r, std::array<int32_t, 3>& image) const {
  int64_t c = 0;
  for (size_t a = 0; a < 3; ++a) {
    double f = along(inverse_, r, int(a));
    if (periodic_[a]) {
      const double w = std::floor(f);
      image[a] = int32_t(-w);  // added to the position to bring it into the cell
      f -= w;
    } else {
      image[a] = 0;
      f = (f - lo_[a]) / span_[a];
    }
    c = c * dim_[a] + std::clamp<int64_t>(int64_t(f * double(dim_[a])), 0, dim_[a] - 1);
  }
  return c;
}

// The cells of a box and its halo, shell by shell: f(shell, cell, image). Within a shell the cells go in rows along the
// last axis.
template <class F> void Bricks::visit(const Box& box, F&& f) const {
  for (int k = 0; k <= layers_; ++k) {
    const std::array<int64_t, 3> r = k ? reach_[size_t(k - 1)] : std::array<int64_t, 3>{};
    const std::array<int64_t, 3> q = k > 1 ? reach_[size_t(k - 2)] : std::array<int64_t, 3>{};
    std::array<int64_t, 3> a0{}, a1{};
    for (size_t a = 0; a < 3; ++a) {
      a0[a] = box.lo[a] - r[a];
      a1[a] = box.hi[a] + r[a];
      if (!periodic_[a]) a0[a] = std::max<int64_t>(a0[a], 0), a1[a] = std::min(a1[a], dim_[a]);
    }
    const auto inner = [&](int64_t c, size_t a) { return c >= box.lo[a] - q[a] && c < box.hi[a] + q[a]; };
    const auto wrap = [&](int64_t c, size_t a, int32_t& image) {
      const int64_t w = c >= 0 ? c / dim_[a] : -((-c + dim_[a] - 1) / dim_[a]);
      image = int32_t(w);
      return c - w * dim_[a];
    };
    std::array<int32_t, 3> image{};
    for (int64_t x = a0[0]; x < a1[0]; ++x) {
      const int64_t cx = wrap(x, 0, image[0]);
      for (int64_t y = a0[1]; y < a1[1]; ++y) {
        const int64_t cy = wrap(y, 1, image[1]);
        const bool in = k > 0 && inner(x, 0) && inner(y, 1);
        for (int64_t z = a0[2]; z < a1[2]; ++z) {
          if (in && inner(z, 2)) {  // the shells before this one
            z = box.hi[2] + q[2] - 1;
            continue;
          }
          const int64_t cz = wrap(z, 2, image[2]);
          f(k, (cx * dim_[1] + cy) * dim_[2] + cz, image);
        }
      }
    }
  }
}

void Bricks::measure(Box& box) const {
  box.rows.assign(size_t(layers_ + 1), 0);
  visit(box, [&](int k, int64_t c, const std::array<int32_t, 3>&) {
    box.rows[size_t(k)] += start_[size_t(c + 1)] - start_[size_t(c)];
  });
  for (size_t k = 1; k < box.rows.size(); ++k) box.rows[k] += box.rows[k - 1];
  box.repeats = false;
  for (size_t a = 0; a < 3; ++a)
    if (periodic_[a] && box.hi[a] - box.lo[a] + 2 * reach_.back()[a] > dim_[a]) box.repeats = true;
}

bool Bricks::cut(int64_t max_rows) {
  if (max_rows < 1) throw std::invalid_argument("bricks: max_rows must be positive");
  boxes_.clear();
  if (!n_) return true;
  // Equal boxes as near to cubes as the cell allows. From one box on, the axis with the longest side is cut once more
  // until the average box with its halo fits, and a few further ways around that one are compared by their work.
  std::array<double, 3> w{};  // Angstrom per cell
  for (size_t a = 0; a < 3; ++a) {
    const double g = std::sqrt(inverse_[a] * inverse_[a] + inverse_[3 + a] * inverse_[3 + a] + inverse_[6 + a] * inverse_[6 + a]);
    w[a] = span_[a] / g / double(dim_[a]);
  }
  const double density = double(n_) / (double(dim_[0]) * double(dim_[1]) * double(dim_[2]));
  const auto extended = [&](const std::array<int64_t, 3>& m) {  // cells of the largest box with its halo
    double v = 1;
    for (size_t a = 0; a < 3; ++a) {
      const int64_t side = (dim_[a] + m[a] - 1) / m[a];
      const int64_t wide = side + 2 * reach_.back()[a];
      v *= double(periodic_[a] ? wide : std::min(wide, dim_[a]));  // (images repeat along a periodic axis)
    }
    return v;
  };
  std::array<int64_t, 3> parts = {1, 1, 1};
  const auto count = [](const std::array<int64_t, 3>& m) { return double(m[0]) * double(m[1]) * double(m[2]); };
  while (density * extended(parts) > double(max_rows)) {
    size_t best = 3;
    for (size_t a = 0; a < 3; ++a) {
      if (parts[a] >= dim_[a]) continue;
      if (best == 3 || double(dim_[a]) * w[a] / double(parts[a]) > double(dim_[best]) * w[best] / double(parts[best])) best = a;
    }
    if (best == 3) break;
    ++parts[best];
  }
  const std::array<int64_t, 3> base = parts;
  double work = count(parts) * extended(parts);
  for (int64_t x = std::max<int64_t>(1, base[0] - 2); x <= std::min(dim_[0], base[0] + 2); ++x)
    for (int64_t y = std::max<int64_t>(1, base[1] - 2); y <= std::min(dim_[1], base[1] + 2); ++y)
      for (int64_t z = std::max<int64_t>(1, base[2] - 2); z <= std::min(dim_[2], base[2] + 2); ++z) {
        const std::array<int64_t, 3> m = {x, y, z};
        const double e = extended(m);
        if (density * e <= double(max_rows) && count(m) * e < work) work = count(m) * e, parts = m;
      }
  std::vector<Box> todo;
  for (int64_t x = 0; x < parts[0]; ++x)
    for (int64_t y = 0; y < parts[1]; ++y)
      for (int64_t z = 0; z < parts[2]; ++z) {
        Box b;
        const std::array<int64_t, 3> i = {x, y, z};
        for (size_t a = 0; a < 3; ++a) {
          b.lo[a] = i[a] * dim_[a] / parts[a];
          b.hi[a] = (i[a] + 1) * dim_[a] / parts[a];
        }
        todo.push_back(std::move(b));
      }
  // Boxes denser than the average are halved along their longest side, where their atoms halve.
  bool fits = true;
  std::vector<Box> done;
  while (!todo.empty()) {
    const int64_t m = int64_t(todo.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < m; ++i) measure(todo[size_t(i)]);
    std::vector<Box> next;
    for (auto& b : todo) {
      if (!b.rows[0]) continue;  // no atoms of its own
      size_t axis = 3;
      for (size_t a = 0; a < 3; ++a)
        if (b.hi[a] - b.lo[a] > 1 &&
            (axis == 3 || double(b.hi[a] - b.lo[a]) * w[a] > double(b.hi[axis] - b.lo[axis]) * w[axis])) axis = a;
      if (b.rows.back() <= max_rows || axis == 3) {
        if (b.rows.back() > max_rows) fits = false;
        done.push_back(std::move(b));
        continue;
      }
      std::vector<int64_t> plane(size_t(b.hi[axis] - b.lo[axis]), 0);
      for (int64_t x = b.lo[0]; x < b.hi[0]; ++x)
        for (int64_t y = b.lo[1]; y < b.hi[1]; ++y)
          for (int64_t z = b.lo[2]; z < b.hi[2]; ++z) {
            const int64_t c = (x * dim_[1] + y) * dim_[2] + z;
            plane[size_t((axis == 0 ? x : axis == 1 ? y : z) - b.lo[axis])] += start_[size_t(c + 1)] - start_[size_t(c)];
          }
      int64_t sum = 0, at = b.lo[axis] + 1, gap = std::numeric_limits<int64_t>::max();
      for (size_t p = 0; p + 1 < plane.size(); ++p) {
        sum += plane[p];
        const int64_t d = std::abs(2 * sum - b.rows[0]);
        if (d < gap) gap = d, at = b.lo[axis] + int64_t(p) + 1;
      }
      Box c = b;
      b.hi[axis] = at;
      c.lo[axis] = at;
      next.push_back(std::move(b));
      next.push_back(std::move(c));
    }
    todo = std::move(next);
  }
  std::sort(done.begin(), done.end(), [](const Box& a, const Box& b) { return a.lo < b.lo; });
  boxes_ = std::move(done);
  return fits;
}

int64_t Bricks::max_rows() const {
  int64_t m = 0;
  for (const auto& b : boxes_) m = std::max(m, b.rows.back());
  return m;
}

int64_t Bricks::total_rows() const {
  int64_t m = 0;
  for (const auto& b : boxes_) m += b.rows.back();
  return m;
}

void Bricks::pieces(const Box& box, std::vector<Piece>& out) const {
  out.clear();
  int64_t row = 0;
  visit(box, [&](int, int64_t c, const std::array<int32_t, 3>& image) {
    const int64_t k = start_[size_t(c + 1)] - start_[size_t(c)];
    if (k) out.push_back({c, row, image});
    row += k;
  });
}

void Bricks::gather(int64_t b, const double* positions, const int32_t* species, double* out_positions,
                    int32_t* out_species, int64_t* out_atoms) const {
  const Box& box = boxes_.at(size_t(b));
  std::vector<Piece> parts;
  pieces(box, parts);
  const int64_t m = int64_t(parts.size());
#pragma omp parallel for schedule(static)
  for (int64_t p = 0; p < m; ++p) {
    const Piece& piece = parts[size_t(p)];
    int64_t row = piece.row;
    for (int64_t k = start_[size_t(piece.cell)]; k < start_[size_t(piece.cell + 1)]; ++k, ++row) {
      const int64_t i = atom(k);
      std::array<int32_t, 3> image{};
      cell_of(positions + 3 * i, image);
      for (size_t a = 0; a < 3; ++a) image[a] += piece.image[a];
      for (size_t x = 0; x < 3; ++x) {
        double v = positions[3 * i + int64_t(x)];
        for (size_t a = 0; a < 3; ++a)
          if (image[a]) v += image[a] * lattice_[3 * a + x];
        out_positions[3 * row + int64_t(x)] = v;
      }
      out_species[row] = species[i];
      out_atoms[row] = i;
    }
  }
}

void Bricks::scatter(int64_t b, const int64_t* atoms, const double* rows, double* forces) const {
  const Box& box = boxes_.at(size_t(b));
  const int64_t m = box.rows.back();
#pragma omp parallel for schedule(static) if (!box.repeats)
  for (int64_t i = 0; i < m; ++i)
    for (int64_t x = 0; x < 3; ++x) forces[3 * atoms[i] + x] += rows[3 * i + x];
}

int64_t Bricks::bytes() const {
  return int64_t(start_.capacity() * sizeof(int64_t) + order_.capacity() * sizeof(uint32_t) + order_hi_.capacity());
}

}  // namespace turbomace

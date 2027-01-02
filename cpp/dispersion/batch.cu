// D3 with rational damping for every system of a batch, as sums over atom pairs and lattice translations.
//
// The C6 coefficient of an atom pair is the same for all its periodic images, so the geometry enters only through a few
// sums over the images of each pair (src/host/host_image_sums.hpp, which the host evaluates the same way). One kernel
// forms them for every pair i <= j of every system; the coordination numbers, C6 coefficients and derivatives are then
// sums over the atoms of a system. Compared with a DispersionContext per system there are five launches per call instead
// of a dozen per system, no neighbour list and no wait for the host: the translations depend on the cells alone.
//
// Where every system has kTileAtoms atoms or more, no sum of a pair is stored. Warps take the pairs in tiles of blocks of
// 32 atoms and add up what each atom gets, in three passes over the images: the coordination numbers, the pair term with
// its C6 coefficients, and the forces through the coordination numbers.
#include "turbomace/dispersion_batch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "src/common/d3_math.hpp"
#include "src/common/env.hpp"
#include "src/core/image_table.hpp"
#include "src/core/lattice.hpp"
#include "src/cuda/cuda_check.cuh"
#include "src/cuda/device_model.cuh"
#include "src/cuda/device_util.cuh"
#include "src/cuda/precision.cuh"
#include "src/cuda/resources.cuh"
#include "vanderfast/error.hpp"
#include "vanderfast/reference_data.hpp"

#include "bridge_common.hpp"

namespace turbomace {
using namespace dispersion_detail;
namespace vc = vanderfast::cuda;
namespace math = vanderfast::math;
using vanderfast::ImageTable;

namespace {

constexpr int kPad = vc::kRefPad;
constexpr int kLevels = ImageTable::kLevels;
constexpr std::int64_t kTileAtoms = 1000;      // of the smallest system, from which pairs are taken in tiles
constexpr std::int64_t kChunkPairs = 2200000;  // pairs whose sums are stored at a time (up to 160 bytes each)
constexpr double kLaneImages = 1600.0;  // threads of a pair: at most this times its images over the pairs of a launch
constexpr std::int64_t kSingleLanePairs = 400000;  // pairs from which one thread each is fastest in single precision

// One system of the batch.
struct System {
  double cell[9];       // rows, bohr (open directions completed)
  double inverse[9];    // fractional coordinates are x inverse; zero columns along the open directions
  double per_length;    // levels per bohr from the centre of a bin (ImageTable)
  std::int64_t pair;    // first pair
  int atom, atoms;
  int bins[3], bin;     // bins along the cell vectors, and the first of them
  int species, n_species;  // its list of species
  int u;                // first row of its contracted weights
};

// The translations of the pairs in one bin (ImageTable::Bin).
struct Bin {
  int first;
  int inner[kLevels + 1], outer[kLevels + 1];
};

// The pairs of two blocks of up to 32 atoms of a system, from its atoms ``i`` <= ``j`` on.
struct Tile {
  int system, i, j;
};

// The sums of an atom over the tiles are whole numbers of these units, so that they do not depend on the order.
constexpr double kCountUnit = 1.0 / (1ULL << 52);   // of coordination numbers below 2,048
constexpr double kEnergyUnit = 1.0 / (1ULL << 56);  // hartree (and per bohr) below 128: energies, dE/dCN and gradients
constexpr double kVirialUnit = 1.0 / (1ULL << 50);  // hartree below 8,192

struct View {
  const System* systems;      // [S]
  const int* system;          // [N] system of each atom, atoms ordered by system
  const int* order;           // [N] index of the atom in the caller's arrays
  const int* species;         // [N] species in the model
  const int* local;           // [N] species in its system's list
  const int* list;            // the systems' lists of species
  const double* positions;    // [3 N] the caller's, Å
  const double* x;            // translations, bohr
  const double* y;
  const double* z;
  const float4* single;       // the same translations in single precision
  const Bin* bins;
  vc::ModelView m;
  std::int64_t first_pair;    // of the chunk: the origin of the four arrays below
  double* s;                  // [pairs] sum of the counting function
  double* f;                  // [pairs] sum of the damped 1 / r^6 and 1 / r^8 terms
  double* vectors;            // [6 pairs] sums of cf' / r d and f' / r d, with d = x_j + T - x_i, i <= j
  double* tensors;            // [12 pairs] sums of cf' / r d d^T and f' / r d d^T (xx yy zz yz xz xy)
  double* w;                  // [N * kPad] reference weights
  double* u;                  // [rows * kPad] weights contracted with the C6 coefficients, a row per species of a system
  double* du;                 // their CN derivatives
  double* dw;                 // [N * kPad] CN derivatives of w, only for tiles
  double* g;                  // [N] dE/dCN
  double* e;                  // [N]
  double* vir;                // [6 N]
  int* bad;                   // host memory: set when a distance is zero or not finite
  const Tile* tiles;
  int parts;                  // warps for each tile
  // sums over the tiles in the units above; those of g, e and vir take the places of the arrays of that name
  unsigned long long* counts;  // [N] coordination numbers
  unsigned long long* grad;    // [3 N] dE/dx
};

__device__ __forceinline__ std::int64_t pair_index(const System& sys, int i, int j) {
  const std::int64_t a = i < j ? i : j, b = i < j ? j : i;
  return sys.pair + b * (b + 1) / 2 + a;
}

// The translations of a pair and the displacement x_j - x_i to add them to.
struct Images {
  double b[3];
  int first, last_cn, last_pair;  // the first one, and how many lie within reach of each cutoff
};

__device__ __forceinline__ Images images_of(const View& v, const System& sys, std::int64_t i, std::int64_t j) {
  Images out;
  double* b = out.b;
  for (int c = 0; c < 3; ++c) {
    b[c] = (v.positions[3 * static_cast<std::int64_t>(v.order[sys.atom + j]) + c] -
            v.positions[3 * static_cast<std::int64_t>(v.order[sys.atom + i]) + c]) * kInvBohr;
  }
  double n[3], e[3];  // whole cells, and fractional coordinates from the centre of the pair's bin
  int number = 0;
  for (int a = 0; a < 3; ++a) {
    const double f = b[0] * sys.inverse[a] + b[1] * sys.inverse[3 + a] + b[2] * sys.inverse[6 + a];
    n[a] = ::rint(f);
    const double g = (f - n[a] + 0.5) * sys.bins[a];
    const int k = min(max(static_cast<int>(g), 0), sys.bins[a] - 1);  // also for coordinates that are not finite
    e[a] = (g - k - 0.5) / sys.bins[a];
    number = number * sys.bins[a] + k;
  }
  double r2 = 0.0;
  for (int c = 0; c < 3; ++c) {
    b[c] -= n[0] * sys.cell[c] + n[1] * sys.cell[3 + c] + n[2] * sys.cell[6 + c];
    const double w = e[0] * sys.cell[c] + e[1] * sys.cell[3 + c] + e[2] * sys.cell[6 + c];
    r2 += w * w;
  }
  const double steps = ::sqrt(r2) * sys.per_length + 1.0;
  const int level = steps < kLevels ? static_cast<int>(steps) : kLevels;
  const Bin& bin = v.bins[sys.bin + number];
  out.first = bin.first;
  out.last_cn = bin.inner[level];
  out.last_pair = bin.outer[level];
  return out;
}

// ---------------------------------------------------------------- the sums over images

template <class Real>
struct Translation {
  Real x, y, z;
};
__device__ __forceinline__ Translation<double> translation(const View& v, int t, double) { return {v.x[t], v.y[t], v.z[t]}; }
__device__ __forceinline__ Translation<float> translation(const View& v, int t, float) {
  const float4 x = v.single[t];
  return {x.x, x.y, x.z};
}

// Call ``image(x, y, z, r2)`` for the displacements within ``cutoff2`` among the first ``count`` of a pair, or for those
// that fall to lane ``lane`` of the ``Lanes`` that share it.
template <class Real, int Lanes = 1, class Image>
__device__ __forceinline__ void for_each_image(const View& v, const Images& at, int count, double cutoff2, bool self,
                                               bool& bad, Image&& image, int lane = 0) {
  const Real bx = static_cast<Real>(at.b[0]), by = static_cast<Real>(at.b[1]), bz = static_cast<Real>(at.b[2]);
  const Real limit = static_cast<Real>(cutoff2);
  for (int t = at.first + lane; t < at.first + count; t += Lanes) {
    const Translation<Real> n = translation(v, t, Real{});
    const Real x = bx + n.x, y = by + n.y, z = bz + n.z;
    const Real r2 = fma(x, x, fma(y, y, z * z));
    if (self && r2 == Real{}) continue;  // an atom is not its own neighbour
    if (!(r2 >= static_cast<Real>(math::kCnExclusionR2))) bad = true;
    if (r2 <= limit) image(x, y, z, r2);
  }
}

template <class Real>
struct Vector {
  Real x{}, y{}, z{};
  __device__ __forceinline__ void add(Real a, Real dx, Real dy, Real dz) {
    x = fma(a, dx, x);
    y = fma(a, dy, y);
    z = fma(a, dz, z);
  }
};
template <class Real>
struct Tensor {  // xx yy zz yz xz xy
  Real v[6]{};
  __device__ __forceinline__ void add(Real a, Real dx, Real dy, Real dz) {
    const Real ax = a * dx, ay = a * dy, az = a * dz;
    v[0] = fma(ax, dx, v[0]);
    v[1] = fma(ay, dy, v[1]);
    v[2] = fma(az, dz, v[2]);
    v[3] = fma(ay, dz, v[3]);
    v[4] = fma(ax, dz, v[4]);
    v[5] = fma(ax, dy, v[5]);
  }
};

// A pair takes ``Lanes`` threads, more where the pairs of a batch are few. ``Real`` is the type of the terms and of each
// thread's sums.
template <class Real, int Lanes, bool Derivatives, bool Virial>
__global__ void image_sums(View v, int first_system, int last_system, std::int64_t pairs) {
  const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int lane = static_cast<int>(thread % Lanes);
  const std::int64_t slot = thread / Lanes;
  const bool within = slot < pairs;  // the last warp may have threads without a pair, which only join its sums
  if (!within && (Lanes == 1 || slot - vc::lane_id() / Lanes >= pairs)) return;
  const std::int64_t p = v.first_pair + (within ? slot : 0);
  while (first_system < last_system) {  // the last system that starts at or before the pair
    const int middle = (first_system + last_system + 1) / 2;
    if (v.systems[middle].pair <= p) first_system = middle;
    else last_system = middle - 1;
  }
  const System& sys = v.systems[first_system];
  const std::int64_t k = p - sys.pair;
  std::int64_t j = static_cast<std::int64_t>((::sqrt(8.0 * static_cast<double>(k) + 1.0) - 1.0) * 0.5);
  if (j * (j + 1) / 2 > k) --j;
  else if ((j + 1) * (j + 2) / 2 <= k) ++j;
  const std::int64_t i = k - j * (j + 1) / 2;
  const int kind = v.species[sys.atom + i] * v.m.n_species + v.species[sys.atom + j];

  const Images at = images_of(v, sys, i, j);
  const Real krc = vc::counting_radius(v.m, kind, Real{}), cn_cutoff2 = static_cast<Real>(v.m.cn_cutoff2);
  const Real disp2_cutoff2 = static_cast<Real>(v.m.disp2_cutoff2);
  const vc::Damping<Real> constants = vc::damping(v.m, kind, Real{});
  Real s{}, f{};
  Vector<Real> grad_s, grad_f;
  Tensor<Real> vir_s, vir_f;
  bool bad = false;
  // (the translations are sorted, and those of the coordination number end first)
  for_each_image<Real, Lanes>(
      v, at, within ? max(at.last_cn, at.last_pair) : 0, max(v.m.cn_cutoff2, v.m.disp2_cutoff2), i == j, bad,
      [&](Real x, Real y, Real z, Real r2) {
        if (r2 <= cn_cutoff2) {
          const Real inv = vc::inverse_root(r2);
          const Real e = vc::exponential(static_cast<Real>(math::kKcn) - krc * inv), cf = vc::reciprocal(Real{1} + e);
          s += cf;
          if constexpr (Derivatives) {
            const Real q = -(cf * cf) * e * krc * (inv * inv * inv);
            grad_s.add(q, x, y, z);
            if constexpr (Virial) vir_s.add(q, x, y, z);
          }
        }
        if (r2 <= disp2_cutoff2) {
          Real h;
          f += vc::rational_pair(constants, r2, h);
          if constexpr (Derivatives) {
            grad_f.add(h, x, y, z);
            if constexpr (Virial) vir_f.add(h, x, y, z);
          }
        }
      },
      lane);
  if (bad) *v.bad = 1;
  const auto put = [&](double* out, Real sum) {
    double value = sum;
    for (int offset = Lanes / 2; offset > 0; offset /= 2) value += __shfl_down_sync(vc::kAllLanes, value, offset);
    if (within && lane == 0) *out = value;
  };
  put(v.s + slot, s);
  put(v.f + slot, f);
  if constexpr (Derivatives) {
    double* out = v.vectors + 6 * slot;
    put(out, grad_s.x);
    put(out + 1, grad_s.y);
    put(out + 2, grad_s.z);
    put(out + 3, grad_f.x);
    put(out + 4, grad_f.y);
    put(out + 5, grad_f.z);
  }
  if constexpr (Virial) {
    double* out = v.tensors + 12 * slot;
    for (int c = 0; c < 6; ++c) {
      put(out + c, vir_s.v[c]);
      put(out + 6 + c, vir_f.v[c]);
    }
  }
}

// ---------------------------------------------------------------- sums over the atoms of a system, a warp per atom

// Coordination number, reference weights and the weights contracted with the C6 coefficients of each species.
template <bool Derivatives, bool Tiles>
__global__ void atom_weights(View v, int first_atom, int atoms) {
  const int slot = vc::global_warp(), lane = vc::lane_id();
  if (slot >= atoms) return;
  const int atom = first_atom + slot;
  const System& sys = v.systems[v.system[atom]];
  const int i = atom - sys.atom;
  double cn = 0.0;
  if constexpr (Tiles) {
    cn = static_cast<double>(v.counts[atom]) * kCountUnit;
  } else {
    for (int j = lane; j < sys.atoms; j += vc::kWarpSize) cn += v.s[pair_index(sys, i, j) - v.first_pair];
    cn = __shfl_sync(vc::kAllLanes, vc::warp_sum(cn), 0);
  }

  const int si = v.species[atom], nref = v.m.nref[si];
  const double* cnref = v.m.cnref + si * kPad;
  double gauss[kPad], slope[kPad], norm = 0.0, dnorm = 0.0;
  for (int a = 0; a < nref; ++a) {
    const double delta = cn - cnref[a];
    gauss[a] = ::exp(-math::kWf * (delta * delta));
    slope[a] = -2.0 * math::kWf * delta * gauss[a];
    norm += gauss[a];
    dnorm += slope[a];
  }
  norm = 1.0 / norm;
  double w[kPad], dw[kPad];
  for (int a = 0; a < nref; ++a) {
    w[a] = gauss[a] * norm;
    dw[a] = slope[a] * norm - gauss[a] * dnorm * (norm * norm);
    if (math::is_exceptional(w[a])) w[a] = ((v.m.maxmask[si] >> a) & 1u) ? 1.0 : 0.0;
    if (math::is_exceptional(dw[a])) dw[a] = 0.0;
  }
  if (lane < kPad) {
    v.w[static_cast<std::int64_t>(atom) * kPad + lane] = lane < nref ? w[lane] : 0.0;
    if constexpr (Tiles && Derivatives) v.dw[static_cast<std::int64_t>(atom) * kPad + lane] = lane < nref ? dw[lane] : 0.0;
  }
  const std::int64_t row = (static_cast<std::int64_t>(sys.u) + static_cast<std::int64_t>(i) * sys.n_species) * kPad;
  for (int k = lane; k < sys.n_species * kPad; k += vc::kWarpSize) {
    const double* block = v.m.c6ref + (si * v.m.n_species + v.list[sys.species + k / kPad]) * vc::kC6Block;
    double value = 0.0, derivative = 0.0;
    for (int a = 0; a < nref; ++a) {
      value += w[a] * block[a * kPad + k % kPad];
      derivative += dw[a] * block[a * kPad + k % kPad];
    }
    v.u[row + k] = value;
    if constexpr (Derivatives) v.du[row + k] = derivative;
  }
}

// U_i^(s_j) . w_j: the C6 coefficient of a pair, or its derivative with the CN of i from ``contracted`` = dU.
__device__ __forceinline__ double c6_of(const View& v, const System& sys, const double* contracted, int i, int j) {
  const int atom = sys.atom + j;
  const double* u = contracted + (static_cast<std::int64_t>(sys.u) + static_cast<std::int64_t>(i) * sys.n_species +
                                  v.local[atom]) * kPad;
  const double* w = v.w + static_cast<std::int64_t>(atom) * kPad;
  double sum = 0.0;
  for (int a = 0; a < v.m.max_nref; ++a) sum += u[a] * w[a];
  return sum;
}

// Energy of each atom and dE/dCN.
template <bool Derivatives>
__global__ void atom_energies(View v, int first_atom, int atoms, double* node_energy) {
  const int slot = vc::global_warp(), lane = vc::lane_id();
  if (slot >= atoms) return;
  const int atom = first_atom + slot;
  const System& sys = v.systems[v.system[atom]];
  const int i = atom - sys.atom;
  double e = 0.0, g = 0.0;
  for (int j = lane; j < sys.atoms; j += vc::kWarpSize) {
    const double f = v.f[pair_index(sys, i, j) - v.first_pair];
    e -= 0.5 * c6_of(v, sys, v.u, i, j) * f;
    if constexpr (Derivatives) g -= c6_of(v, sys, v.du, i, j) * f;
  }
  e = vc::warp_sum(e);
  g = vc::warp_sum(g);
  if (lane != 0) return;
  v.e[atom] = e;
  v.g[atom] = g;
  if (node_energy != nullptr) node_energy[v.order[atom]] += e * kHartree;
}

// Forces, and the virial by atoms: from the pair term at fixed C6 and from the coordination numbers through dE/dCN.
template <bool Virial>
__global__ void atom_forces(View v, int first_atom, int atoms, double* forces) {
  const int slot = vc::global_warp(), lane = vc::lane_id();
  if (slot >= atoms) return;
  const int atom = first_atom + slot;
  const System& sys = v.systems[v.system[atom]];
  const int i = atom - sys.atom;
  double grad[3] = {0.0, 0.0, 0.0}, vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int j = lane; j < sys.atoms; j += vc::kWarpSize) {
    const std::int64_t p = pair_index(sys, i, j) - v.first_pair;
    const double c6 = c6_of(v, sys, v.u, i, j), g = v.g[atom] + v.g[sys.atom + j];
    if (j != i) {
      const double sign = i < j ? 1.0 : -1.0;  // the stored vectors point from the smaller index to the larger
      for (int c = 0; c < 3; ++c) grad[c] += sign * (c6 * v.vectors[6 * p + 3 + c] - g * v.vectors[6 * p + c]);
    }
    if constexpr (Virial) {
      for (int c = 0; c < 6; ++c) vir[c] += 0.5 * (g * v.tensors[12 * p + c] - c6 * v.tensors[12 * p + 6 + c]);
    }
  }
  for (int c = 0; c < 3; ++c) {
    const double total = vc::warp_sum(grad[c]);
    if (lane == 0 && forces != nullptr) forces[3 * static_cast<std::int64_t>(v.order[atom]) + c] += total * kForceScale;
  }
  if constexpr (Virial) {
    for (int c = 0; c < 6; ++c) {
      const double total = vc::warp_sum(vir[c]);
      if (lane == 0) v.vir[6 * static_cast<std::int64_t>(atom) + c] = total;
    }
  }
}

// ---------------------------------------------------------------- systems of many atoms: tiles without stored sums

// Add ``value`` to a sum in units of ``unit``.
__device__ __forceinline__ void add_whole(void* sum, std::int64_t at, double value, double unit) {
  atomicAdd(static_cast<unsigned long long*>(sum) + at, static_cast<unsigned long long>(::llrint(value / unit)));
}
__device__ __forceinline__ double whole_sum(const void* sum, std::int64_t at, double unit) {
  return static_cast<double>(static_cast<const long long*>(sum)[at]) * unit;
}

// What the other atom of a lane's pair gets. The lanes of a warp meet 32 different ones in a step, and the sums move
// along with them.
template <int N>
struct Passed {
  double value[N] = {};
  __device__ __forceinline__ void turn() {
    for (double& x : value) x = __shfl_sync(vc::kAllLanes, x, vc::lane_id() + 1);
  }
};

// Call ``pair(sys, i, j)`` for the pairs of a warp, where a lane keeps its atom ``i`` of the system, and ``turn()`` after
// each step. Afterwards ``finish(atom, atom_j)`` gets the lane's own atom and the one whose sums it holds, or -1.
template <class Pair, class Turn, class Finish>
__device__ __forceinline__ void for_each_pair(const View& v, int item, Pair&& pair, Turn&& turn, Finish&& finish) {
  const Tile tile = v.tiles[item / v.parts];
  const System& sys = v.systems[tile.system];
  const int lane = vc::lane_id(), part = item % v.parts, i = tile.i + lane;
  const bool within = tile.i == tile.j;  // one block: 16 and a half steps around the ring meet each pair once
  const int steps = within ? vc::kWarpSize / 2 + 1 : vc::kWarpSize;
  const int last = steps * (part + 1) / v.parts;
  for (int s = steps * part / v.parts; s < last; ++s) {
    const int j = tile.j + ((lane + s) & (vc::kWarpSize - 1));
    if (i < sys.atoms && j < sys.atoms && !(within && s == vc::kWarpSize / 2 && lane >= vc::kWarpSize / 2)) pair(sys, i, j);
    turn();
  }
  const int j = tile.j + ((lane + last) & (vc::kWarpSize - 1));
  finish(i < sys.atoms ? sys.atom + i : -1, j < sys.atoms ? sys.atom + j : -1);
}

__device__ __forceinline__ int pair_kind(const View& v, const System& sys, int i, int j) {
  return v.species[sys.atom + i] * v.m.n_species + v.species[sys.atom + j];
}

template <class Real>
__global__ void tile_counts(View v, int items) {
  const int item = vc::global_warp();
  if (item >= items) return;
  double own = 0.0;
  Passed<1> other;
  bool bad = false;
  for_each_pair(v, item,
                [&](const System& sys, int i, int j) {
                  const Images at = images_of(v, sys, i, j);
                  const Real krc = vc::counting_radius(v.m, pair_kind(v, sys, i, j), Real{});
                  Real sum{};
                  for_each_image<Real>(v, at, at.last_cn, v.m.cn_cutoff2, i == j, bad, [&](Real, Real, Real, Real r2) {
                    const Real e = vc::exponential(static_cast<Real>(math::kKcn) - krc * vc::inverse_root(r2));
                    sum += vc::reciprocal(Real{1} + e);
                  });
                  own += sum;
                  if (i != j) other.value[0] += sum;
                },
                [&] { other.turn(); },
                [&](int i, int j) {
                  if (i >= 0) add_whole(v.counts, i, own, kCountUnit);
                  if (j >= 0) add_whole(v.counts, j, other.value[0], kCountUnit);
                });
  if (bad) *v.bad = 1;
}

// The C6 coefficient of a pair U_i^(s_j) . w_j and its derivatives with the coordination numbers of i and j. The arrays
// hold zeros up to ``M`` references where an atom has fewer.
template <int M, bool Derivatives>
__device__ __forceinline__ void contract(const View& v, const System& sys, int i, int j, double& c6, double& by_i, double& by_j) {
  const std::int64_t atom = sys.atom + j;
  const std::int64_t row = static_cast<std::int64_t>(sys.u) + static_cast<std::int64_t>(i) * sys.n_species + v.local[atom];
  double u[M], w[M];
  vc::load_references<M>(v.u + row * kPad, u);
  vc::load_references<M>(v.w + atom * kPad, w);
  c6 = u[0] * w[0];
#pragma unroll
  for (int a = 1; a < M; ++a) c6 = fma(u[a], w[a], c6);
  if constexpr (Derivatives) {
    double du[M], dw[M];
    vc::load_references<M>(v.du + row * kPad, du);
    vc::load_references<M>(v.dw + atom * kPad, dw);
    by_i = du[0] * w[0];
    by_j = u[0] * dw[0];
#pragma unroll
    for (int a = 1; a < M; ++a) {
      by_i = fma(du[a], w[a], by_i);
      by_j = fma(u[a], dw[a], by_j);
    }
  }
}

// The six components of a warp's virial go to one atom of its first block.
__device__ __forceinline__ void add_virial(const View& v, int item, vc::Sym6& vir) {
  for (double& x : vir.v) x = vc::warp_sum(x);
  if (vc::lane_id() != 0) return;
  const Tile tile = v.tiles[item / v.parts];
  const System& sys = v.systems[tile.system];
  const std::int64_t atom = sys.atom + tile.i + item % min(sys.atoms - tile.i, vc::kWarpSize);
  for (int c = 0; c < 6; ++c) add_whole(v.vir, 6 * atom + c, vir.v[c], kVirialUnit);
}

// Energy, and at fixed C6 coefficients the gradient and the virial, and dE/dCN.
template <class Real, int M, bool Derivatives, bool Virial>
__global__ void tile_pairs(View v, int items) {
  const int item = vc::global_warp();
  if (item >= items) return;
  double energy = 0.0, by_cn = 0.0;
  math::Vec3 grad{0.0, 0.0, 0.0};
  Passed<Derivatives ? 5 : 1> other;  // energy, dE/dCN and gradient
  vc::Sym6 vir;
  bool bad = false;
  for_each_pair(v, item,
                [&](const System& sys, int i, int j) {
                  const Images at = images_of(v, sys, i, j);
                  const vc::Damping<Real> damping = vc::damping(v.m, pair_kind(v, sys, i, j), Real{});
                  Real f{}, x{}, y{}, z{}, t[6] = {};
                  for_each_image<Real>(v, at, at.last_pair, v.m.disp2_cutoff2, i == j, bad, [&](Real dx, Real dy, Real dz, Real r2) {
                    Real h;
                    f += vc::rational_pair(damping, r2, h);
                    if constexpr (Derivatives) {
                      const Real hx = h * dx, hy = h * dy, hz = h * dz;
                      x += hx;
                      y += hy;
                      z += hz;
                      if constexpr (Virial) {
                        t[0] += hx * dx;
                        t[1] += hy * dy;
                        t[2] += hz * dz;
                        t[3] += hy * dz;
                        t[4] += hx * dz;
                        t[5] += hx * dy;
                      }
                    }
                  });
                  double c6, by_i, by_j;
                  contract<M, Derivatives>(v, sys, i, j, c6, by_i, by_j);
                  const double half = -0.5 * c6 * f;
                  energy += half;
                  if (i != j) other.value[0] += half;
                  if constexpr (Derivatives) {
                    by_cn -= by_i * f;
                    if (i != j) {
                      other.value[1] -= by_j * f;
                      const double a = c6 * x, b = c6 * y, c = c6 * z;
                      grad.x += a;
                      grad.y += b;
                      grad.z += c;
                      other.value[2] -= a;
                      other.value[3] -= b;
                      other.value[4] -= c;
                    }
                    if constexpr (Virial) {
                      const double scale = i == j ? 0.5 * c6 : c6;
                      for (int k = 0; k < 6; ++k) vir.v[k] -= scale * t[k];
                    }
                  }
                },
                [&] { other.turn(); },
                [&](int i, int j) {
                  if (i >= 0) {
                    add_whole(v.e, i, energy, kEnergyUnit);
                    if constexpr (Derivatives) {
                      add_whole(v.g, i, by_cn, kEnergyUnit);
                      add_whole(v.grad, 3 * i, grad.x, kEnergyUnit);
                      add_whole(v.grad, 3 * i + 1, grad.y, kEnergyUnit);
                      add_whole(v.grad, 3 * i + 2, grad.z, kEnergyUnit);
                    }
                  }
                  if (j >= 0) {
                    add_whole(v.e, j, other.value[0], kEnergyUnit);
                    if constexpr (Derivatives) {
                      add_whole(v.g, j, other.value[1], kEnergyUnit);
                      for (int c = 0; c < 3; ++c) add_whole(v.grad, 3 * j + c, other.value[2 + c], kEnergyUnit);
                    }
                  }
                });
  if constexpr (Virial) add_virial(v, item, vir);
}

// The gradient and the virial through the coordination numbers.
template <class Real, bool Virial>
__global__ void tile_count_gradients(View v, int items) {
  const int item = vc::global_warp();
  if (item >= items) return;
  math::Vec3 grad{0.0, 0.0, 0.0};
  Passed<3> other;
  vc::Sym6 vir;
  bool bad = false;
  for_each_pair(v, item,
                [&](const System& sys, int i, int j) {
                  if (!Virial && i == j) return;
                  const Images at = images_of(v, sys, i, j);
                  const Real krc = vc::counting_radius(v.m, pair_kind(v, sys, i, j), Real{});
                  Real x{}, y{}, z{}, t[6] = {};
                  for_each_image<Real>(v, at, at.last_cn, v.m.cn_cutoff2, i == j, bad, [&](Real dx, Real dy, Real dz, Real r2) {
                    const Real back = vc::inverse_root(r2), slope = krc * back;
                    const Real e = vc::exponential(static_cast<Real>(math::kKcn) - slope), count = vc::reciprocal(Real{1} + e);
                    const Real q = -(count * count) * e * slope * (back * back);
                    const Real qx = q * dx, qy = q * dy, qz = q * dz;
                    x += qx;
                    y += qy;
                    z += qz;
                    if constexpr (Virial) {
                      t[0] += qx * dx;
                      t[1] += qy * dy;
                      t[2] += qz * dz;
                      t[3] += qy * dz;
                      t[4] += qx * dz;
                      t[5] += qx * dy;
                    }
                  });
                  const double g = whole_sum(v.g, sys.atom + i, kEnergyUnit) + whole_sum(v.g, sys.atom + j, kEnergyUnit);
                  if (i != j) {
                    const double a = g * x, b = g * y, c = g * z;
                    grad.x -= a;
                    grad.y -= b;
                    grad.z -= c;
                    other.value[0] += a;
                    other.value[1] += b;
                    other.value[2] += c;
                  }
                  if constexpr (Virial) {
                    const double scale = i == j ? 0.5 * g : g;
                    for (int k = 0; k < 6; ++k) vir.v[k] += scale * t[k];
                  }
                },
                [&] { other.turn(); },
                [&](int i, int j) {
                  if (i >= 0) {
                    add_whole(v.grad, 3 * i, grad.x, kEnergyUnit);
                    add_whole(v.grad, 3 * i + 1, grad.y, kEnergyUnit);
                    add_whole(v.grad, 3 * i + 2, grad.z, kEnergyUnit);
                  }
                  if (j >= 0) {
                    for (int c = 0; c < 3; ++c) add_whole(v.grad, 3 * j + c, other.value[c], kEnergyUnit);
                  }
                });
  if constexpr (Virial) add_virial(v, item, vir);
}

// The results of each atom, with the energies and virials in double precision for system_sums.
__global__ void tile_results(View v, int atoms, double* forces, bool virial, double* node_energy) {
  const int atom = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (atom >= atoms) return;
  const std::int64_t out = v.order[atom];
  v.e[atom] = whole_sum(v.e, atom, kEnergyUnit);
  if (node_energy != nullptr) node_energy[out] += v.e[atom] * kHartree;
  if (forces != nullptr) {
    for (int c = 0; c < 3; ++c) {
      forces[3 * out + c] += whole_sum(v.grad, 3 * static_cast<std::int64_t>(atom) + c, kEnergyUnit) * kForceScale;
    }
  }
  if (virial) {
    for (std::int64_t k = 6 * static_cast<std::int64_t>(atom); k < 6 * static_cast<std::int64_t>(atom) + 6; ++k) {
      v.vir[k] = whole_sum(v.vir, k, kVirialUnit);
    }
  }
}

// Energy and virial of each system from those of its atoms, a block per system.
__global__ void system_sums(View v, int first_system, double* energy, double* virial) {
  __shared__ double part[vc::kWarpsPerBlock][7];
  const int s = first_system + static_cast<int>(blockIdx.x), thread = static_cast<int>(threadIdx.x);
  const System& sys = v.systems[s];
  const int columns = virial != nullptr ? 7 : 1;
  double sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int k = thread; k < sys.atoms; k += vc::kWarpBlock) {
    sum[0] += v.e[sys.atom + k];
    for (int c = 1; c < columns; ++c) sum[c] += v.vir[6 * static_cast<std::int64_t>(sys.atom + k) + c - 1];
  }
  for (int c = 0; c < columns; ++c) {
    const double total = vc::warp_sum(sum[c]);
    if (vc::lane_id() == 0) part[thread / vc::kWarpSize][c] = total;
  }
  __syncthreads();
  if (thread != 0) return;
  for (int c = 0; c < columns; ++c) sum[c] = ((part[0][c] + part[1][c]) + (part[2][c] + part[3][c])) * kHartree;
  energy[s] += sum[0];
  if (virial == nullptr) return;
  double* out = virial + 9 * static_cast<std::int64_t>(s);
  out[0] += sum[1];
  out[4] += sum[2];
  out[8] += sum[3];
  out[5] += sum[4];
  out[7] += sum[4];
  out[2] += sum[5];
  out[6] += sum[5];
  out[1] += sum[6];
  out[3] += sum[6];
}

// The translations of the systems' cells from their integer coordinates.
__global__ void place_images(int images, const int4* shifts, const System* systems, double* x, double* y, double* z,
                             float4* single) {
  const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= images) return;
  const int4 n = shifts[t];
  const double* h = systems[n.w].cell;
  x[t] = n.x * h[0] + n.y * h[3] + n.z * h[6];
  y[t] = n.x * h[1] + n.y * h[4] + n.z * h[7];
  z[t] = n.x * h[2] + n.y * h[5] + n.z * h[8];
  single[t] = make_float4(static_cast<float>(x[t]), static_cast<float>(y[t]), static_cast<float>(z[t]), 0.0f);
}

// ---------------------------------------------------------------- host side

// Device memory of the batch: it grows and keeps nothing when it does. cudaFree waits for work that still uses it.
template <class T>
class Memory {
 public:
  Memory() = default;
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  ~Memory() { cudaFree(data_); }
  T* resize(std::size_t count) {
    if (count > capacity_) {
      cudaFree(data_);
      data_ = nullptr;
      capacity_ = 0;
      const std::size_t bytes = vanderfast::checked_mul(count, sizeof(T), "dispersion batch");
      VF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), bytes));
      capacity_ = count;
    }
    return data_;
  }
  void upload(const std::vector<T>& host, cudaStream_t stream) {
    resize(host.size());
    if (!host.empty()) {
      VF_CUDA_CHECK(cudaMemcpyAsync(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  }
  T* data() const noexcept { return data_; }
  std::size_t bytes() const noexcept { return capacity_ * sizeof(T); }

 private:
  T* data_ = nullptr;
  std::size_t capacity_ = 0;
};

vanderfast::D3Parameters d3_parameters(const std::map<std::string, double>& parameters) {
  vanderfast::D3Parameters d3;
  vanderfast::D4Parameters d4;
  assign_parameters(false, parameters, d3, d4);
  return d3;
}

unsigned blocks_for(std::int64_t threads, int block) { return static_cast<unsigned>((threads + block - 1) / block); }

std::int64_t tile_atoms() {
  unsigned long long least = 0;
  return vanderfast::env::count("TM_D3_TILES", least) ? static_cast<std::int64_t>(least) : kTileAtoms;
}

// Warps that share each tile: enough to fill the GPU, but each has sums of its own to add to the atoms'.
int warps_per_tile(std::int64_t tiles) { return tiles < 1400 ? 8 : tiles < 6000 ? 4 : 2; }

}  // namespace

struct DispersionBatch::Impl {
  struct Chunk {
    int system, systems, atom, atoms;
    std::int64_t pair, pairs;
  };

  Impl(const std::vector<std::int32_t>& numbers, const std::vector<std::int32_t>& system_of, std::int64_t S,
       const std::map<std::string, double>& values, int device, bool single)
      : device_index(device), n(static_cast<std::int64_t>(numbers.size())), parameters(d3_parameters(values)),
        single_pairs(single), systems(static_cast<std::size_t>(S)), tables(static_cast<std::size_t>(S)) {
    if (!supports(values)) throw std::invalid_argument("a dispersion batch takes D3 with rational damping and no ATM");
    if (system_of.size() != numbers.size()) throw std::invalid_argument("one system index is required per atom");
    std::vector<int> count(static_cast<std::size_t>(S), 0);
    for (const std::int32_t s : system_of) {
      if (s < 0 || s >= S) throw std::invalid_argument("dispersion system index out of range");
      ++count[static_cast<std::size_t>(s)];
    }
    std::vector<int> unique(numbers.begin(), numbers.end());
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    std::vector<int> next(systems.size()), order(numbers.size()), sorted(numbers.size());
    std::vector<int> species(numbers.size()), local(numbers.size()), list;
    int atom = 0;
    for (std::size_t s = 0; s < systems.size(); ++s) {
      systems[s].atom = next[s] = atom;
      systems[s].atoms = count[s];
      systems[s].pair = pairs;
      largest = std::max<std::int64_t>(largest, count[s]);
      smallest = std::min<std::int64_t>(s == 0 ? count[s] : smallest, count[s]);
      atom += count[s];
      pairs += static_cast<std::int64_t>(count[s]) * (count[s] + 1) / 2;
    }
    for (std::size_t i = 0; i < numbers.size(); ++i) {
      const auto s = static_cast<std::size_t>(system_of[i]);
      const auto k = static_cast<std::size_t>(next[s]++);
      order[k] = static_cast<int>(i);
      sorted[k] = static_cast<int>(s);
      species[k] = static_cast<int>(std::lower_bound(unique.begin(), unique.end(), numbers[i]) - unique.begin());
    }
    std::int64_t rows = 0;
    std::vector<int> found(unique.size());
    for (System& sys : systems) {
      sys.species = static_cast<int>(list.size());
      std::fill(found.begin(), found.end(), -1);
      for (int k = sys.atom; k < sys.atom + sys.atoms; ++k) {
        int& t = found[static_cast<std::size_t>(species[static_cast<std::size_t>(k)])];
        if (t < 0) {
          t = static_cast<int>(list.size()) - sys.species;
          list.push_back(species[static_cast<std::size_t>(k)]);
        }
        local[static_cast<std::size_t>(k)] = t;
      }
      sys.n_species = static_cast<int>(list.size()) - sys.species;
      sys.u = static_cast<int>(rows);
      rows += static_cast<std::int64_t>(sys.atoms) * sys.n_species;
    }
    if (rows > std::numeric_limits<int>::max()) throw std::invalid_argument("dispersion batch is too large");
    std::vector<Tile> blocks;
    if (n != 0 && smallest >= tile_atoms()) {
      for (std::size_t s = 0; s < systems.size(); ++s)
        for (int i = 0; i < systems[s].atoms; i += vc::kWarpSize)
          for (int j = i; j < systems[s].atoms; j += vc::kWarpSize) blocks.push_back({static_cast<int>(s), i, j});
      tiles = static_cast<std::int64_t>(blocks.size());
    }
    for (std::size_t s = 0; s < systems.size(); ++s) {  // systems whose sums are stored together
      const System& sys = systems[s];
      const std::int64_t own = static_cast<std::int64_t>(sys.atoms) * (sys.atoms + 1) / 2;
      if (chunks.empty() || chunks.back().pairs + own > kChunkPairs) {
        chunks.push_back({static_cast<int>(s), 0, sys.atom, 0, sys.pair, 0});
      }
      chunks.back().systems += 1;
      chunks.back().atoms += sys.atoms;
      chunks.back().pairs += own;
      stored = std::max(stored, chunks.back().pairs);
    }

    vc::DeviceGuard guard(device);
    try {
      stream = vc::Stream::create();
      pool = vc::MemoryPool::create(device);
      if (unique.empty()) unique.push_back(1);
      model = vc::DeviceModel(*vanderfast::ReferenceData::embedded(), unique, parameters, pool.get(), stream.get(),
                              &counters);
      d_order.upload(order, stream.get());
      d_system.upload(sorted, stream.get());
      d_species.upload(species, stream.get());
      d_local.upload(local, stream.get());
      d_list.upload(list, stream.get());
      d_tiles.upload(blocks, stream.get());
      d_systems.resize(systems.size());
      atomic.resize(static_cast<std::size_t>((tiles != 0 ? 12 : 8) * n));
      weights.resize(static_cast<std::size_t>(((tiles != 0 ? 2 : 1) * n + 2 * rows) * kPad));
      VF_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&bad), sizeof(int)));
      *bad = 0;
      VF_CUDA_CHECK(cudaEventCreateWithFlags(&completed, cudaEventDisableTiming));
      stream.synchronize();
    } catch (...) {
      release();
      throw;
    }
    contracted_rows = rows;
  }


  ~Impl() {
    int previous = device_index;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    cudaSetDevice(device_index);
    release();
    if (restore) cudaSetDevice(previous);
  }

  void release() noexcept {
    if (completed != nullptr && submitted) cudaEventSynchronize(completed);
    if (completed != nullptr) cudaEventDestroy(completed);
    if (bad != nullptr) cudaFreeHost(bad);
    completed = nullptr;
    bad = nullptr;
  }

  std::unique_lock<std::mutex> acquire() const {
    std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("dispersion batch is already in use");
    return lock;
  }

  void raise() {
    if (*static_cast<volatile int*>(bad) == 0) return;
    *bad = 0;
    vanderfast::fail(vanderfast::ErrorCode::CoincidentSites,
                     "D3 dispersion: two distinct lattice sites are closer than 1e-6 bohr, or a position is not finite");
  }

  bool set_cells(const double* cells_A, const bool* pbc) {
    if (largest > max_atoms(smallest)) return false;
    const std::size_t S = systems.size();
    if (ready && std::equal(cells.begin(), cells.end(), cells_A) && std::equal(flags.begin(), flags.end(), pbc)) {
      return true;
    }
    ready = false;
    cells.assign(cells_A, cells_A + 9 * S);
    flags.assign(pbc, pbc + 3 * S);
    // A system with the cell of the one before it (replicas, the beads of a path integral) shares its table.
    std::vector<std::size_t> owner(S);
    std::vector<long long> versions(S, 0);
    double work = 0.0;
    std::size_t images = 0;
    for (std::size_t s = 0; s < S; ++s) {
      const double* cell = cells.data() + 9 * s;
      if (s != 0 && std::equal(cell, cell + 9, cell - 9) &&
          std::equal(flags.begin() + 3 * s, flags.begin() + 3 * s + 3, flags.begin() + 3 * s - 3)) {
        owner[s] = owner[s - 1];
      } else {
        owner[s] = s;
        const std::array<bool, 3> axes{flags[3 * s] != 0, flags[3 * s + 1] != 0, flags[3 * s + 2] != 0};
        const auto lattice = vanderfast::make_lattice(dispersion_detail::geometry(0, false, cell, axes.data()));
        // The lists of many bins pay when there are many pairs to use them.
        const auto pairs = static_cast<std::int64_t>(systems[s].atoms) * (systems[s].atoms + 1) / 2;
        const int most = static_cast<int>(std::clamp<std::int64_t>(pairs / 64, 1, ImageTable::kMaxBins));
        if (!tables[s].update(lattice, parameters.cutoffs.cn, parameters.cutoffs.disp2, most)) return false;
        images += tables[s].entries().size();
      }
      const ImageTable& table = tables[owner[s]];
      versions[s] = table.version();
      System& sys = systems[s];
      std::copy(table.basis().begin(), table.basis().end(), sys.cell);
      std::copy(table.inverse().begin(), table.inverse().end(), sys.inverse);
      std::copy(table.bins().begin(), table.bins().end(), sys.bins);
      sys.per_length = table.levels_per_length();
      work += 0.5 * static_cast<double>(sys.atoms) * (sys.atoms + 1) * table.mean_images();
    }
    if (images > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2) return false;
    collect = collect || owner != owners || versions != collected;
    if (collect) {
      owners = std::move(owner);
      collected = std::move(versions);
      shifts.clear();
      bins.clear();
      for (std::size_t s = 0; s < S; ++s) {
        if (owners[s] != s) {
          systems[s].bin = systems[s - 1].bin;
          continue;
        }
        const ImageTable& table = tables[s];
        const int first = static_cast<int>(shifts.size());
        systems[s].bin = static_cast<int>(bins.size());
        for (const std::int32_t entry : table.entries()) {  // the padding of a list is never read
          const int* shift = table.shifts().data() + 3 * std::max(entry, 0);
          shifts.push_back({shift[0], shift[1], shift[2], static_cast<int>(s)});
        }
        for (std::size_t k = 0; k < table.bin_count(); ++k) {
          const ImageTable::Bin& from = table.bin(k);
          Bin& to = bins.emplace_back();
          to.first = first + static_cast<int>(from.first);
          std::copy(from.inner.begin(), from.inner.end(), to.inner);
          std::copy(from.outer.begin(), from.outer.end(), to.outer);
        }
      }
    }
    mean_images = pairs == 0 ? 0.0 : work / static_cast<double>(pairs);
    moved = true;
    ready = true;
    return true;
  }

  template <class Real, int Lanes>
  void sum_images(const View& v, const Chunk& c, bool derivatives, bool virial, cudaStream_t caller) {
    const unsigned blocks = blocks_for(c.pairs * Lanes, vc::kWarpBlock);
    const int last = c.system + c.systems - 1;
    if (virial) image_sums<Real, Lanes, true, true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
    else if (derivatives) image_sums<Real, Lanes, true, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
    else image_sums<Real, Lanes, false, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
    VF_LAUNCH_CHECK(caller);
  }

  template <class Real>
  void sum_images(const View& v, const Chunk& c, bool derivatives, bool virial, cudaStream_t caller) {
    // Few pairs with many images take many threads each. Two threads beat one until single precision fills the GPU.
    const double fitting = kLaneImages * mean_images / static_cast<double>(c.pairs);
    int lanes = sizeof(Real) == 8 || c.pairs < kSingleLanePairs ? 2 : 1;
    while (lanes < vc::kWarpSize && 2 * lanes <= fitting) lanes *= 2;
    switch (lanes) {
      case 1: return sum_images<Real, 1>(v, c, derivatives, virial, caller);
      case 2: return sum_images<Real, 2>(v, c, derivatives, virial, caller);
      case 4: return sum_images<Real, 4>(v, c, derivatives, virial, caller);
      case 8: return sum_images<Real, 8>(v, c, derivatives, virial, caller);
      case 16: return sum_images<Real, 16>(v, c, derivatives, virial, caller);
      default: return sum_images<Real, 32>(v, c, derivatives, virial, caller);
    }
  }

  template <class Real>
  void sum_tiles(const View& v, double* energy, double* forces, double* virial, double* node_energy, cudaStream_t caller) {
    const int items = static_cast<int>(tiles * v.parts), atoms = static_cast<int>(n);
    const auto blocks = static_cast<unsigned>(vc::warp_grid(items)), by_atom = static_cast<unsigned>(vc::warp_grid(atoms));
    constexpr int block = vc::kWarpBlock;
    VF_CUDA_CHECK(cudaMemsetAsync(atomic.data(), 0, static_cast<std::size_t>(12 * n) * sizeof(double), caller));
    tile_counts<Real><<<blocks, block, 0, caller>>>(v, items);
    if (forces != nullptr || virial != nullptr) {
      atom_weights<true, true><<<by_atom, block, 0, caller>>>(v, 0, atoms);
    } else {
      atom_weights<false, true><<<by_atom, block, 0, caller>>>(v, 0, atoms);
    }
    const auto sum_pairs = [&](auto references) {
      constexpr int M = decltype(references)::value;
      if (virial != nullptr) {
        tile_pairs<Real, M, true, true><<<blocks, block, 0, caller>>>(v, items);
      } else if (forces != nullptr) {
        tile_pairs<Real, M, true, false><<<blocks, block, 0, caller>>>(v, items);
      } else {
        tile_pairs<Real, M, false, false><<<blocks, block, 0, caller>>>(v, items);
      }
    };
    if (v.m.max_nref <= 3) sum_pairs(std::integral_constant<int, 3>{});
    else if (v.m.max_nref <= 5) sum_pairs(std::integral_constant<int, 5>{});
    else sum_pairs(std::integral_constant<int, 7>{});
    if (virial != nullptr) {
      tile_count_gradients<Real, true><<<blocks, block, 0, caller>>>(v, items);
    } else if (forces != nullptr) {
      tile_count_gradients<Real, false><<<blocks, block, 0, caller>>>(v, items);
    }
    tile_results<<<blocks_for(n, block), block, 0, caller>>>(v, atoms, forces, virial != nullptr, node_energy);
    system_sums<<<static_cast<unsigned>(systems.size()), block, 0, caller>>>(v, 0, energy, virial);
    VF_LAUNCH_CHECK(caller);
  }

  void compute(const double* positions, double* energy, double* forces, double* virial, double* node_energy,
               cudaStream_t caller) {
    if (!ready) throw std::logic_error("a dispersion batch needs cells before it computes");
    raise();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    VF_CUDA_CHECK(cudaStreamIsCapturing(caller, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      throw std::runtime_error("dispersion evaluation cannot run during CUDA stream capture");
    }
    evaluations += 1;
    if (n == 0) return;
    if (submitted) VF_CUDA_CHECK(cudaStreamWaitEvent(caller, completed, 0));
    const bool derivatives = forces != nullptr || virial != nullptr;
    const std::size_t width = 2 + (derivatives ? 6 : 0) + (virial != nullptr ? 12 : 0);
    double* sums = pair_sums.resize(tiles != 0 ? 0 : width * static_cast<std::size_t>(stored));
    if (moved) {
      d_systems.upload(systems, caller);
      const std::size_t images = shifts.size();
      if (collect) {
        d_shifts.upload(shifts, caller);
        d_bins.upload(bins, caller);
        translations.resize(3 * images);
        single_translations.resize(images);
        rebuilds += 1;
      }
      double* x = translations.data();
      place_images<<<blocks_for(static_cast<std::int64_t>(images), vc::kWarpBlock), vc::kWarpBlock, 0, caller>>>(
          static_cast<int>(images), d_shifts.data(), d_systems.data(), x, x + images, x + 2 * images,
          single_translations.data());
      VF_LAUNCH_CHECK(caller);
      moved = collect = false;
    }

    View v{};
    v.systems = d_systems.data();
    v.system = d_system.data();
    v.order = d_order.data();
    v.species = d_species.data();
    v.local = d_local.data();
    v.list = d_list.data();
    v.positions = positions;
    v.x = translations.data();
    v.y = v.x + shifts.size();
    v.z = v.y + shifts.size();
    v.single = single_translations.data();
    v.bins = d_bins.data();
    v.m = model.view(parameters);
    v.s = sums;
    v.f = v.s + stored;
    v.vectors = v.f + stored;
    v.tensors = v.vectors + 6 * stored;
    v.w = weights.data();
    v.u = v.w + n * kPad;
    v.du = v.u + contracted_rows * kPad;
    v.g = atomic.data();
    v.e = v.g + n;
    v.vir = v.e + n;
    v.bad = bad;
    unsigned long long single = single_pairs;
    vanderfast::env::count("TM_D3_FP32", single, "0 or 1");
    if (tiles != 0) {
      v.dw = v.du + contracted_rows * kPad;
      v.tiles = d_tiles.data();
      v.parts = warps_per_tile(tiles);
      v.counts = reinterpret_cast<unsigned long long*>(v.vir + 6 * n);
      v.grad = v.counts + n;
      if (single != 0) sum_tiles<float>(v, energy, forces, virial, node_energy, caller);
      else sum_tiles<double>(v, energy, forces, virial, node_energy, caller);
    }
    for (const Chunk& c : chunks) {
      if (tiles != 0) break;
      if (c.atoms == 0) continue;
      v.first_pair = c.pair;
      if (single != 0) sum_images<float>(v, c, derivatives, virial != nullptr, caller);
      else sum_images<double>(v, c, derivatives, virial != nullptr, caller);
      const auto blocks = static_cast<unsigned>(vc::warp_grid(c.atoms));
      if (derivatives) {
        atom_weights<true, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms);
        atom_energies<true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, node_energy);
        if (virial != nullptr) atom_forces<true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, forces);
        else atom_forces<false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, forces);
      } else {
        atom_weights<false, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms);
        atom_energies<false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, node_energy);
      }
      system_sums<<<static_cast<unsigned>(c.systems), vc::kWarpBlock, 0, caller>>>(v, c.system, energy, virial);
      VF_LAUNCH_CHECK(caller);
    }
    VF_CUDA_CHECK(cudaEventRecord(completed, caller));
    submitted = true;
  }

  const int device_index;
  const std::int64_t n;
  const vanderfast::D3Parameters parameters;
  const bool single_pairs;
  std::int64_t pairs = 0, stored = 0, smallest = 0, largest = 0, contracted_rows = 0;
  std::vector<Chunk> chunks;
  std::vector<System> systems;
  std::vector<ImageTable> tables;       // of the systems that own one
  std::vector<std::size_t> owners;      // the system whose table each one reads
  std::vector<long long> collected;     // versions of the tables in shifts and bins
  std::vector<double> cells;
  std::vector<char> flags;
  std::vector<int4> shifts;             // integer translations and the system that owns them
  std::vector<Bin> bins;
  std::int64_t tiles = 0;  // 0: the sums of the pairs are stored
  double mean_images = 0.0;  // of a pair
  bool ready = false, moved = false, collect = false;  // cells set; not yet on the device; with other translations

  mutable std::mutex mutex;
  vc::AllocationCounters counters;
  vc::Stream stream;
  vc::MemoryPool pool;
  vc::DeviceModel model;
  Memory<int> d_order, d_system, d_species, d_local, d_list;
  Memory<System> d_systems;
  Memory<Tile> d_tiles;
  Memory<Bin> d_bins;
  Memory<int4> d_shifts;
  Memory<float4> single_translations;
  Memory<double> translations, pair_sums, weights, atomic;
  int* bad = nullptr;
  cudaEvent_t completed = nullptr;
  bool submitted = false;
  std::int64_t evaluations = 0, rebuilds = 0;
};

DispersionBatch::DispersionBatch(const std::vector<std::int32_t>& numbers, const std::vector<std::int32_t>& system,
                                 std::int64_t n_systems, const std::map<std::string, double>& parameters, int device,
                                 bool single_pairs)
    : impl_(std::make_unique<Impl>(numbers, system, n_systems, parameters, device, single_pairs)) {}

DispersionBatch::~DispersionBatch() = default;

std::int64_t DispersionBatch::max_atoms(std::int64_t smallest) {
  return smallest >= tile_atoms() ? kMaxTileAtoms : kMaxAtoms;
}

bool DispersionBatch::supports(const std::map<std::string, double>& parameters) {
  const auto d3 = d3_parameters(parameters);
  return d3.damping == vanderfast::D3Parameters::kRational && d3.pair_active() && !d3.atm_active();
}

bool DispersionBatch::set_cells(const double* cells_A, const bool* pbc) {
  auto lock = impl_->acquire();
  return impl_->set_cells(cells_A, pbc);
}

void DispersionBatch::compute_ptr(std::uintptr_t positions_A, std::uintptr_t energy_eV, std::uintptr_t forces_eVA,
                                  std::uintptr_t virial_eV, std::uintptr_t node_energy_eV, std::uintptr_t stream) {
  auto lock = impl_->acquire();
  if (energy_eV == 0 || (impl_->n != 0 && positions_A == 0)) {
    throw std::invalid_argument("dispersion requires energy and positions buffers");
  }
  vc::DeviceGuard guard(impl_->device_index);
  const auto pointer = [](std::uintptr_t p) { return reinterpret_cast<double*>(p); };
  impl_->compute(pointer(positions_A), pointer(energy_eV), pointer(forces_eVA), pointer(virial_eV),
                 pointer(node_energy_eV), reinterpret_cast<cudaStream_t>(stream));
}

void DispersionBatch::check() {
  auto lock = impl_->acquire();
  vc::DeviceGuard guard(impl_->device_index);
  if (impl_->submitted) VF_CUDA_CHECK(cudaEventSynchronize(impl_->completed));
  impl_->raise();
}

std::map<std::string, std::int64_t> DispersionBatch::stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const Impl& b = *impl_;
  const std::size_t bytes = b.d_order.bytes() + b.d_system.bytes() + b.d_species.bytes() + b.d_local.bytes() +
                            b.d_list.bytes() + b.d_tiles.bytes() + b.d_bins.bytes() + b.d_systems.bytes() + b.d_shifts.bytes() +
                            b.translations.bytes() + b.single_translations.bytes() + b.pair_sums.bytes() + b.weights.bytes() + b.atomic.bytes() +
                            b.counters.device_bytes;
  return {{"evaluations", b.evaluations}, {"rebuilds", b.rebuilds}, {"systems", static_cast<std::int64_t>(b.systems.size())},
          {"device_bytes", static_cast<std::int64_t>(bytes)}, {"images", static_cast<std::int64_t>(b.shifts.size())},
          {"capacity_edges", 0}};
}

std::int64_t DispersionBatch::size() const noexcept { return impl_->n; }
std::int64_t DispersionBatch::systems() const noexcept { return static_cast<std::int64_t>(impl_->systems.size()); }
int DispersionBatch::device() const noexcept { return impl_->device_index; }

}  // namespace turbomace

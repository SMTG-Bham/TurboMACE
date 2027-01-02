// D3 with rational damping for every system of a batch, as sums over atom pairs and lattice translations.
//
// The C6 coefficient of an atom pair is the same for all its periodic images, so the geometry enters only through a few
// sums over the images of each pair (src/host/host_image_sums.hpp, which the host evaluates the same way). One kernel
// forms them for every pair i <= j of every system; the coordination numbers, C6 coefficients and derivatives are then
// sums over the atoms of a system. Compared with a DispersionContext per system there are five launches per call instead
// of a dozen per system, no neighbour list and no wait for the host: the translations depend on the cells alone.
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
#include "src/core/image_table.hpp"
#include "src/core/lattice.hpp"
#include "src/cuda/cuda_check.cuh"
#include "src/cuda/device_model.cuh"
#include "src/cuda/device_util.cuh"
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
constexpr std::int64_t kChunkPairs = 2200000;  // pairs whose sums are stored at a time (up to 160 bytes each)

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
  double* g;                  // [N] dE/dCN
  double* e;                  // [N]
  double* vir;                // [6 N]
  int* bad;                   // host memory: set when a distance is zero or not finite
};

__device__ __forceinline__ std::int64_t pair_index(const System& sys, int i, int j) {
  const std::int64_t a = i < j ? i : j, b = i < j ? j : i;
  return sys.pair + b * (b + 1) / 2 + a;
}

// ---------------------------------------------------------------- the sums over images

// A pair takes ``Lanes`` threads: one, or a warp when each pair has many images.
template <int Lanes, bool Derivatives, bool Virial>
__global__ void image_sums(View v, int first_system, int last_system, std::int64_t pairs) {
  const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int lane = static_cast<int>(thread % Lanes);
  const std::int64_t slot = thread / Lanes;
  if (slot >= pairs) return;
  const std::int64_t p = v.first_pair + slot;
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
  const vc::PairConst& pc = v.m.pair[v.species[sys.atom + i] * v.m.n_species + v.species[sys.atom + j]];

  double b[3];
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
  const int last_cn = bin.inner[level], last_pair = bin.outer[level];
  const int last = last_cn > last_pair ? last_cn : last_pair;

  const double krc = math::kKcn * pc.rc_cn, s8 = v.m.s8 * pc.kappa;
  double s = 0.0, f = 0.0;
  math::Vec3 grad_s{0.0, 0.0, 0.0}, grad_f{0.0, 0.0, 0.0};
  vc::Sym6 vir_s, vir_f;
  bool bad = false;
  for (int t = lane; t < last; t += Lanes) {
    const math::Vec3 d{b[0] + v.x[bin.first + t], b[1] + v.y[bin.first + t], b[2] + v.z[bin.first + t]};
    const double r2 = d.x * d.x + d.y * d.y + d.z * d.z;
    if (i == j && r2 == 0.0) continue;  // an atom is not its own neighbour
    if (!(r2 >= math::kCnExclusionR2)) bad = true;
    if (t < last_cn && r2 <= v.m.cn_cutoff2) {
      const double inv = ::rsqrt(r2);
      const double e = ::exp(math::kKcn - krc * inv), cf = 1.0 / (1.0 + e);
      s += cf;
      if constexpr (Derivatives) {
        const double q = -(cf * cf) * e * krc * (inv * inv * inv);
        const math::Vec3 qd{q * d.x, q * d.y, q * d.z};
        grad_s.x += qd.x;
        grad_s.y += qd.y;
        grad_s.z += qd.z;
        if constexpr (Virial) vir_s.add_outer(qd, d);
      }
    }
    if (t < last_pair && r2 <= v.m.disp2_cutoff2) {
      const double r4 = r2 * r2;
      const double d6 = r4 * r2 + pc.r0_6, d8 = r4 * r4 + pc.r0_8;
      const double q = 1.0 / (d6 * d8);  // both reciprocals from one division
      const double t6 = d8 * q, t8 = d6 * q;
      f += v.m.s6 * t6 + s8 * t8;
      if constexpr (Derivatives) {
        const double h = -r4 * (6.0 * v.m.s6 * (t6 * t6) + 8.0 * s8 * r2 * (t8 * t8));
        const math::Vec3 hd{h * d.x, h * d.y, h * d.z};
        grad_f.x += hd.x;
        grad_f.y += hd.y;
        grad_f.z += hd.z;
        if constexpr (Virial) vir_f.add_outer(hd, d);
      }
    }
  }
  if (bad) *v.bad = 1;
  const auto put = [&](double* out, double value) {
    if constexpr (Lanes > 1) value = vc::warp_sum(value);
    if (lane == 0) *out = value;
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
template <bool Derivatives>
__global__ void atom_weights(View v, int first_atom, int atoms) {
  const int slot = vc::global_warp(), lane = vc::lane_id();
  if (slot >= atoms) return;
  const int atom = first_atom + slot;
  const System& sys = v.systems[v.system[atom]];
  const int i = atom - sys.atom;
  double cn = 0.0;
  for (int j = lane; j < sys.atoms; j += vc::kWarpSize) cn += v.s[pair_index(sys, i, j) - v.first_pair];
  cn = __shfl_sync(vc::kAllLanes, vc::warp_sum(cn), 0);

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
  if (lane < kPad) v.w[static_cast<std::int64_t>(atom) * kPad + lane] = lane < nref ? w[lane] : 0.0;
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
__global__ void place_images(int images, const int4* shifts, const System* systems, double* x, double* y, double* z) {
  const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= images) return;
  const int4 n = shifts[t];
  const double* h = systems[n.w].cell;
  x[t] = n.x * h[0] + n.y * h[3] + n.z * h[6];
  y[t] = n.x * h[1] + n.y * h[4] + n.z * h[7];
  z[t] = n.x * h[2] + n.y * h[5] + n.z * h[8];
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

}  // namespace

struct DispersionBatch::Impl {
  struct Chunk {
    int system, systems, atom, atoms;
    std::int64_t pair, pairs;
  };

  Impl(const std::vector<std::int32_t>& numbers, const std::vector<std::int32_t>& system_of, std::int64_t S,
       const std::map<std::string, double>& values, int device)
      : device_index(device), n(static_cast<std::int64_t>(numbers.size())), parameters(d3_parameters(values)),
        systems(static_cast<std::size_t>(S)), tables(static_cast<std::size_t>(S)) {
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
      d_systems.resize(systems.size());
      atomic.resize(static_cast<std::size_t>(8 * n));
      weights.resize(static_cast<std::size_t>((n + 2 * rows) * kPad));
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
    if (largest > kMaxAtoms) return false;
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
    // Threads for one pair: a warp where the pairs are few and have many images each.
    lanes = work > 128.0 * static_cast<double>(pairs) ? vc::kWarpSize : 1;
    moved = true;
    ready = true;
    return true;
  }

  template <int Lanes>
  void sum_images(const View& v, const Chunk& c, bool derivatives, bool virial, cudaStream_t caller) {
    const unsigned blocks = blocks_for(c.pairs * Lanes, vc::kWarpBlock);
    const int last = c.system + c.systems - 1;
    if (virial) image_sums<Lanes, true, true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
    else if (derivatives) image_sums<Lanes, true, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
    else image_sums<Lanes, false, false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.system, last, c.pairs);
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
    double* sums = pair_sums.resize(width * static_cast<std::size_t>(stored));
    if (moved) {
      d_systems.upload(systems, caller);
      const std::size_t images = shifts.size();
      if (collect) {
        d_shifts.upload(shifts, caller);
        d_bins.upload(bins, caller);
        translations.resize(3 * images);
        rebuilds += 1;
      }
      double* x = translations.data();
      place_images<<<blocks_for(static_cast<std::int64_t>(images), vc::kWarpBlock), vc::kWarpBlock, 0, caller>>>(
          static_cast<int>(images), d_shifts.data(), d_systems.data(), x, x + images, x + 2 * images);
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
    for (const Chunk& c : chunks) {
      if (c.atoms == 0) continue;
      v.first_pair = c.pair;
      if (lanes == 1) sum_images<1>(v, c, derivatives, virial != nullptr, caller);
      else sum_images<vc::kWarpSize>(v, c, derivatives, virial != nullptr, caller);
      const auto blocks = static_cast<unsigned>(vc::warp_grid(c.atoms));
      if (derivatives) {
        atom_weights<true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms);
        atom_energies<true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, node_energy);
        if (virial != nullptr) atom_forces<true><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, forces);
        else atom_forces<false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms, forces);
      } else {
        atom_weights<false><<<blocks, vc::kWarpBlock, 0, caller>>>(v, c.atom, c.atoms);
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
  std::int64_t pairs = 0, stored = 0, largest = 0, contracted_rows = 0;
  std::vector<Chunk> chunks;
  std::vector<System> systems;
  std::vector<ImageTable> tables;       // of the systems that own one
  std::vector<std::size_t> owners;      // the system whose table each one reads
  std::vector<long long> collected;     // versions of the tables in shifts and bins
  std::vector<double> cells;
  std::vector<char> flags;
  std::vector<int4> shifts;             // integer translations and the system that owns them
  std::vector<Bin> bins;
  int lanes = 1;
  bool ready = false, moved = false, collect = false;  // cells set; not yet on the device; with other translations

  mutable std::mutex mutex;
  vc::AllocationCounters counters;
  vc::Stream stream;
  vc::MemoryPool pool;
  vc::DeviceModel model;
  Memory<int> d_order, d_system, d_species, d_local, d_list;
  Memory<System> d_systems;
  Memory<Bin> d_bins;
  Memory<int4> d_shifts;
  Memory<double> translations, pair_sums, weights, atomic;
  int* bad = nullptr;
  cudaEvent_t completed = nullptr;
  bool submitted = false;
  std::int64_t evaluations = 0, rebuilds = 0;
};

DispersionBatch::DispersionBatch(const std::vector<std::int32_t>& numbers, const std::vector<std::int32_t>& system,
                                 std::int64_t n_systems, const std::map<std::string, double>& parameters, int device)
    : impl_(std::make_unique<Impl>(numbers, system, n_systems, parameters, device)) {}

DispersionBatch::~DispersionBatch() = default;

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
                            b.d_list.bytes() + b.d_bins.bytes() + b.d_systems.bytes() + b.d_shifts.bytes() +
                            b.translations.bytes() + b.pair_sums.bytes() + b.weights.bytes() + b.atomic.bytes() +
                            b.counters.device_bytes;
  return {{"evaluations", b.evaluations}, {"rebuilds", b.rebuilds}, {"systems", static_cast<std::int64_t>(b.systems.size())},
          {"device_bytes", static_cast<std::int64_t>(bytes)}, {"images", static_cast<std::int64_t>(b.shifts.size())},
          {"capacity_edges", 0}};
}

std::int64_t DispersionBatch::size() const noexcept { return impl_->n; }
std::int64_t DispersionBatch::systems() const noexcept { return static_cast<std::int64_t>(impl_->systems.size()); }
int DispersionBatch::device() const noexcept { return impl_->device_index; }

}  // namespace turbomace

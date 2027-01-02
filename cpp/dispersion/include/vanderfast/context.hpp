// The vanderfast evaluation context: device resources and persistent state.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "vanderfast/parameters.hpp"
#include "vanderfast/reference_data.hpp"

namespace vanderfast {

enum class NeighborBuilder { Auto, BruteForce, CellBins };

// Kernel formulations. ``Literal`` is the straightforward scatter baseline
// kept for qualification; ``Optimized`` uses owner-only accumulation and the
// canonical ATM anchor. Both evaluate the same sums.
enum class KernelVariant { Optimized, Literal };

struct ContextOptions {
  int device = 0;
  double skin = 0.0;  // bohr; enlarges candidate lists only
  NeighborBuilder builder = NeighborBuilder::Auto;
  bool reject_coincident = true;
  bool collect_timings = false;
  long long atm_items_per_launch = 0;  // 0: choose automatically
  KernelVariant kernels = KernelVariant::Optimized;
  // CUDA: the terms of a pair of D3 without a neighbour list and those of the three-body term of D3 and D4 in single
  // precision, unless TM_D3_FP32 is set.
  bool single_pairs = false;
};

enum Property : unsigned {
  kEnergy = 1u << 0,
  kGradient = 1u << 1,
  kVirial = 1u << 2,
  kAtomEnergies = 1u << 3,
};

struct Geometry {
  const double* positions = nullptr;  // n_atoms x 3, bohr, row-major
  std::size_t n_atoms = 0;
  std::array<double, 9> cell{};  // lattice vectors as rows, bohr
  std::array<bool, 3> pbc{};
};

struct EvalInfo {
  bool rebuilt = false;
  std::string builder;
  std::int64_t cn_edges = 0;
  std::int64_t pair_edges = 0;
  std::int64_t atm_edges = 0;
  std::uint64_t atm_candidates = 0;
  std::uint64_t atm_accepted = 0;
  std::uint64_t atm_c6_skipped = 0;
  std::map<std::string, double> stage_ms;
};

struct HostResult {
  double energy = 0.0;       // hartree
  double energy_pair = 0.0;  // hartree
  double energy_atm = 0.0;   // hartree
  bool has_gradient = false;
  std::vector<double> gradient;  // dE/dx, n_atoms x 3, hartree/bohr
  bool has_virial = false;
  std::array<double, 9> virial{};  // dE/dstrain, hartree
  bool has_atom_energies = false;
  std::vector<double> atom_energies;
  EvalInfo info;
};

// Caller-owned CUDA buffers. All values are FP64 in native atomic units;
// gradient is +dE/dx, and virial is the row-major 3x3 dE/dstrain tensor.
// Energy is required; the other outputs may be null. Charges are D4-only.
// Contexts of M molecules (set_molecules) give M energies and virials.
struct DeviceResult {
  std::uintptr_t energy = 0;         // [1], hartree
  std::uintptr_t gradient = 0;       // [3N], hartree/bohr
  std::uintptr_t virial = 0;         // [9], hartree
  std::uintptr_t atom_energies = 0;  // [N], hartree
  std::uintptr_t charges = 0;        // [N], electron charge
};

struct DebugResult {
  std::vector<double> cn;            // n_atoms
  std::vector<double> weights;       // n_atoms x 7, zero padded
  std::vector<double> dweights;      // n_atoms x 7, zero padded
  std::vector<double> dEdcn;         // n_atoms (when derivatives were requested)
  std::vector<std::int32_t> edge_i;  // directed edges of the largest view
  std::vector<std::int32_t> edge_j;
  std::vector<std::int32_t> edge_shift;  // n_edges x 3
};

struct ContextStats {
  std::int64_t evaluations = 0;
  std::int64_t rebuilds = 0;
  std::int64_t allocations = 0;
  std::size_t device_bytes = 0;
  std::int64_t capacity_edges = 0;
  std::int64_t charge_iterations = 0;  // of D4's last evaluation, for the charges
  std::int64_t charge_waves = 0;       // 1 if it stored no matrix for them
};

struct DeviceInfo {
  int index = 0;
  std::string name;
  int compute_major = 0;
  int compute_minor = 0;
  std::size_t total_memory = 0;
  int multiprocessors = 0;
  bool kernel_timeout = false;
};

// Adds an array up over processes, in place: its address on the device, its length, and whether it holds floats, not doubles.
using SumOverProcesses = std::function<void(std::uintptr_t, std::size_t, bool)>;

class D3Context {
 public:
  D3Context(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
            const ContextOptions& options = {},
            std::shared_ptr<const ReferenceData> reference = ReferenceData::embedded());
  ~D3Context();
  D3Context(D3Context&&) noexcept;
  D3Context& operator=(D3Context&&) noexcept;
  D3Context(const D3Context&) = delete;
  D3Context& operator=(const D3Context&) = delete;

  // Evaluate the requested properties. Throws Error(ContextBusy) if another
  // thread is evaluating with the same context.
  HostResult evaluate(const Geometry& geometry, unsigned properties);

  // Evaluate resident FP64 positions [N,3] in bohr. geometry supplies host
  // metadata only (n_atoms, cell and pbc); geometry.positions must be null.
  // Work is ordered after prior work on stream, and completion is queued back
  // onto stream. Keep all input/output buffers alive until that stream finishes.
  // Cache checks/rebuilds can synchronize; this entry point is not capturable.
  void evaluate_device(const Geometry& geometry, std::uintptr_t positions, unsigned properties,
                       const DeviceResult& output, std::uintptr_t stream, bool prepared = false);

  // The same in two parts, so that several contexts can queue their work before the host waits for any of them: first
  // prepare_device for each, which looks how far the atoms moved, then evaluate_device with ``prepared``. Between them
  // neither the geometry nor the positions may change. prepare_device returns false if it has done nothing.
  bool prepare_device(const Geometry& geometry, std::uintptr_t positions, std::uintptr_t stream);

  // Run the stages eagerly and return intermediate quantities.
  DebugResult debug(const Geometry& geometry, bool derivatives);

  void set_parameters(const D3Parameters& parameters);
  void invalidate_neighbors() noexcept;

  // Several processes that hold the same positions can share an evaluation. This one then gives the energies and the
  // gradient of ``atoms``, their part of the energy and of the virial, and zero for the other atoms. Every atom belongs to
  // one process. ``sum`` is called with this context's stream idle, as often in every process, and must have finished its
  // work on the device when it returns. Without ``sum`` the context evaluates all atoms again.
  void share(const std::vector<std::int32_t>& atoms, SumOverProcesses sum);

  // Take the atoms as isolated molecules, one after another: first[m] is the first atom of molecule m, and the last entry
  // the number of atoms. No atom sees one of another molecule. evaluate_device, the only evaluation then, gives an energy
  // and a virial for each molecule.
  void set_molecules(const std::vector<std::int32_t>& first);

  std::size_t n_atoms() const noexcept;
  const D3Parameters& parameters() const noexcept;
  const ContextOptions& options() const noexcept;
  ContextStats stats() const;

  // Testing hooks (not part of the stable API): cap this context's device
  // allocations, and hold the evaluation lock for ``seconds``.
  void testing_set_allocation_limit(std::size_t bytes);
  void testing_hold(double seconds);

  static int device_count() noexcept;
  static std::vector<DeviceInfo> devices();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vanderfast

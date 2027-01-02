// Context plumbing shared by the D3 and D4 pipelines: device selection, stage
// timings, the neighbour graph with its skin-based reuse, and the ATM launches.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "../core/lattice.hpp"
#include "neighbor.cuh"
#include "resources.cuh"
#include "vanderfast/context.hpp"

namespace vanderfast::cuda {

// Validate a device index against the driver; throws CudaUnavailable or
// InvalidArgument.
int checked_device(int device);

// Optional CUDA-event timings of the pipeline stages (stream time between marks).
class StageTimer {
 public:
  StageTimer(bool enabled, cudaStream_t stream, std::vector<Event>& pool)
      : enabled_(enabled), stream_(stream), pool_(pool) {}
  void mark(const char* name) {
    if (!enabled_) return;
    if (pool_.size() <= names_.size()) pool_.push_back(Event::create());
    pool_[names_.size()].record(stream_);
    names_.push_back(name);
  }
  void collect(std::map<std::string, double>& out) const {
    for (std::size_t k = 1; k < names_.size(); ++k) {
      float ms = 0.0f;
      VF_CUDA_CHECK(cudaEventElapsedTime(&ms, pool_[k - 1].get(), pool_[k].get()));
      out[names_[k]] = static_cast<double>(ms);
    }
  }

 private:
  bool enabled_;
  cudaStream_t stream_;
  std::vector<Event>& pool_;
  std::vector<const char*> names_;
};

// The neighbour graph of one context and the state that decides when it can
// be reused: periodicity/radius changes and a zero skin rebuild immediately.
// Otherwise 2u + eps * max(cutoff + skin) < skin permits affine cell changes,
// with u measured from the affinely deformed reference positions.
class NeighborCache {
 public:
  NeighborCache() = default;
  NeighborCache(cudaMemPool_t pool, cudaStream_t stream, AllocationCounters* counters)
      : graph(pool, stream, counters), stream_(stream), reference_dev_(pool, stream, counters),
        movement_(pool, stream, counters) {}

  // Rebuild the graph if needed and record the builder in ``info``. The ``positions``, those of ``g``, move into the cell.
  void ensure(const Geometry& geometry, const Lattice& lattice, const GeometryView& g,
              double4_32a* positions, const std::array<double, kViewCount>& radius, const ContextOptions& options,
              bool canonical_atm, EvalInfo& info, ContextStats& stats);

  // Resident geometry: only a scalar reuse/validation check returns to the CPU
  // on warm calls. Positions are downloaded solely when rebuilding the list.
  // ``checked``: check_device has queued that check with the same arguments, and
  // nothing has changed since.
  void check_device(const Geometry& geometry, const Lattice& lattice, const GeometryView& g,
                    const std::array<double, kViewCount>& radius, double skin);
  void ensure_device(const Geometry& geometry, const Lattice& lattice, const GeometryView& g,
                     double4_32a* positions, const std::array<double, kViewCount>& radius, const ContextOptions& options,
                     bool canonical_atm, EvalInfo& info, ContextStats& stats, bool checked = false);

  void invalidate() noexcept { valid = false; }

  // NeighborGraph::set_rows. New numbers in the same array need invalidate().
  void set_rows(const int* own) noexcept {
    if (own != own_) valid = false;
    own_ = own;
    graph.set_rows(own);
  }
  bool has_rows() const noexcept { return own_ != nullptr; }

  NeighborGraph graph;
  bool valid = false;

 private:
  bool needs_rebuild(const Geometry& geometry, const Lattice& lattice,
                     const std::array<double, kViewCount>& radius, double skin) const;

  const int* own_ = nullptr;
  std::vector<double> positions_;
  std::array<double, 9> cell_{};
  std::array<bool, 3> pbc_{};
  std::array<double, kViewCount> radius_{};
  const char* builder_ = "none";
  std::array<double, 9> basis_{};
  std::array<double, 9> inverse_{};
  cudaStream_t stream_ = nullptr;
  DeviceBuffer<double> reference_dev_;
  DeviceBuffer<unsigned long long> movement_;
  PinnedBuffer<unsigned long long> movement_host_;
  PinnedBuffer<double> rebuild_positions_;
  std::vector<std::int32_t> shift_;
  bool device_reference_valid_ = false;
  bool may_reuse_ = false;  // of the last check: whether the movement alone decides, and the bound of the strain
  double strain_ = 0.0;
};

// Isolated molecules, one after another in the atoms of a context. An atom sees those of its own molecule only.
struct Molecules {
  std::size_t count = 0;  // 0: the atoms are one structure
  int largest = 0;        // atoms of the largest one
  DeviceBuffer<int> first;      // [count + 1] first atom of each, and the number of atoms
  DeviceBuffer<int2> partners;  // [n] the first atom of the molecule of each atom, and the one behind its last atom

  explicit operator bool() const noexcept { return count != 0; }
  void set(const std::vector<std::int32_t>& first_atoms, std::size_t n, const Stream& stream);
};

// One of several processes that share an evaluation.
struct Share {
  SumOverProcesses sum;     // null: no others
  DeviceBuffer<int> atoms;  // those of this process
  DeviceBuffer<int> own;    // [n] 1 for each of them, 0 for the others

  explicit operator bool() const noexcept { return sum != nullptr; }
  void set(const std::vector<std::int32_t>& mine, std::size_t n, SumOverProcesses over, const Stream& stream);
  // Add ``values`` up over the processes.
  template <class T>
  void add_up(T* values, std::size_t count, const Stream& stream) const {
    stream.synchronize();
    sum(reinterpret_cast<std::uintptr_t>(values), count, sizeof(T) == sizeof(float));
  }
};

// Whether an evaluation finds the sites of its pairs in pencils of bins (pencils.cuh) instead of in a neighbour list:
// TM_D3_LIST=0 for any number of atoms and 1 for none. At 2,187 atoms an evaluation of D3 takes 26% less time than one
// with a list that is there already on a B200, and 41% less on an A100. Systems of a few hundred atoms are faster with
// it. Beside the three-body term (``atm``) and the charges of D4 the pairs take little of the time, and a list without
// them takes a fraction of the memory.
bool prefer_pencils(std::size_t n, bool atm);

// Whether D2 and D3 take the terms of pairs without a list, and D3 and D4 those of triangles, in fp32: as TM_D3_FP32 says,
// else by the option.
bool pairs_in_single(const ContextOptions& options);

// ATM over the work items of ``graph`` in launches of at most ``items_per_launch`` items (0: about
// 2^30 candidate triangles per launch, so a launch stays short even on display GPUs with a watchdog),
// with the canonical kernel when ``optimized``, and its terms in fp32 when ``single``. ``w`` / ``dw`` are the reference weights and their CN
// derivatives (``dw`` null without derivatives). With ``collect_counts`` the triangle counters are
// downloaded into ``info`` (one stream synchronisation).
void run_atm(const NeighborGraph& graph, std::size_t n_atoms, long long items_per_launch, bool optimized, bool single,
             const GeometryView& g, const ModelView& mv, const GraphView& gv, const double* w,
             const double* dw, const ContractedView& cv, bool split_atoms, const AccumView& accum,
             DeviceBuffer<double>& partials, DeviceBuffer<unsigned long long>& counters,
             PinnedBuffer<unsigned long long>& host_counters, const Stream& stream, EvalInfo& info,
             bool collect_counts);

}  // namespace vanderfast::cuda

// D3Context: device resources, persistent state, and the evaluation pipeline.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#include "../core/d2_data.hpp"
#include "../core/lattice.hpp"
#include "../common/d3_math.hpp"
#include "../common/env.hpp"
#include "device_model.cuh"
#include "device_api.cuh"
#include "neighbor.cuh"
#include "kernels.cuh"
#include "pencils.cuh"
#include "pipeline.cuh"
#include "resources.cuh"
#include "context_lifecycle.cuh"
#include "vanderfast/context.hpp"
#include "vanderfast/error.hpp"

namespace vanderfast {

using cuda::DeviceBuffer;
using cuda::DeviceGuard;
using cuda::PinnedBuffer;
using cuda::StageTimer;

namespace {

constexpr int kSumColumns = 8;  // e_pair, e_atm, six virial components

}  // namespace

struct D3Context::Impl {
  Impl(const std::int32_t* numbers_in, std::size_t n, const D3Parameters& params,
       const ContextOptions& opts, std::shared_ptr<const ReferenceData> ref)
      : device(cuda::checked_device(opts.device)), options(opts), parameters(params), reference(std::move(ref)) {
    if (!reference) fail(ErrorCode::InvalidArgument, "reference data must not be null");
    parameters.validate();
    if (!(options.skin >= 0.0) || !std::isfinite(options.skin)) {
      fail(ErrorCode::InvalidArgument, "skin must be finite and non-negative");
    }
    checked_int32(static_cast<std::int64_t>(n), "atom count");
    numbers.assign(numbers_in, numbers_in + n);
    for (std::int32_t z : numbers) {
      if (!reference->supports(z)) {
        fail(ErrorCode::UnsupportedElement, "atomic number " + std::to_string(z) +
                                                " is not supported (1.." +
                                                std::to_string(reference->max_z()) + ")");
      }
    }
    if (parameters.damping == D3Parameters::kD2) {
      for (std::int32_t z : numbers) {
        if (z > d2::kMaxZ) {
          fail(ErrorCode::UnsupportedElement, "DFT-D2 supports the elements H to Xe: atomic number " +
                                                  std::to_string(z) + " has no parameters");
        }
      }
    }
    std::vector<int> unique(numbers.begin(), numbers.end());
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    species.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      species[i] = static_cast<int>(std::lower_bound(unique.begin(), unique.end(), numbers[i]) -
                                    unique.begin());
    }
    DeviceGuard guard(device);
    stream = cuda::Stream::create();
    bridge.initialize();
    pool = cuda::MemoryPool::create(device);
    model = cuda::DeviceModel(*reference, unique, parameters, pool.get(), stream.get(), &counters);
    auto make = [&](auto& buffer) {
      using Buffer = std::decay_t<decltype(buffer)>;
      buffer = Buffer(pool.get(), stream.get(), &counters);
    };
    neighbors = cuda::NeighborCache(pool.get(), stream.get(), &counters);
    pencils = cuda::PencilSearch(pool.get(), stream.get(), &counters);
    make(cn);
    make(weights);
    make(dweights);
    make(atm_partials);
    make(contracted);
    make(contracted_single);
    make(row_partials);
    make(dcontracted);
    make(sorted_g);
    make(cn_by_atom);
    make(atm_counters);
    make(species_dev);
    make(positions_dev);
    make(packed);
    make(arena);
    make(partials);
    make(sums);
    make(share.atoms);
    make(share.own);
    make(molecules.first);
    make(molecules.partners);
    species_dev.upload_async(species.data(), species.size());
    partials.resize(static_cast<std::size_t>(cuda::kReduceBlocks) * kSumColumns);
    sums.resize(kSumColumns);
    host_sums.reserve(kSumColumns);
    stream.synchronize();
  }

  ~Impl() {
    if (stream.get() != nullptr) {
      cudaSetDevice(device);
      cudaStreamSynchronize(stream.get());
    }
  }

  cuda::AccumView accum_view() {
    const std::size_t n = numbers.size();
    double* base = arena.data();
    cuda::AccumView view{};
    view.e_pair = base;
    view.e_atm = base + n;
    view.vir = base + 2 * n;
    view.g = base + 8 * n;
    view.grad = base + 9 * n;
    view.atm_split = base + 12 * n;
    view.n = static_cast<std::int32_t>(n);
    return view;
  }

  cuda::GeometryView geometry_view(const Lattice& lattice) const {
    cuda::GeometryView view{};
    view.n = static_cast<std::int32_t>(numbers.size());
    view.pos = packed.data();
    std::memcpy(view.cell, lattice.cell.data(), sizeof(view.cell));
    return view;
  }

  std::array<double, cuda::kViewCount> list_radius() const {
    return {parameters.damping == D3Parameters::kD2 ? 0.0 : parameters.cutoffs.cn + options.skin,
            parameters.pair_active() ? parameters.cutoffs.disp2 + options.skin : 0.0,
            parameters.atm_active() ? parameters.cutoffs.disp3 + options.skin : 0.0};
  }

  // Whether an evaluation begins with the check of a neighbour list of all atoms. (prepare_resident)
  bool has_first_part() const {
    return !numbers.empty() && !share && !neighbors.has_rows() && optimized() &&
           (molecules || !cuda::prefer_pencils(numbers.size(), parameters.atm_active()));
  }
  void first_part(const Geometry& geometry, const double* positions) {
    const std::size_t n = numbers.size();
    Geometry metadata = geometry;
    metadata.n_atoms = 0;
    const Lattice lattice = make_lattice(metadata);
    packed.resize(n);
    cuda::launch_pack_positions(positions, species_dev.data(), static_cast<std::int32_t>(n), packed.data(), stream.get());
    neighbors.check_device(geometry, lattice, geometry_view(lattice), list_radius(), options.skin);
  }

  // Run the pipeline. With ``debug`` non-null, intermediates are downloaded.
  HostResult run(const Geometry& geometry, unsigned properties, DebugResult* debug,
                 const double* resident_positions = nullptr, const DeviceResult* device_output = nullptr,
                 bool prepared = false) {
    const bool resident = device_output != nullptr;
    if (geometry.n_atoms != numbers.size()) {
      fail(ErrorCode::InvalidArgument, "expected " + std::to_string(numbers.size()) +
                                           " positions, got " + std::to_string(geometry.n_atoms));
    }
    if (molecules && (!resident || !optimized() || geometry.pbc[0] || geometry.pbc[1] || geometry.pbc[2])) {
      fail(ErrorCode::UnsupportedFeature, "molecules are evaluated in resident arrays and without periodic axes");
    }
    Geometry lattice_geometry = geometry;
    if (resident) {
      // Coordinate validation is performed by the device neighbor cache.
      lattice_geometry.n_atoms = 0;
      lattice_geometry.positions = nullptr;
    }
    const Lattice lattice = make_lattice(lattice_geometry);
    const bool want_gradient = (properties & kGradient) != 0;
    const bool want_virial = (properties & kVirial) != 0;
    const bool want_atoms = (properties & kAtomEnergies) != 0;
    const bool derivatives = want_gradient || want_virial || (debug != nullptr && debug_derivatives);
    HostResult result;
    const std::size_t n = numbers.size();
    result.has_gradient = want_gradient;
    result.has_virial = want_virial;
    result.has_atom_energies = want_atoms;
    if (want_gradient && !resident) result.gradient.assign(3 * n, 0.0);
    if (want_atoms && !resident) result.atom_energies.assign(n, 0.0);
    stats.evaluations += 1;

    DeviceGuard guard(device);
    cudaStream_t s = stream.get();
    if (n == 0) {
      if (resident) cuda::export_device_result({}, nullptr, nullptr, properties, *device_output, s);
      return result;
    }

    StageTimer timer(options.collect_timings && !resident, s, events);
    timer.mark("start");
    // K0: pack geometry, uploading only for the synchronous host API.
    const double* position_input = resident_positions;
    if (!resident) {
      staging.reserve(3 * n);
      std::memcpy(staging.data(), geometry.positions, 3 * n * sizeof(double));
      positions_dev.upload_async(staging.data(), 3 * n);
      position_input = positions_dev.data();
    }
    packed.resize(n);
    if (!prepared) {
      cuda::launch_pack_positions(position_input, species_dev.data(), static_cast<std::int32_t>(n), packed.data(), s);
    }
    const cuda::GeometryView g = geometry_view(lattice);

    const cuda::ModelView mv = model.view(parameters);
    arena.resize(13 * n);
    arena.zero_async();
    const cuda::AccumView accum = accum_view();
    timer.mark("upload");

    // The debugging output reads a list of all neighbours, the three-body term one of the upper sites within its cutoff.
    const bool single = cuda::pairs_in_single(options), atm = parameters.atm_active();
    if (debug == nullptr && optimized() && !molecules && cuda::prefer_pencils(n, atm) &&
        pencils.sort(g, lattice, std::max(pencil_cn_cutoff(), parameters.pair_active() ? parameters.cutoffs.disp2 : 0.0),
                     single)) {
      if (atm) {  // one of several processes takes the triangles of its own atoms
        neighbors.set_rows(share ? share.own.data() : nullptr);
        find_neighbors(geometry, lattice, g, {0.0, 0.0, parameters.cutoffs.disp3 + options.skin}, resident, result.info);
      }
      result.info.builder = "pencils";
      timer.mark("neighbors");
      if (single) {
        run_pencils<float>(g, mv, derivatives, want_atoms, resident, accum, contracted_single, result.info, timer);
      } else {
        contracted_single.resize(0);
        run_pencils<double>(g, mv, derivatives, want_atoms, resident, accum, contracted, result.info, timer);
      }
    } else {
      run_list(geometry, lattice, g, mv, derivatives, want_atoms, resident, accum, debug, result.info, timer, prepared);
    }

    timer.mark("cn_reverse");
    if (share) cuda::launch_keep(accum, share.own.data(), s);
    if (molecules) {
      cuda::export_molecules(accum, molecules.first.data(), molecules.count, nullptr, properties, *device_output, s);
      return result;
    }
    // K6: reductions and transfers.
    cuda::launch_column_sums(accum.e_pair, kSumColumns, n, n, partials.data(), sums.data(), s);
    if (resident) {
      cuda::AccumView exported = accum;
      if (!optimized()) exported.atm_split = accum.e_atm;
      cuda::export_device_result(exported, sums.data(), nullptr, properties, *device_output, s);
      return result;
    }
    sums.download_async(host_sums.data(), kSumColumns);
    if (want_gradient) {
      host_gradient.reserve(3 * n);
      cuda::copy_to_host_async(accum.grad, host_gradient.data(), 3 * n, s);
    }
    if (want_atoms) {
      host_atoms.reserve(2 * n);
      cuda::copy_to_host_async(accum.e_pair, host_atoms.data(), n, s);
      // The canonical ATM kernel books each triangle to its anchor; the
      // per-atom split (1/3 per vertex, as upstream) is accumulated separately.
      cuda::copy_to_host_async(optimized() ? accum.atm_split : accum.e_atm, host_atoms.data() + n, n, s);
    }
    timer.mark("reduce");
    stream.synchronize();
    timer.collect(result.info.stage_ms);

    result.energy_pair = host_sums.data()[0];
    result.energy_atm = host_sums.data()[1];
    result.energy = result.energy_pair + result.energy_atm;
    if (want_virial) {
      const double* v = host_sums.data() + 2;
      result.virial = {v[0], v[5], v[4], v[5], v[1], v[3], v[4], v[3], v[2]};
    }
    if (want_gradient) std::memcpy(result.gradient.data(), host_gradient.data(), 3 * n * sizeof(double));
    if (want_atoms) {
      for (std::size_t i = 0; i < n; ++i) result.atom_energies[i] = host_atoms.data()[i] + host_atoms.data()[n + i];
    }
    return result;
  }

  // The list of neighbours within ``radius`` for each view. If that is the one of the three-body term alone, it holds
  // each pair of sites once.
  void find_neighbors(const Geometry& geometry, const Lattice& lattice, const cuda::GeometryView& g,
                      const std::array<double, cuda::kViewCount>& radius, bool resident, EvalInfo& info,
                      bool checked = false) {
    ContextOptions own_options = options;
    // Each of several processes sees the sites next to its own atoms only. All of them learn it from add_up_counts.
    if (neighbors.has_rows()) own_options.reject_coincident = false;
    if (resident) {
      neighbors.ensure_device(geometry, lattice, g, packed.data(), radius, own_options, optimized(), info, stats,
                              checked);
    } else {
      neighbors.ensure(geometry, lattice, g, packed.data(), radius, own_options, optimized(), info, stats);
    }
    info.cn_edges = neighbors.graph.edges(cuda::kViewCn);
    info.pair_edges = neighbors.graph.edges(cuda::kViewPair);
    info.atm_edges = neighbors.graph.edges(cuda::kViewAtm);
  }

  // The weights contracted with the C6 coefficients of each species, from ``weights``.
  cuda::ContractedView contract(const cuda::GeometryView& g, const cuda::ModelView& mv, bool derivatives) {
    const std::size_t size = numbers.size() * static_cast<std::size_t>(mv.n_species) * cuda::kRefPad;
    contracted.resize(size);
    dcontracted.resize(derivatives ? size : 0);
    cuda::launch_contract(mv, g, weights.data(), derivatives ? dweights.data() : nullptr, contracted.data(),
                          derivatives ? dcontracted.data() : nullptr, stream.get());
    return {contracted.data(), derivatives ? dcontracted.data() : nullptr};
  }

  // The evaluation over a list of every centre's neighbours.
  void run_list(const Geometry& geometry, const Lattice& lattice, const cuda::GeometryView& g, const cuda::ModelView& mv,
                bool derivatives, bool want_atoms, bool resident, const cuda::AccumView& accum, DebugResult* debug,
                EvalInfo& info, StageTimer& timer, bool prepared) {
    const std::size_t n = numbers.size();
    cudaStream_t s = stream.get();
    // Neighbour graph: reuse under a conservative displacement/strain bound
    // relative to the last build, preserving each edge's integer image shift.
    neighbors.set_rows(nullptr);
    find_neighbors(geometry, lattice, g, list_radius(), resident, info, prepared);
    const cuda::NeighborGraph& graph = neighbors.graph;
    const cuda::GraphView gv = graph.view();
    timer.mark("neighbors");

    // K1, K2: coordination numbers and reference weights.
    cn.resize(n);
    weights.resize(cuda::kRefPad * n);
    dweights.resize(cuda::kRefPad * n);
    if (optimized()) {
      row_partials.resize(static_cast<std::size_t>(
          std::max({graph.cn_items() * 9, graph.pair_items() * 11, std::int64_t{1}})));
      cuda::launch_cn_items(g, mv, gv, graph.cn_item_prefix(), graph.cn_items(),
                            row_partials.data(), cn.data(), s);
    } else {
      cuda::launch_cn(g, mv, gv, cn.data(), s);
    }
    cuda::launch_weights(mv, g, cn.data(), weights.data(), derivatives ? dweights.data() : nullptr, s);
    cuda::ContractedView cv{nullptr, nullptr};
    if (optimized()) cv = contract(g, mv, derivatives);

    timer.mark("cn_weights");
    // K3: pair term.
    if (parameters.pair_active()) {
      if (optimized()) {
        cuda::launch_pair_items(g, mv, gv, graph.pair_item_prefix(), graph.pair_items(),
                                weights.data(), derivatives ? dweights.data() : nullptr, cv, accum,
                                row_partials.data(), s);
      } else {
        cuda::launch_pair(g, mv, gv, weights.data(), derivatives ? dweights.data() : nullptr, cv,
                          accum, s);
      }
    }
    timer.mark("pair");
    // K4: ATM triangles in bounded launches.
    if (parameters.atm_active()) run_atm(g, mv, gv, cv, derivatives, want_atoms, accum, info, !resident);
    if (debug != nullptr) download_debug(*debug, derivatives, accum);
    timer.mark("atm");
    // K5: CN-mediated derivatives.
    if (derivatives && optimized()) {
      cuda::launch_cn_reverse_items(g, mv, gv, graph.cn_item_prefix(), graph.cn_items(), accum,
                                    row_partials.data(), s);
    } else if (derivatives) {
      cuda::launch_cn_reverse(g, mv, gv, accum, false, s);
    }
  }

  // DFT-D2 has no coordination numbers, so the pass over them only looks for coincident sites.
  double pencil_cn_cutoff() const { return parameters.damping == D3Parameters::kD2 ? 1.0e-5 : parameters.cutoffs.cn; }

  // The evaluation over pencils of bins. All arrays per atom are in their order until the results, but for the three-body
  // term, whose list of neighbours is in the order of the atoms.
  template <class Real>
  void run_pencils(const cuda::GeometryView& g, const cuda::ModelView& mv, bool derivatives, bool want_atoms, bool resident,
                   const cuda::AccumView& accum, DeviceBuffer<Real>& u, EvalInfo& info, StageTimer& timer) {
    const std::size_t n = numbers.size();
    cudaStream_t s = stream.get();
    const bool atm = parameters.atm_active();
    // Processes that share the evaluation each take the sums of their own atoms, and the triangles in the rows of these.
    const bool split = static_cast<bool>(share);
    const cuda::PencilView v = split ? pencils.view_of(share.atoms.data(), static_cast<std::int32_t>(share.atoms.size())) : pencils.view();
    cn.resize(split ? n + 1 : n);
    if (split) cn.zero_async();
    weights.resize(cuda::kRefPad * n);
    dweights.resize(derivatives ? cuda::kRefPad * n : 0);
    u.resize(n * static_cast<std::size_t>(mv.n_species) * cuda::reference_stride<Real>(mv.max_nref));
    if (atm) {
      sorted_g.resize(n);
      sorted_g.zero_async();
    }
    Real* dEdcn = reinterpret_cast<Real*>(atm ? sorted_g.data() : accum.g);  // (the results do not hold accum.g)
    cuda::launch_pencil_cn<Real>(v, mv, pencil_cn_cutoff(), cn.data(), pencils.flags(), s);
    pencils.send_flags();
    if (split) add_up_counts();
    cuda::GeometryView sorted = g;
    sorted.pos = v.pos;
    const double* dw = derivatives ? dweights.data() : nullptr;
    cuda::launch_weights(mv, sorted, cn.data(), weights.data(), derivatives ? dweights.data() : nullptr, s);
    timer.mark("cn_weights");
    if (parameters.pair_active()) {
      cuda::launch_pencil_contract(v, mv, weights.data(), u.data(), s);
      cuda::launch_pencil_pair<Real>(v, mv, parameters.cutoffs.disp2, weights.data(), dw, u.data(), dEdcn, accum, s);
    }
    timer.mark("pair");
    if (atm) {
      cn_by_atom.resize(n);
      cuda::launch_to_atoms(v, cn.data(), cn_by_atom.data(), s);
      cuda::launch_weights(mv, g, cn_by_atom.data(), weights.data(), derivatives ? dweights.data() : nullptr, s);
      run_atm(g, mv, neighbors.graph.view(), contract(g, mv, derivatives), derivatives, want_atoms, accum, info, !resident);
      if (derivatives) cuda::launch_add_by_atom<Real>(v, accum.g, dEdcn, s);
      // A triangle gives its other atoms their parts too: the gradient, and the energies of the atoms behind it.
      if (split && derivatives) {
        share.add_up(accum.grad, (want_atoms ? 4 : 3) * n, stream);
      } else if (split && want_atoms) {
        share.add_up(accum.atm_split, n, stream);
      }
    }
    timer.mark("atm");
    if (derivatives && parameters.damping != D3Parameters::kD2) {
      if (split) share.add_up(dEdcn, n, stream);
      cuda::launch_pencil_cn_reverse<Real>(v, mv, parameters.cutoffs.cn, dEdcn, accum, s);
    }
    // The check of the positions ran first, so the wait for it costs no time on the GPU.
    const unsigned long long flags = pencils.wait_flags() | found_elsewhere;
    found_elsewhere = 0;
    if ((flags & cuda::kNotFinite) != 0) fail(ErrorCode::InvalidGeometry, "positions must be finite");
    if ((flags & cuda::kFarOutside) != 0) {
      fail(ErrorCode::InvalidGeometry, "positions are too far outside the periodic cell");
    }
    if (options.reject_coincident && (flags & cuda::kCoincident) != 0) {
      fail(ErrorCode::CoincidentSites,
           "two distinct lattice sites are closer than 1e-6 bohr; the input geometry is unphysical");
    }
  }

  // The coordination numbers, each from the process of its atom, and whether any of them has found coincident sites, so
  // that all raise the same error.
  void add_up_counts() {
    const std::size_t n = numbers.size();
    double found = (pencils.wait_flags() & cuda::kCoincident) != 0 ? 1.0 : 0.0;
    VF_CUDA_CHECK(cudaMemcpyAsync(cn.data() + n, &found, sizeof(double), cudaMemcpyHostToDevice, stream.get()));
    share.add_up(cn.data(), n + 1, stream);
    cuda::copy_to_host_async(cn.data() + n, &found, 1, stream.get());
    stream.synchronize();
    found_elsewhere = found != 0.0 ? cuda::kCoincident : 0;
  }

  void run_atm(const cuda::GeometryView& g, const cuda::ModelView& mv, const cuda::GraphView& gv,
               const cuda::ContractedView& cv, bool derivatives, bool split_atoms,
               const cuda::AccumView& accum, EvalInfo& info, bool collect_counts) {
    cuda::run_atm(neighbors.graph, neighbors.has_rows() ? share.atoms.size() : numbers.size(),
                  options.atm_items_per_launch, optimized(), cuda::pairs_in_single(options), g, mv, gv,
                  weights.data(), derivatives ? dweights.data() : nullptr, cv, split_atoms, accum,
                  atm_partials, atm_counters, host_counters, stream, info, collect_counts);
  }

  void download_debug(DebugResult& debug, bool derivatives, const cuda::AccumView& accum) {
    const std::size_t n = numbers.size();
    cudaStream_t s = stream.get();
    debug.cn.resize(n);
    debug.weights.resize(cuda::kRefPad * n);
    cn.download_async(debug.cn.data(), n);
    weights.download_async(debug.weights.data(), debug.weights.size());
    if (derivatives) {
      debug.dweights.resize(cuda::kRefPad * n);
      debug.dEdcn.resize(n);
      dweights.download_async(debug.dweights.data(), debug.dweights.size());
      cuda::copy_to_host_async(accum.g, debug.dEdcn.data(), n, s);
    }
    std::vector<long long> row_ptr;
    std::vector<int4> edges;
    neighbors.graph.download(row_ptr, edges);
    debug.edge_i.clear();
    debug.edge_j.clear();
    debug.edge_shift.clear();
    for (std::size_t i = 0; i < n; ++i) {
      for (long long e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
        const int4 edge = edges[static_cast<std::size_t>(e)];
        debug.edge_i.push_back(static_cast<std::int32_t>(i));
        debug.edge_j.push_back(edge.x);
        debug.edge_shift.insert(debug.edge_shift.end(), {edge.y, edge.z, edge.w});
      }
    }
    stream.synchronize();
  }

  bool debug_derivatives = false;
  bool optimized() const noexcept { return options.kernels == KernelVariant::Optimized; }
  std::vector<cuda::Event> events;
  std::mutex mutex;
  bool poisoned = false;
  int device;
  ContextOptions options;
  D3Parameters parameters;
  std::shared_ptr<const ReferenceData> reference;
  std::vector<std::int32_t> numbers;
  std::vector<int> species;
  cuda::AllocationCounters counters;
  ContextStats stats;
  cuda::Stream stream;
  cuda::StreamBridge bridge;
  cuda::MemoryPool pool;
  cuda::DeviceModel model;
  cuda::NeighborCache neighbors;
  cuda::PencilSearch pencils;
  DeviceBuffer<double> cn;
  DeviceBuffer<double> weights;
  DeviceBuffer<double> dweights;
  DeviceBuffer<double> atm_partials;
  DeviceBuffer<double> contracted;
  DeviceBuffer<float> contracted_single;
  DeviceBuffer<double> row_partials;
  DeviceBuffer<double> dcontracted;
  DeviceBuffer<double> sorted_g;     // dE/dCN in the order of the grid, in the precision of the pairs
  DeviceBuffer<double> cn_by_atom;  // the same CN as ``cn``, for the three-body term beside pencils
  DeviceBuffer<unsigned long long> atm_counters;
  PinnedBuffer<unsigned long long> host_counters;
  DeviceBuffer<int> species_dev;
  DeviceBuffer<double> positions_dev;
  DeviceBuffer<double4_32a> packed;
  DeviceBuffer<double> arena;
  DeviceBuffer<double> partials;
  DeviceBuffer<double> sums;
  cuda::Share share;
  cuda::Molecules molecules;
  unsigned long long found_elsewhere = 0;
  PinnedBuffer<double> staging;
  PinnedBuffer<double> host_sums;
  PinnedBuffer<double> host_gradient;
  PinnedBuffer<double> host_atoms;
};

D3Context::D3Context(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
                     const ContextOptions& options, std::shared_ptr<const ReferenceData> reference)
    : impl_(std::make_unique<Impl>(numbers, n_atoms, parameters, options, std::move(reference))) {}

D3Context::~D3Context() = default;
D3Context::D3Context(D3Context&&) noexcept = default;
D3Context& D3Context::operator=(D3Context&&) noexcept = default;

HostResult D3Context::evaluate(const Geometry& geometry, unsigned properties) {
  return cuda::evaluate_host(*impl_, geometry, properties);
}

void D3Context::evaluate_device(const Geometry& geometry, std::uintptr_t positions,
                                unsigned properties, const DeviceResult& output,
                                std::uintptr_t caller_stream, bool prepared) {
  cuda::evaluate_resident(*impl_, geometry, positions, properties, output, caller_stream, prepared);
}

bool D3Context::prepare_device(const Geometry& geometry, std::uintptr_t positions, std::uintptr_t caller_stream) {
  return cuda::prepare_resident(*impl_, geometry, positions, caller_stream);
}

DebugResult D3Context::debug(const Geometry& geometry, bool derivatives) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  if (impl_->poisoned) fail(ErrorCode::ContextPoisoned, "an earlier CUDA error invalidated this context");
  DebugResult debug;
  impl_->debug_derivatives = derivatives;
  try {
    impl_->run(geometry, derivatives ? kEnergy | kGradient : kEnergy, &debug);
  } catch (const Error& error) {
    impl_->neighbors.invalidate();
    if (error.code() == ErrorCode::CudaRuntime) impl_->poisoned = true;
    throw;
  }
  return debug;
}

void D3Context::set_parameters(const D3Parameters& parameters) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  parameters.validate();
  DeviceGuard guard(impl_->device);
  impl_->parameters = parameters;
  impl_->model.update_parameters(*impl_->reference, parameters);
  impl_->stream.synchronize();
}

void D3Context::share(const std::vector<std::int32_t>& atoms, SumOverProcesses sum) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  DeviceGuard guard(impl_->device);
  impl_->share.set(atoms, impl_->numbers.size(), std::move(sum), impl_->stream);
  impl_->neighbors.invalidate();
}

void D3Context::set_molecules(const std::vector<std::int32_t>& first) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  DeviceGuard guard(impl_->device);
  impl_->molecules.set(first, impl_->numbers.size(), impl_->stream);
  impl_->neighbors.graph.set_partners(impl_->molecules.partners.data());
  impl_->neighbors.invalidate();
}

void D3Context::invalidate_neighbors() noexcept { impl_->neighbors.invalidate(); }

std::size_t D3Context::n_atoms() const noexcept { return impl_->numbers.size(); }
const D3Parameters& D3Context::parameters() const noexcept { return impl_->parameters; }
const ContextOptions& D3Context::options() const noexcept { return impl_->options; }

ContextStats D3Context::stats() const {
  ContextStats stats = impl_->stats;
  stats.allocations = impl_->counters.allocations;
  stats.device_bytes = impl_->counters.device_bytes;
  stats.capacity_edges = impl_->neighbors.graph.capacity();
  return stats;
}

void D3Context::testing_set_allocation_limit(std::size_t bytes) { impl_->counters.limit = bytes; }

void D3Context::testing_hold(double seconds) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

int D3Context::device_count() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return count;
}

std::vector<DeviceInfo> D3Context::devices() {
  std::vector<DeviceInfo> result;
  const int count = device_count();
  for (int index = 0; index < count; ++index) {
    cudaDeviceProp props{};
    VF_CUDA_CHECK(cudaGetDeviceProperties(&props, index));
    int timeout = 0;
    VF_CUDA_CHECK(cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, index));
    DeviceInfo info;
    info.index = index;
    info.name = props.name;
    info.compute_major = props.major;
    info.compute_minor = props.minor;
    info.total_memory = props.totalGlobalMem;
    info.multiprocessors = props.multiProcessorCount;
    info.kernel_timeout = timeout != 0;
    result.push_back(info);
  }
  return result;
}

}  // namespace vanderfast

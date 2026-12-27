#pragma once

// Synchronous host-array boundary around the native, device-resident HIP engine.
// Host neighbour construction is explicit. Every inference op runs on the GPU;
// staging buffers, graph metadata and the native arena are reused between calls.
#include "hip_resources.hpp"
#include "hip_conv_reverse.hpp"
#include "hip_resident.hpp"
#include "hip_halo.hpp"
#include "turbomace/hip_native_engine.hpp"
#include "turbomace/hip_runtime.hpp"

#include <map>
#include <memory>
#include <cmath>
#include <algorithm>
#include <functional>
#include <limits>
#include <optional>

namespace turbomace::hip_detail {

template <class Native, class Feature = double>
class HostEngine {
 public:
  const int device;
  const int n_values;
  Stream stream;
  std::unique_ptr<Native> native;
  DeviceBuffer<double> pos, shifts, energy, forces, virial, node_energy, readback;
  std::vector<int> outputs;
  int64_t output_rows = -1, output_systems = 0;
  std::optional<int64_t> input_systems;
  DeviceBuffer<int32_t> species, system, sender, receiver;
  std::map<int, DeviceBuffer<double>> inputs;
  int64_t tile_keep_fallbacks = 0;
  bool tile_keep_fallback_active = false;
  std::map<int, DeviceSpan> resident_inputs;
  // Destroyed first: wait for borrowed-stream work before any engine buffers.
  mutable ResidentState resident;
  int64_t graph_serial = 0, graph_version = -1, graph_n = -1, graph_e = -1, graph_s = -1;
  int graph_kind = 0;
  int64_t prepared_version = -1, prepared_serial = -1, cell_serial = -1;
  // Owned staging copies, valid only after a successful synchronous host call.
  int64_t host_topology_serial = -1;
  const bool try_reverse = reverse_requested();
  ReversePairs reverse_pairs;
  bool last_empty = false;
  bool direct_io_requested = false;
  int64_t owned_rows = -1, owned_total = -1;
  HaloBuffers halo;

  HostEngine(int nv, int ne, int lmax, double cutoff, int owner)
      : device(owner), n_values(nv), stream(owner), resident(owner) {
    if (nv < 3 || ne <= 0 || lmax < 0 || !std::isfinite(cutoff) || cutoff <= 0)
      throw std::invalid_argument("invalid HIP engine dimensions or cutoff");
    hip_backend::check_device(device);
    DeviceGuard guard(device);
    native = std::make_unique<Native>(nv, ne, lmax, cutoff, device);
  }

  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
    auto lock = resident.lock();
    check_value_id(out);
    for (int id : in) check_value_id(id);
    DeviceGuard guard(device);
    resident.finish();
    native->add_op(kind, std::move(in), out, p);
  }
  // The system inputs are copied by the native engine. A previous resident
  // launch may still be reading its host staging buffers on a caller stream.
  void set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                         const double* spin, const double* field) {
    auto lock = resident.lock();
    if (halo.active()) throw std::invalid_argument("HIP halo exchange supports short-range models only");
    counts(0, 0, S);
    DeviceGuard guard(device);
    resident.finish();
    output_rows = -1;
    input_systems = -1;
    native->set_system_inputs(S, cells, pbc, charge, spin, field);
    input_systems = S;
  }
  void add_output(int id) {
    auto lock = resident.lock();
    check_value_id(id);
    DeviceGuard guard(device);
    resident.finish();
    output_rows = -1;
    native->add_output(id);
    if (std::find(outputs.begin(), outputs.end(), id) == outputs.end()) outputs.push_back(id);
  }
  int64_t value_width(int id) const {
    auto lock = resident.lock();
    check_value_id(id);
    return native->value_width(id);
  }
  std::pair<size_t, size_t> output_shape(int id, const std::vector<int>& cols) const {
    auto lock = resident.lock();
    return shape(id, cols);
  }
  void node_output(int id, double* dst, size_t rows, size_t width, const std::vector<int>& cols) {
    auto lock = resident.lock();
    if (shape(id, cols) != std::make_pair(rows, width))
      throw std::invalid_argument("HIP node_output: shape changed");
    if (!rows || !width) return;
    if (!dst) throw std::invalid_argument("HIP node_output: missing output");
    DeviceGuard guard(device);
    resident.finish();
    readback.ensure(rows * width);
    try {
      native->node_output(id, uintptr_t(readback.p), uintptr_t(stream.handle), cols);
      download(readback, dst, rows * width);
      check_hip(hipStreamSynchronize(stream.handle), "hipStreamSynchronize node_output");
    } catch (...) {
      // The caller owns dst and can free it as soon as this call returns.
      resident.drain_before_release(stream.handle);
      throw;
    }
  }
  void node_output_ptr(int id, uintptr_t dst, uintptr_t user, const std::vector<int>& cols) {
    auto lock = resident.lock();
    auto [rows, width] = shape(id, cols);
    DeviceGuard guard(device);
    device_span(dst, rows * width * sizeof(double), alignof(double), device);
    if (rows && width) on_stream(user, [&] { native->node_output(id, dst, user, cols); });
  }
  void system_sums_ptr(uintptr_t x, int64_t w, uintptr_t dst, uintptr_t user) {
    auto lock = resident.lock();
    if (output_rows < 0) throw std::runtime_error("HIP system_sums: no completed call");
    if (w < 1 || w > 65535) throw std::invalid_argument("HIP system_sums: invalid column count");
    DeviceGuard guard(device);
    auto a = device_span(x, size_t(output_rows * w) * sizeof(double), alignof(double), device);
    auto b = device_span(dst, size_t(output_systems * w) * sizeof(double), alignof(double), device);
    if (overlaps(a, b)) throw std::invalid_argument("HIP system_sums output aliases its input");
    if (!output_systems) return;
    on_stream(user, [&] {
      if (output_rows) native->system_sums(x, w, dst, user);
      else check_hip(hipMemsetAsync(reinterpret_cast<void*>(dst), 0, b.bytes, reinterpret_cast<hipStream_t>(user)),
                     "hipMemsetAsync empty sums");
    });
  }
  void set_options(const Options& options) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.finish();
    native->set_options(options);
  }
  void set_present_elements(const std::vector<int32_t>& elements) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.finish();
    native->set_present_elements(elements);
  }
  void set_checkpointing(bool enabled) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    native->set_checkpointing(enabled);
  }
  bool checkpointing() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->checkpointing();
  }
  void set_auto_checkpoint(int mode) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    native->set_auto_checkpoint(mode);
  }
  int auto_checkpoint() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->auto_checkpoint();
  }
  bool checkpoint_active() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->checkpoint_active();
  }
  auto notices() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->notices();
  }
  double spline_error() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->spline_error();
  }
  void set_tile_geometry(int mode) {
    if (mode < -1 || mode > 1) throw std::invalid_argument("tile_geometry must be -1, 0 or 1");
    update_plan(&Native::set_tile_geometry, mode);
  }
  int tile_geometry() const { return plan_setting(&Native::tile_geometry); }
  bool geometry_tiled() const { return plan_setting(&Native::geometry_tiled); }
  void set_node_virial(int mode) {
    if (mode < -1 || mode > 1) throw std::invalid_argument("node_virial must be -1, 0 or 1");
    update_plan(&Native::set_node_virial, mode);
  }
  int node_virial() const { return plan_setting(&Native::node_virial); }
  void set_keep_narrow(int64_t cols) {
    if (cols < 0) throw std::invalid_argument("keep_narrow must be nonnegative");
    update_plan(&Native::set_keep_narrow, cols);
  }
  int64_t keep_narrow() const { return plan_setting(&Native::keep_narrow); }
  void set_recompute_inputs(bool on) { update_plan(&Native::set_recompute_inputs, on); }
  bool recompute_inputs() const { return plan_setting(&Native::recompute_inputs); }
  // Only compute_ptr can lend device buffers to the replay executable.
  // A host call always uses staging and restores the request on the next
  // resident call. Changing the request drains earlier borrowed buffers.
  void set_static_io(bool on) {
    auto lock = resident.lock();
    if (on == direct_io_requested) return;
    DeviceGuard guard(device);
    resident.finish();
    native->set_static_io(on);
    direct_io_requested = on;
  }
  bool static_io() const {
    auto lock = resident.lock();
    return direct_io_requested;
  }
  void set_sender_chunk_rows(int64_t rows) {
    auto lock = resident.lock();
    if (rows < 0) throw std::invalid_argument("sender_chunk_rows must be nonnegative");
    DeviceGuard guard(device);
    if (rows == native->sender_chunk_rows()) return;
    resident.finish();
    native->set_sender_chunk_rows(rows);
  }
  int64_t sender_chunk_rows() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->sender_chunk_rows();
  }
  void set_tile_rows(int64_t rows) {
    auto lock = resident.lock();
    if (rows < 0) throw std::invalid_argument("tile_rows must be nonnegative");
    if (rows && !plan_enabled()) throw std::invalid_argument("HIP receiver tiling requires TM_PLAN enabled");
    DeviceGuard guard(device);
    resident.finish();
    native->set_tile_rows(rows);
    native->set_keep_tiles(native->keep_tiles());  // a different tile size needs a fresh keep estimate
  }
  int64_t tile_rows() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->tile_rows();
  }
  void set_auto_tile(bool enabled) {
    if (enabled && !plan_enabled()) throw std::invalid_argument("automatic HIP tiling requires TM_PLAN enabled");
    update_plan(&Native::set_auto_tile, enabled);
  }
  bool auto_tile() const { return plan_setting(&Native::auto_tile); }
  void set_regrow_tiles(bool enabled) { update_plan(&Native::set_regrow_tiles, enabled); }
  bool regrow_tiles() const { return plan_setting(&Native::regrow_tiles); }
  void set_reserve_external(int64_t bytes) {
    if (bytes < 0) throw std::invalid_argument("reserve_external must be nonnegative");
    update_plan(&Native::set_reserve_external, bytes);
  }
  int64_t reserve_external() const { return plan_setting(&Native::reserve_external); }
  void set_tile_host_keep(int mode) {
    if (mode < -1 || mode > 1) throw std::invalid_argument("tile_host_keep must be -1, 0 or 1");
    update_plan(&Native::set_tile_host_keep, mode);
  }
  int tile_host_keep() const { return plan_setting(&Native::tile_host_keep); }
  void set_host_offload(int mode) {
    if (mode < -1 || mode > 1) throw std::invalid_argument("host_offload must be -1, 0 or 1");
    update_plan(&Native::set_host_offload, mode);
  }
  int host_offload() const { return plan_setting(&Native::host_offload); }
  bool host_offload_active() const { return plan_setting(&Native::host_offload_active); }
  void set_keep_tiles(int mode) {
    auto lock = resident.lock();
    if (mode < -1 || mode > 1) throw std::invalid_argument("keep_tiles must be -1, 0 or 1");
    DeviceGuard guard(device);
    resident.finish();
    native->set_keep_tiles(mode);
  }
  int keep_tiles() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->keep_tiles();
  }
  void set_lazy_tile_lists(int mode) {
    auto lock = resident.lock();
    if (mode < 0 || mode > 1)
      throw std::invalid_argument("HIP lazy_tile_lists supports explicit 0 or 1; automatic policy is not qualified");
    DeviceGuard guard(device);
    resident.finish();
    native->set_lazy_tile_lists(mode);
    native->set_keep_tiles(native->keep_tiles());
  }
  int lazy_tile_lists() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->lazy_tile_lists();
  }
  bool tile_lists_lazy() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->tile_lists_lazy();
  }
  void set_input(int id, const double* data, size_t size, bool per_system) {
    auto lock = resident.lock();
    check_value_id(id);
    if (size > size_t(std::numeric_limits<int64_t>::max()))
      throw std::overflow_error("HIP input size exceeds int64");
    if (size && !data) throw std::invalid_argument("HIP input data must not be null");
    DeviceGuard guard(device);
    resident.finish();
    resident_inputs.erase(id);
    auto& buffer = inputs[id];
    // Growing a buffer frees the old allocation before allocating its replacement.
    // If that fails, a later compute must reject the missing input, never read the
    // freed pointer still cached by the native engine.
    native->set_input_ptr(id, 0, 0, per_system);
    buffer.upload(data, size);
    native->set_input_ptr(id, uintptr_t(buffer.p), int64_t(size), per_system);
  }
  int64_t halo_width() const { return plan_setting(&Native::halo_width); }

  void set_owned_rows(int64_t owned, int64_t total) {
    auto lock = resident.lock();
    change_ownership(owned, total);
  }

  void set_halo(const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
                uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
                std::function<void(int, int64_t)> callback, uintptr_t user) {
    auto lock = resident.lock();
    if (halo.active()) throw std::runtime_error("clear the HIP halo before replacing it");
    if (owned_rows < 0 || graph_n <= 0 || graph_kind != 3 || prepared_serial != graph_serial || owned_total != graph_n)
      throw std::invalid_argument("HIP halo needs set_owned_rows and a matching prepared graph");
    if (input_systems) throw std::invalid_argument("HIP halo exchange supports short-range models only");
    if (!callback) throw std::invalid_argument("HIP halo requires an exchange callback");
    DeviceGuard guard(device);
    auto caller = resident.caller(user);
    resident.finish();
    const auto checked = check_halo<Feature>(resident, caller, owned_rows, owned_total, send_off, send_idx,
                                             recv_off, recv_idx, sendbuf, recvbuf, capacity);
    // Keep clear_halo() available if cleanup itself cannot finish.
    halo = checked;
    try {
      native->set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, capacity, std::move(callback), user);
    } catch (...) {
      resident.drain_before_release(caller);
      native->clear_halo();
      halo = {};
      throw;
    }
  }

  void clear_halo() {
    auto lock = resident.lock();
    if (!halo.active()) return;
    DeviceGuard guard(device);
    resident.finish();  // both the external buffers and the callback may be released on return
    native->clear_halo();
    halo = {};
  }

  void release_workspace() {
    auto lock = resident.lock();
    if (halo.active()) throw std::runtime_error("clear the HIP halo before releasing workspace");
    host_topology_serial = -1;
    DeviceGuard guard(device);
    resident.finish();
    output_rows = -1;
    reverse_pairs.release();
    native->release_workspace();
    // The automatic chooser caches fixed-size calls. Releasing workspace after
    // an allocation failure must reconsider changed external memory pressure.
    if (native->auto_checkpoint() == -1) native->set_auto_checkpoint(-1);
    native->set_keep_tiles(native->keep_tiles());
    native->set_auto_tile(native->auto_tile());
    // Keep input allocations: cached per-system embeddings are not re-sent by Python.
    pos.release(); shifts.release(); energy.release(); forces.release(); virial.release(); node_energy.release();
    readback.release();
    species.release(); system.release(); sender.release(); receiver.release();
  }
  std::map<std::string, int64_t> memory_report() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    auto report = native->memory_report();
    size_t bytes = pos.bytes() + shifts.bytes() + energy.bytes() + forces.bytes() + virial.bytes() +
                   node_energy.bytes() + readback.bytes() + species.bytes() + system.bytes() + sender.bytes() + receiver.bytes();
    for (const auto& entry : inputs) bytes += entry.second.bytes();
    report["host staging device buffers"] = int64_t(bytes);
    report["halo_buffer_bytes"] = int64_t(halo.send.bytes + halo.recv.bytes);
    report["hip_reverse_host_bytes"] = reverse_pairs.bytes();
    report["hip_reverse_checks"] = reverse_pairs.checks;
    report["hip_reverse_sorts"] = reverse_pairs.sorts;
    report["hip_reverse_rejected"] = reverse_pairs.rejected;
    report["tile_keep_fallbacks"] = tile_keep_fallbacks;
    report["tile_keep_fallback_active"] = tile_keep_fallback_active ? 1 : 0;
    return report;
  }

  void compute(int64_t N, int64_t E, int64_t S, const double* x, const int32_t* sp, const int32_t* sy,
               const int32_t* sn, const int32_t* rc, const double* sh, int64_t version, bool want_forces,
               bool want_virial, double* en, double* fo, double* vi, double* ne) {
    auto lock = resident.lock();
    if (owned_rows >= 0) change_ownership(-1, -1);
    const auto previous_topology_serial = host_topology_serial;
    host_topology_serial = -1;  // Every exceptional exit fails closed, including validation.
    begin_call(S);
    tile_keep_fallback_active = false;
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (N < 0 || N > maximum || E < 0 || E > maximum || S < 0 || S > maximum || (N && !S))
      throw std::invalid_argument("HIP graph counts must be nonnegative and fit int32, with systems for every atom");
    if ((N && (!x || !sp || !sy)) || (E && (!sn || !rc || !sh)) || (S && !en) ||
        (want_forces && N && !fo) || (want_virial && S && !vi))
      throw std::invalid_argument("HIP compute requires non-null input and requested output arrays");
    DeviceGuard guard(device);
    resident.finish();
    last_empty = !N;
    if (!N) {
      if (E) throw std::invalid_argument("an empty HIP graph cannot contain edges");
      output_rows = 0;
      output_systems = S;
      // Several generic node operations assume at least one launch block. The
      // empty sum is exactly zero and needs no device work or graph-cache change.
      if (S) {
        std::fill_n(en, size_t(S), 0.0);
        if (want_virial) std::fill_n(vi, size_t(S) * 9, 0.0);
      }
      return;
    }
    native->set_static_io(false);
    version = mapped_version(1, N, E, S, version);
    if (try_reverse)
      native->set_host_symmetric((want_forces || want_virial) && reverse_pairs.check(version, N, E, sn, rc, sh));
    try {
      upload(pos, x, size_t(N) * 3);
      if (previous_topology_serial != version) {
        // A nonnegative graph version promises immutable topology values, not
        // host pointer identity. Neighbor-list reuse may return fresh arrays.
        upload(species, sp, size_t(N));
        upload(system, sy, size_t(N));
        upload(sender, sn, size_t(E));
        upload(receiver, rc, size_t(E));
      }
      upload(shifts, sh, size_t(E) * 3);
      energy.ensure(size_t(S));
      if (want_forces) forces.ensure(size_t(N) * 3);
      if (want_virial) virial.ensure(size_t(S) * 9);
      if (ne) node_energy.ensure(size_t(N));
      auto evaluate = [&] {
        native->compute(N, E, S, uintptr_t(pos.p), uintptr_t(species.p), uintptr_t(system.p), uintptr_t(sender.p),
                        uintptr_t(receiver.p), uintptr_t(shifts.p), version, want_forces, want_virial,
                        uintptr_t(energy.p), want_forces ? uintptr_t(forces.p) : 0,
                        want_virial ? uintptr_t(virial.p) : 0, ne ? uintptr_t(node_energy.p) : 0,
                        uintptr_t(stream.handle));
      };
      try {
        evaluate();
      } catch (const OutOfMemory&) {
        // Only automatic retention may fall back. Explicit keep remains an
        // observable typed failure, and replay cannot shrink full-graph exact weights.
        const auto rows = native->tile_rows();
        if (native->keep_tiles() != -1 || !(rows > 0 ? rows < N : native->auto_tile())) throw;
        ++tile_keep_fallbacks;
        native->release_workspace();
        if (native->auto_checkpoint() == -1) native->set_auto_checkpoint(-1);
        native->set_keep_tiles(0);
        try {
          evaluate();
        } catch (...) {
          native->set_keep_tiles(-1);
          throw;
        }
        native->set_keep_tiles(-1);
        tile_keep_fallback_active = true;
      }
      native->check_geometry();
      download(energy, en, size_t(S));
      if (want_forces) download(forces, fo, size_t(N) * 3);
      if (want_virial) download(virial, vi, size_t(S) * 9);
      if (ne) download(node_energy, ne, size_t(N));
      check_hip(hipStreamSynchronize(stream.handle), "hipStreamSynchronize");
      host_topology_serial = version;
      output_rows = N;
      output_systems = S;
    } catch (...) {
      // No asynchronous access to NumPy memory may outlive this binding call.
      graph_kind = 0;
      resident.drain_before_release(stream.handle);
      throw;
    }
  }

  void wait_stream(uintptr_t stream_ptr) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.wait(resident.caller(stream_ptr));
  }
  void record_stream(uintptr_t stream_ptr) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.record(resident.caller(stream_ptr));
  }
  void synchronize() {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.finish();
  }
  void check_geometry() {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.finish();
    try {
      if (!last_empty) native->check_geometry();
    } catch (...) {
      host_topology_serial = -1;
      output_rows = -1;
      throw;
    }
  }
  void set_input_ptr(int id, uintptr_t pointer, int64_t n, bool per_system) {
    auto lock = resident.lock();
    check_value_id(id);
    if (n < 0 || uint64_t(n) > SIZE_MAX / sizeof(double)) throw std::invalid_argument("invalid HIP input size");
    DeviceGuard guard(device);
    // Fail closed before validating a replacement, just like set_input's growth path.
    native->set_input_ptr(id, 0, 0, per_system);
    resident_inputs.erase(id);
    auto span = device_span(pointer, size_t(n) * sizeof(double), alignof(double), device);
    native->set_input_ptr(id, pointer, n, per_system);
    resident_inputs[id] = span;
  }
  void set_regen_edges(int mode) {
    if (mode != 0 && mode != 1) throw std::invalid_argument("HIP regen_edges must be 0 or 1");
    auto lock = resident.lock();
    if (halo.active()) throw std::runtime_error("clear the HIP halo before changing edge regeneration");
    DeviceGuard guard(device);
    if (mode == native->regen_edges()) return;
    resident.finish();
    native->set_regen_edges(mode);
    if (!mode && cell_serial == graph_serial) {
      // A tiled call may already have dropped the graph's stored edge arrays.
      graph_kind = 0;
      prepared_version = prepared_serial = -1;
    }
  }
  int regen_edges() const { return plan_setting(&Native::regen_edges); }

  // The private entry point takes the search tensors checked by _hip_counts.py.
  // Either attach the matching list to a stored graph or build and attach atomically.
  void prepare_cells(int64_t N, int64_t E, int64_t S, uintptr_t sp, uintptr_t sy, uintptr_t degrees,
                     uintptr_t system64, uintptr_t table, uintptr_t bin, uintptr_t wrap, uintptr_t xw,
                     uintptr_t order, uintptr_t starts, int64_t length, double cutoff, bool self_interaction,
                     int64_t receivers, int64_t version, uintptr_t stream_ptr) {
    auto lock = resident.lock();
    counts(N, E, S);
    if (!N || !E || N >= INT32_MAX || E >= INT32_MAX || S >= INT32_MAX || length <= 1 ||
        length >= INT32_MAX || version < 0 || !std::isfinite(cutoff) || cutoff <= 0)
      throw std::invalid_argument("HIP regeneration needs positive graph sizes below INT32_MAX and a valid cutoff");
    if (halo.active()) throw std::runtime_error("clear the HIP halo before installing a cell list");
    if (receivers != (owned_rows < 0 ? N : owned_rows) || (owned_rows >= 0 && N != owned_total))
      throw std::invalid_argument("HIP cell-list receivers disagree with the owned rows");
    DeviceGuard guard(device);
    auto stream = resident.caller(stream_ptr);
    if (!native->regen_edges()) throw std::invalid_argument("set HIP regen_edges to 1 before using a cell list");
    if (degrees) {
      device_span(sp, size_t(N) * 4, 4, device);
      device_span(sy, size_t(N) * 4, 4, device);
      device_span(degrees, size_t(N) * 8, 8, device);
    } else if (sp || sy || prepared_version != version || prepared_serial != graph_serial || graph_kind != 3 ||
               graph_n != N || graph_e != E || graph_s != S || cell_serial == graph_serial) {
      throw std::invalid_argument("HIP cell list requires a matching prepared graph without an existing cell list");
    }
    device_span(system64, size_t(N) * 8, 8, device);
    device_span(table, size_t(S) * 240, 8, device);  // NlSys layout, statically checked in the search
    device_span(bin, size_t(N) * 8, 8, device);
    device_span(wrap, size_t(N) * 12, 4, device);
    device_span(xw, size_t(N) * 24, 8, device);
    device_span(order, size_t(N) * 8, 8, device);
    device_span(starts, size_t(length) * 8, 8, device);
    resident.wait(stream);
    host_topology_serial = output_rows = -1;
    prepared_version = prepared_serial = -1;
    try {
      if (degrees) {
        graph_kind = 0;
        auto serial = mapped_version(3, N, E, S, version);
        native->prepare_graph_counts(N, E, S, sp, sy, degrees, serial, stream_ptr, 0);
      }
      native->set_cell_list(N, S, 0, system64, table, bin, wrap, xw, order, starts, length, cutoff,
                            self_interaction, stream_ptr);
      resident.record(stream);
      prepared_version = version;
      prepared_serial = cell_serial = graph_serial;
    } catch (...) {
      graph_kind = 0;
      resident.drain_failed(stream);
      throw;
    }
  }

  void prepare_graph(int64_t N, int64_t E, int64_t S, uintptr_t sp, uintptr_t sy, uintptr_t sn,
                     uintptr_t rc, uintptr_t shifts, int64_t version, uintptr_t stream_ptr) {
    auto lock = resident.lock();
    host_topology_serial = -1;
    output_rows = -1;
    counts(N, E, S);
    if (version < 0) throw std::invalid_argument("HIP prepare_graph needs a nonnegative version");
    if (halo.active()) throw std::runtime_error("clear the HIP halo before replacing its graph");
    if (owned_rows >= 0 && (N != owned_total || (!owned_rows && E)))
      throw std::invalid_argument("HIP graph incompatible with owned rows");
    DeviceGuard guard(device);
    auto stream = resident.caller(stream_ptr);
    device_span(sp, size_t(N) * 4, 4, device);
    device_span(sy, size_t(N) * 4, 4, device);
    device_span(sn, size_t(E) * 4, 4, device);
    device_span(rc, size_t(E) * 4, 4, device);
    device_span(shifts, size_t(E) * 12, 4, device);
    resident.wait(stream);
    prepared_version = prepared_serial = -1;
    // Every explicit preparation replaces topology, even if the public version is reused.
    graph_kind = 0;
    auto serial = mapped_version(3, N, E, S, version);
    try {
      native->prepare_graph(N, E, S, sp, sy, sn, rc, shifts, serial, stream_ptr);
      resident.record(stream);
      prepared_version = version;
      prepared_serial = serial;
    } catch (...) {
      graph_kind = 0;
      resident.drain_failed(stream);
      throw;
    }
  }
  void compute_ptr(int64_t N, int64_t E, int64_t S, uintptr_t x, uintptr_t sp, uintptr_t sy,
                   uintptr_t sn, uintptr_t rc, uintptr_t shifts, int64_t version, bool want_forces,
                   bool want_virial, uintptr_t en, uintptr_t fo, uintptr_t vi, uintptr_t ne,
                   uintptr_t stream_ptr, uintptr_t cells = 0) {
    auto lock = resident.lock();
    host_topology_serial = -1;
    begin_call(S);
    tile_keep_fallback_active = false;
    counts(N, E, S);
    DeviceGuard guard(device);
    auto stream = resident.caller(stream_ptr);
    const bool owned = cells && !sn && !rc && !shifts;
    if (owned_rows >= 0 && !owned) change_ownership(-1, -1);
    if (owned_rows >= 0 && owned_rows < owned_total && !halo.active())
      throw std::invalid_argument("HIP domain inference requires its prepared graph and halo");
    if (owned && (prepared_version != version || prepared_serial != graph_serial || graph_kind != 3 ||
                  N != graph_n || E != graph_e || S != graph_s))
      throw std::invalid_argument("HIP prepared graph version or dimensions changed");
    std::vector<DeviceSpan> reads{device_span(x, size_t(N) * 24, 8, device),
                                device_span(sp, size_t(N) * 4, 4, device),
                                device_span(sy, size_t(N) * 4, 4, device)};
    if (!owned) {
      reads.push_back(device_span(sn, size_t(E) * 4, 4, device));
      reads.push_back(device_span(rc, size_t(E) * 4, 4, device));
      reads.push_back(device_span(shifts, size_t(E) * (cells ? 12 : 24), cells ? 4 : 8, device));
    }
    if (cells) reads.push_back(device_span(cells, size_t(S) * 72, 8, device));
    for (const auto& [id, span] : resident_inputs)
      reads.push_back(device_span(span.pointer, span.bytes, 8, device));
    // Also protect host-uploaded embedding rows from output aliases.
    for (const auto& [id, buffer] : inputs) reads.push_back({uintptr_t(buffer.p), buffer.bytes()});
    std::vector<DeviceSpan> writes{device_span(en, size_t(S) * 8, 8, device)};
    if (want_forces) writes.push_back(device_span(fo, size_t(N) * 24, 8, device));
    if (want_virial) writes.push_back(device_span(vi, size_t(S) * 72, 8, device));
    if (ne) writes.push_back(device_span(ne, size_t(N) * 8, 8, device));
    if (halo.active()) {
      for (auto span : reads) halo.check_disjoint(span);
      for (auto span : writes) halo.check_disjoint(span);
    }
    for (size_t i = 0; i < writes.size(); ++i) {
      for (auto input : reads) if (overlaps(writes[i], input)) throw std::invalid_argument("HIP output aliases an input");
      for (size_t j = 0; j < i; ++j)
        if (overlaps(writes[i], writes[j])) throw std::invalid_argument("HIP outputs overlap");
    }
    resident.wait(stream);
    try {
      last_empty = !N;
      if (!N) {
        for (auto output : writes)
          if (output.bytes) check_hip(hipMemsetAsync(reinterpret_cast<void*>(output.pointer), 0, output.bytes, stream),
                                     "hipMemsetAsync empty outputs");
      } else {
        auto serial = owned ? prepared_serial : mapped_version(cells ? 4 : 2, N, E, S, version);
        if (try_reverse) native->set_host_symmetric(false);  // No host proof for borrowed device arrays.
        native->set_static_io(direct_io_requested);
        native->set_image_cells(cells);
        native->compute(N, E, S, x, sp, sy, sn, rc, shifts, serial, want_forces, want_virial,
                        en, fo, vi, ne, stream_ptr);
        native->set_image_cells(0);
      }
      resident.record(stream);
      output_rows = N;
      output_systems = S;
    } catch (...) {
      native->set_image_cells(0);
      graph_kind = 0;
      resident.drain_failed(stream);
      throw;
    }
  }

 private:
  // A non-domain call can replace an idle domain graph between evaluations.
  // The caller holds the resident lock, including during setup and teardown.
  void change_ownership(int64_t owned, int64_t total) {
    if (halo.active()) throw std::runtime_error("clear the HIP halo before changing owned rows");
    if (!(owned == -1 && total == -1) && (owned < 0 || owned > total || total > INT32_MAX))
      throw std::invalid_argument("HIP owned rows require 0 <= owned <= total <= INT32_MAX or (-1, -1)");
    if (owned_rows == owned && owned_total == total) return;
    DeviceGuard guard(device);
    resident.finish();
    native->set_owned_rows(owned, total);
    owned_rows = owned;
    owned_total = total;
    // The permutation changes when the owned prefix changes, even at the same public graph version.
    graph_kind = 0;
    prepared_serial = prepared_version = host_topology_serial = -1;
    output_rows = -1;
  }

  // A plan setter can drop captured work or invalidate the addresses of arena values.
  // Wait for borrowed streams under the same per-engine lock as compute_ptr.
  template <class T>
  void update_plan(void (Native::*setter)(T), T value) {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    resident.finish();
    ((*native).*setter)(value);
  }
  template <class T>
  T plan_setting(T (Native::*getter)() const) const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return ((*native).*getter)();
  }

  // Invalidate readback before validating a replacement graph or starting
  // any compute. The empty-graph fast paths never enter the native engine.
  void begin_call(int64_t S) {
    output_rows = -1;
    if (input_systems && *input_systems != S)
      throw std::invalid_argument("HIP compute: polar inputs must match the number of systems");
  }
  std::pair<size_t, size_t> shape(int id, const std::vector<int>& cols) const {
    check_value_id(id);
    if (output_rows < 0) throw std::runtime_error("HIP node_output: no completed call");
    if (std::find(outputs.begin(), outputs.end(), id) == outputs.end())
      throw std::invalid_argument("HIP node_output: register the value with add_output first");
    const int64_t width = native->value_width(id);
    for (int c : cols)
      if (c < 0 || c >= width) throw std::invalid_argument("HIP node_output: column out of range");
    if (width < 0) throw std::overflow_error("invalid HIP node width");
    const size_t w = cols.empty() ? size_t(width) : cols.size();
    if (w && size_t(output_rows) > SIZE_MAX / sizeof(double) / w)
      throw std::overflow_error("HIP node output exceeds size_t");
    return {size_t(output_rows), w};
  }
  template <class Work>
  void on_stream(uintptr_t user, Work work) {
    auto stream = resident.caller(user);
    resident.wait(stream);
    try {
      work();
      resident.record(stream);
    } catch (...) {
      resident.drain_failed(stream);
      throw;
    }
  }
  static bool plan_enabled() {
    static const bool enabled = [] {
      const char* value = std::getenv("TM_PLAN");
      return !(value && std::string(value) == "0");
    }();
    return enabled;
  }
  static void counts(int64_t N, int64_t E, int64_t S) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (N < 0 || E < 0 || S < 0 || N > maximum || E > maximum || S > maximum || (N && !S) || (!N && E))
      throw std::invalid_argument("HIP graph counts must fit int32 and describe a valid empty/nonempty graph");
  }
  int64_t mapped_version(int kind, int64_t N, int64_t E, int64_t S, int64_t version) {
    if (kind != graph_kind || version < 0 || version != graph_version || N != graph_n || E != graph_e || S != graph_s) {
      if (graph_serial == INT64_MAX) throw std::overflow_error("HIP graph generation exhausted");
      ++graph_serial;
      graph_kind = kind;
      graph_version = version;
      graph_n = N; graph_e = E; graph_s = S;
    }
    return graph_serial;
  }
  void check_value_id(int id) const {
    if (id < 0 || id >= n_values) throw std::out_of_range("HIP value id out of range");
  }
  template <class T>
  void upload(DeviceBuffer<T>& buffer, const T* data, size_t count) {
    buffer.ensure(count);
    if (count) check_hip(hipMemcpyAsync(buffer.p, data, count * sizeof(T), hipMemcpyHostToDevice, stream.handle),
                         "hipMemcpyAsync upload");
  }
  template <class T>
  void download(const DeviceBuffer<T>& buffer, T* data, size_t count) {
    if (count) check_hip(hipMemcpyAsync(data, buffer.p, count * sizeof(T), hipMemcpyDeviceToHost, stream.handle),
                         "hipMemcpyAsync download");
  }
};

}  // namespace turbomace::hip_detail

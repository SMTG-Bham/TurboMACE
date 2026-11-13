#pragma once

// Synchronous host-array boundary around the native, device-resident HIP engine.
// Host neighbour construction is explicit. Every inference op runs on the GPU;
// staging buffers, graph metadata and the native arena are reused between calls.
#include "hip_resources.hpp"
#include "hip_resident.hpp"
#include "turbomace/hip_native_engine.hpp"

#include <map>
#include <memory>
#include <cmath>
#include <algorithm>
#include <limits>

namespace turbomace::hip_detail {

template <class Native>
class HostEngine {
 public:
  const int device;
  const int n_values;
  Stream stream;
  std::unique_ptr<Native> native;
  DeviceBuffer<double> pos, shifts, energy, forces, virial, node_energy;
  DeviceBuffer<int32_t> species, system, sender, receiver;
  std::map<int, DeviceBuffer<double>> inputs;
  int64_t tile_keep_fallbacks = 0;
  bool tile_keep_fallback_active = false;
  std::map<int, DeviceSpan> resident_inputs;
  // Destroyed first: wait for borrowed-stream work before any engine buffers.
  mutable ResidentState resident;
  int64_t graph_serial = 0, graph_version = -1, graph_n = -1, graph_e = -1, graph_s = -1;
  int graph_kind = 0;
  int64_t prepared_version = -1, prepared_serial = -1;
  // Owned staging copies, valid only after a successful synchronous host call.
  int64_t host_topology_serial = -1;
  bool last_empty = false;

  HostEngine(int nv, int ne, int lmax, double cutoff, int owner)
      : device(owner), n_values(nv), stream(owner), resident(owner) {
    if (nv < 3 || ne <= 0 || lmax < 0 || !std::isfinite(cutoff) || cutoff <= 0)
      throw std::invalid_argument("invalid HIP engine dimensions or cutoff");
    DeviceGuard guard(device);
    hipDeviceProp_t properties{};
    check_hip(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
    if (properties.warpSize != 32 && properties.warpSize != 64)
      throw std::runtime_error("HIP engine requires wave32 or wave64");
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
    auto lock = resident.lock();
    if (enabled) throw std::invalid_argument("automatic HIP tiling is not qualified; select tile_rows explicitly");
    DeviceGuard guard(device);
    resident.finish();
    native->set_auto_tile(false);
  }
  bool auto_tile() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    return native->auto_tile();
  }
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
  void release_workspace() {
    auto lock = resident.lock();
    host_topology_serial = -1;
    DeviceGuard guard(device);
    resident.finish();
    native->release_workspace();
    // The automatic chooser caches fixed-size calls. Releasing workspace after
    // an allocation failure must reconsider changed external memory pressure.
    if (native->auto_checkpoint() == -1) native->set_auto_checkpoint(-1);
    native->set_keep_tiles(native->keep_tiles());
    native->set_auto_tile(false);
    // Keep input allocations: cached per-system embeddings are not re-sent by Python.
    pos.release(); shifts.release(); energy.release(); forces.release(); virial.release(); node_energy.release();
    species.release(); system.release(); sender.release(); receiver.release();
  }
  std::map<std::string, int64_t> memory_report() const {
    auto lock = resident.lock();
    DeviceGuard guard(device);
    auto report = native->memory_report();
    size_t bytes = pos.bytes() + shifts.bytes() + energy.bytes() + forces.bytes() + virial.bytes() +
                   node_energy.bytes() + species.bytes() + system.bytes() + sender.bytes() + receiver.bytes();
    for (const auto& entry : inputs) bytes += entry.second.bytes();
    report["host staging device buffers"] = int64_t(bytes);
    report["tile_keep_fallbacks"] = tile_keep_fallbacks;
    report["tile_keep_fallback_active"] = tile_keep_fallback_active ? 1 : 0;
    return report;
  }

  void compute(int64_t N, int64_t E, int64_t S, const double* x, const int32_t* sp, const int32_t* sy,
               const int32_t* sn, const int32_t* rc, const double* sh, int64_t version, bool want_forces,
               bool want_virial, double* en, double* fo, double* vi, double* ne) {
    auto lock = resident.lock();
    const auto previous_topology_serial = host_topology_serial;
    host_topology_serial = -1;  // Every exceptional exit fails closed, including validation.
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
      // Several generic node operations assume at least one launch block. The
      // empty sum is exactly zero and needs no device work or graph-cache change.
      if (S) {
        std::fill_n(en, size_t(S), 0.0);
        if (want_virial) std::fill_n(vi, size_t(S) * 9, 0.0);
      }
      return;
    }
    version = mapped_version(1, N, E, S, version);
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
        if (!(native->tile_rows() > 0 && native->tile_rows() < N && native->keep_tiles() == -1)) throw;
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
    } catch (...) {
      // No asynchronous access to NumPy memory may outlive this binding call.
      (void)hipStreamSynchronize(stream.handle);
      graph_kind = 0;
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
  void prepare_graph(int64_t N, int64_t E, int64_t S, uintptr_t sp, uintptr_t sy, uintptr_t sn,
                     uintptr_t rc, uintptr_t shifts, int64_t version, uintptr_t stream_ptr) {
    auto lock = resident.lock();
    host_topology_serial = -1;
    counts(N, E, S);
    if (version < 0) throw std::invalid_argument("HIP prepare_graph needs a nonnegative version");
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
      (void)hipStreamSynchronize(stream);
      graph_kind = 0;
      throw;
    }
  }
  void compute_ptr(int64_t N, int64_t E, int64_t S, uintptr_t x, uintptr_t sp, uintptr_t sy,
                   uintptr_t sn, uintptr_t rc, uintptr_t shifts, int64_t version, bool want_forces,
                   bool want_virial, uintptr_t en, uintptr_t fo, uintptr_t vi, uintptr_t ne,
                   uintptr_t stream_ptr, uintptr_t cells = 0) {
    auto lock = resident.lock();
    host_topology_serial = -1;
    tile_keep_fallback_active = false;
    counts(N, E, S);
    DeviceGuard guard(device);
    auto stream = resident.caller(stream_ptr);
    const bool owned = cells && !sn && !rc && !shifts;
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
        native->set_image_cells(cells);
        native->compute(N, E, S, x, sp, sy, sn, rc, shifts, serial, want_forces, want_virial,
                        en, fo, vi, ne, stream_ptr);
        native->set_image_cells(0);
      }
      resident.record(stream);
    } catch (...) {
      native->set_image_cells(0);
      (void)hipStreamSynchronize(stream);
      graph_kind = 0;
      throw;
    }
  }

 private:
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

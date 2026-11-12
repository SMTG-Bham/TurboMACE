#pragma once

// Synchronous host-array boundary around the native, device-resident HIP engine.
// Host neighbour construction is explicit. Every inference op runs on the GPU;
// staging buffers, graph metadata and the native arena are reused between calls.
#include "hip_resources.hpp"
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

  HostEngine(int nv, int ne, int lmax, double cutoff, int owner) : device(owner), n_values(nv), stream(owner) {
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
    check_value_id(out);
    for (int id : in) check_value_id(id);
    DeviceGuard guard(device);
    native->add_op(kind, std::move(in), out, p);
  }
  void set_options(const Options& options) {
    DeviceGuard guard(device);
    native->set_options(options);
  }
  void set_present_elements(const std::vector<int32_t>& elements) {
    DeviceGuard guard(device);
    native->set_present_elements(elements);
  }
  void set_checkpointing(bool enabled) {
    DeviceGuard guard(device);
    native->set_checkpointing(enabled);
  }
  bool checkpointing() const {
    DeviceGuard guard(device);
    return native->checkpointing();
  }
  void set_auto_checkpoint(int mode) {
    DeviceGuard guard(device);
    native->set_auto_checkpoint(mode);
  }
  int auto_checkpoint() const {
    DeviceGuard guard(device);
    return native->auto_checkpoint();
  }
  bool checkpoint_active() const {
    DeviceGuard guard(device);
    return native->checkpoint_active();
  }
  void set_input(int id, const double* data, size_t size, bool per_system) {
    check_value_id(id);
    if (size > size_t(std::numeric_limits<int64_t>::max()))
      throw std::overflow_error("HIP input size exceeds int64");
    if (size && !data) throw std::invalid_argument("HIP input data must not be null");
    DeviceGuard guard(device);
    auto& buffer = inputs[id];
    // Growing a buffer frees the old allocation before allocating its replacement.
    // If that fails, a later compute must reject the missing input, never read the
    // freed pointer still cached by the native engine.
    native->set_input_ptr(id, 0, 0, per_system);
    buffer.upload(data, size);
    native->set_input_ptr(id, uintptr_t(buffer.p), int64_t(size), per_system);
  }
  void release_workspace() {
    DeviceGuard guard(device);
    native->release_workspace();
    // The automatic chooser caches fixed-size calls. Releasing workspace after
    // an allocation failure must reconsider changed external memory pressure.
    if (native->auto_checkpoint() == -1) native->set_auto_checkpoint(-1);
    // Keep input allocations: cached per-system embeddings are not re-sent by Python.
    pos.release(); shifts.release(); energy.release(); forces.release(); virial.release(); node_energy.release();
    species.release(); system.release(); sender.release(); receiver.release();
  }
  std::map<std::string, int64_t> memory_report() const {
    DeviceGuard guard(device);
    auto report = native->memory_report();
    size_t bytes = pos.bytes() + shifts.bytes() + energy.bytes() + forces.bytes() + virial.bytes() +
                   node_energy.bytes() + species.bytes() + system.bytes() + sender.bytes() + receiver.bytes();
    for (const auto& entry : inputs) bytes += entry.second.bytes();
    report["host staging device buffers"] = int64_t(bytes);
    return report;
  }

  void compute(int64_t N, int64_t E, int64_t S, const double* x, const int32_t* sp, const int32_t* sy,
               const int32_t* sn, const int32_t* rc, const double* sh, int64_t version, bool want_forces,
               bool want_virial, double* en, double* fo, double* vi, double* ne) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (N < 0 || N > maximum || E < 0 || E > maximum || S < 0 || S > maximum || (N && !S))
      throw std::invalid_argument("HIP graph counts must be nonnegative and fit int32, with systems for every atom");
    if ((N && (!x || !sp || !sy)) || (E && (!sn || !rc || !sh)) || (S && !en) ||
        (want_forces && N && !fo) || (want_virial && S && !vi))
      throw std::invalid_argument("HIP compute requires non-null input and requested output arrays");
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
    DeviceGuard guard(device);
    try {
      upload(pos, x, size_t(N) * 3);
      upload(species, sp, size_t(N));
      upload(system, sy, size_t(N));
      upload(sender, sn, size_t(E));
      upload(receiver, rc, size_t(E));
      upload(shifts, sh, size_t(E) * 3);
      energy.ensure(size_t(S));
      if (want_forces) forces.ensure(size_t(N) * 3);
      if (want_virial) virial.ensure(size_t(S) * 9);
      if (ne) node_energy.ensure(size_t(N));
      native->compute(N, E, S, uintptr_t(pos.p), uintptr_t(species.p), uintptr_t(system.p), uintptr_t(sender.p),
                      uintptr_t(receiver.p), uintptr_t(shifts.p), version, want_forces, want_virial,
                      uintptr_t(energy.p), want_forces ? uintptr_t(forces.p) : 0,
                      want_virial ? uintptr_t(virial.p) : 0, ne ? uintptr_t(node_energy.p) : 0,
                      uintptr_t(stream.handle));
      native->check_geometry();
      download(energy, en, size_t(S));
      if (want_forces) download(forces, fo, size_t(N) * 3);
      if (want_virial) download(virial, vi, size_t(S) * 9);
      if (ne) download(node_energy, ne, size_t(N));
      check_hip(hipStreamSynchronize(stream.handle), "hipStreamSynchronize");
    } catch (...) {
      // No asynchronous access to NumPy memory may outlive this binding call.
      (void)hipStreamSynchronize(stream.handle);
      throw;
    }
  }

 private:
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

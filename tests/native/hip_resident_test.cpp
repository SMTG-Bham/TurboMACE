// Pointer ownership and queued-work lifetime stand-in, never GPU qualification.
#include <hip/hip_runtime.h>
#include <functional>
#include <map>
#include <vector>

namespace {
std::map<hipStream_t, std::vector<std::function<void()>>> queued;
std::vector<hipStream_t> synchronized;
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(!stream || stream->device == hip_test::current_device);
  synchronized.push_back(stream);
  auto work = std::move(queued[stream]);
  queued[stream].clear();
  for (auto& call : work) call();
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t stream) {
  queued[stream].push_back([=] { std::memcpy(dst, src, bytes); });
  return hipSuccess;
}
#include "hip_host_engine.hpp"

struct ResidentNative {
  uintptr_t input = 0, cells = 0;
  int calls = 0, preparations = 0;
  int allocation_failures = 0;
  int64_t version = -1;
  hipStream_t stream = nullptr;
  int64_t narrow = 0;
  bool recompute = false;
  bool direct = false;
  void set_static_io(bool value) { direct = value; }
  void set_keep_narrow(int64_t value) { assert_drained(); narrow = value; }
  int64_t keep_narrow() const { return narrow; }
  void set_recompute_inputs(bool value) { assert_drained(); recompute = value; }
  bool recompute_inputs() const { return recompute; }
  int64_t rows = 0;
  int keep = -1, lazy = 0;
  void assert_drained() const { if (stream) assert(queued[stream].empty()); }
  void set_tile_rows(int64_t value) { assert_drained(); rows = value; }
  int64_t tile_rows() const { return rows; }
  // Native restore after a queued retry only changes next-call policy. The
  // public control's drain is checked explicitly by the assertions below.
  void set_keep_tiles(int value) { keep = value; }
  int keep_tiles() const { return keep; }
  void set_lazy_tile_lists(int value) { assert_drained(); lazy = value; }
  int lazy_tile_lists() const { return lazy; }
  bool tile_lists_lazy() const { return lazy == 1; }
  void set_auto_tile(bool value) { assert_drained(); assert(!value); }
  bool auto_tile() const { return false; }
  ResidentNative(int, int, int, double, int) {}
  void add_output(int id) { assert(id == 3); }
  int64_t value_width(int) const { return 4; }
  void node_output(int id, uintptr_t out, uintptr_t user, const std::vector<int>& cols) {
    assert(id == 3 && cols.size() == 1);
    queued[reinterpret_cast<hipStream_t>(user)].push_back([=] {
      reinterpret_cast<double*>(out)[0] = 11;
      reinterpret_cast<double*>(out)[1] = 12;
    });
  }
  void system_sums(uintptr_t x, int64_t w, uintptr_t out, uintptr_t user) {
    assert(w == 1);
    queued[reinterpret_cast<hipStream_t>(user)].push_back([=] {
      *reinterpret_cast<double*>(out) = reinterpret_cast<double*>(x)[0] + reinterpret_cast<double*>(x)[1];
    });
  }
  void set_image_cells(uintptr_t value) { cells = value; }
  void set_input_ptr(int, uintptr_t pointer, int64_t, bool) { input = pointer; }
  void set_auto_checkpoint(int) {}
  int auto_checkpoint() const { return 0; }
  void release_workspace() {}
  void check_geometry() { assert(hipStreamSynchronize(stream) == hipSuccess); }
  void prepare_graph(int64_t, int64_t, int64_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                     int64_t serial, uintptr_t stream_ptr) {
    ++preparations;
    version = serial;
    stream = reinterpret_cast<hipStream_t>(stream_ptr);
  }
  void compute(int64_t N, int64_t, int64_t S, uintptr_t x, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
               uintptr_t, int64_t serial, bool forces, bool virial, uintptr_t en, uintptr_t fo,
               uintptr_t vi, uintptr_t ne, uintptr_t stream_ptr) {
    ++calls;
    if (allocation_failures) { --allocation_failures; throw turbomace::hip_detail::OutOfMemory("injected host retention failure"); }
    version = serial;
    stream = reinterpret_cast<hipStream_t>(stream_ptr);
    queued[stream].push_back([=] {
      for (int64_t i = 0; i < S; ++i) reinterpret_cast<double*>(en)[i] = 7;
      if (forces) for (int64_t i = 0; i < 3 * N; ++i) reinterpret_cast<double*>(fo)[i] = reinterpret_cast<double*>(x)[i];
      if (virial) for (int64_t i = 0; i < 9 * S; ++i) reinterpret_cast<double*>(vi)[i] = 8;
      if (ne) for (int64_t i = 0; i < N; ++i) reinterpret_cast<double*>(ne)[i] = 9;
    });
  }
};

int main() {
  using namespace turbomace::hip_detail;
  hip_test::current_device = 0;
  {
    Stream first(0), second(0), foreign(1);
    DeviceBuffer<double> positions, shifts, energy, force, virial, node, cells;
    DeviceBuffer<int32_t> index, images;
    positions.ensure(9); shifts.ensure(6); energy.ensure(1); force.ensure(6);
    virial.ensure(9); node.ensure(2); cells.ensure(9); index.ensure(2); images.ensure(6);
    for (int i = 0; i < 9; ++i) positions.p[i] = i + 1;
    using Engine = HostEngine<ResidentNative>;
    auto call = [&](Engine& e, hipStream_t stream, uintptr_t x = 0, uintptr_t en = 0) {
      e.compute_ptr(2, 2, 1, x ? x : uintptr_t(positions.p), uintptr_t(index.p), uintptr_t(index.p),
                    uintptr_t(index.p), uintptr_t(index.p), uintptr_t(shifts.p), 19, true, true,
                    en ? en : uintptr_t(energy.p), uintptr_t(force.p), uintptr_t(virial.p), uintptr_t(node.p),
                    uintptr_t(stream));
    };
    {
      Engine e(5, 1, 1, 4.0, 0);
      hip_test::inject("hipEventCreateWithFlags", hipErrorOutOfMemory);
      try { call(e, first.handle); assert(false); } catch (const OutOfMemory&) {}
      assert(e.native->calls == 0 && queued[first.handle].empty());
    }
    {
      Engine e(5, 1, 1, 4.0, 0);
      e.add_output(3);
      call(e, first.handle);
      auto read = [&](uintptr_t p, hipStream_t st) { e.node_output_ptr(3, p, uintptr_t(st), {0}); };
      try { read(uintptr_t(energy.p), first.handle); assert(false); } catch (const std::invalid_argument&) {}
      try { read(uintptr_t(node.p), foreign.handle); assert(false); } catch (const std::invalid_argument&) {}
      read(uintptr_t(node.p), second.handle);
      assert(queued[first.handle].empty() && !queued[second.handle].empty());
      try {
        e.system_sums_ptr(uintptr_t(node.p), 1, uintptr_t(node.p), uintptr_t(first.handle));
        assert(false);
      } catch (const std::invalid_argument&) {}
      e.system_sums_ptr(uintptr_t(node.p), 1, uintptr_t(energy.p), uintptr_t(first.handle));
      assert(queued[second.handle].empty() && !queued[first.handle].empty());
      e.synchronize();
      assert(energy.p[0] == 23);
      // A valid interior pointer remains legal, but offsets cannot exceed allocation capacity.
      call(e, first.handle, uintptr_t(positions.p + 3));
      assert(!queued[first.handle].empty());
      e.synchronize();
      assert(force.p[0] == 4 && energy.p[0] == 7 && node.p[0] == 9);
      // Policy changes must finish borrowed-stream work before native plan/cache mutation.
      call(e, first.handle); e.set_keep_narrow(64);
      assert(queued[first.handle].empty() && e.keep_narrow() == 64);
      call(e, second.handle); e.set_recompute_inputs(true);
      assert(queued[second.handle].empty() && e.recompute_inputs());
      call(e, first.handle); e.set_tile_rows(1);
      assert(queued[first.handle].empty() && e.tile_rows() == 1);
      call(e, second.handle); e.set_keep_tiles(0);
      assert(queued[second.handle].empty() && e.keep_tiles() == 0);
      call(e, first.handle); e.set_lazy_tile_lists(1);
      assert(queued[first.handle].empty() && e.tile_lists_lazy());
      call(e, second.handle); e.set_auto_tile(false);
      assert(queued[second.handle].empty() && !e.auto_tile());
      assert(!e.static_io() && !e.native->direct);
      call(e, first.handle); e.set_static_io(true);
      assert(queued[first.handle].empty() && e.static_io() && e.native->direct);
      // Last-call telemetry must not carry a successful host-only retry into resident work.
      e.set_keep_tiles(-1);
      e.native->allocation_failures = 1;
      e.compute(2, 2, 1, positions.p, index.p, index.p, index.p, index.p, shifts.p, 19,
                true, true, energy.p, force.p, virial.p, node.p);
      assert(e.tile_keep_fallback_active && e.tile_keep_fallbacks == 1);
      assert(e.static_io() && !e.native->direct);  // host calls stage
      call(e, first.handle);
      assert(e.native->direct);
      assert(!e.tile_keep_fallback_active && e.tile_keep_fallbacks == 1);
      e.synchronize();
      int before = e.native->calls;
      for (uintptr_t invalid : {uintptr_t(positions.p) + 1, uintptr_t(positions.p + 8), uintptr_t(1)}) {
        try { call(e, first.handle, invalid); assert(false); } catch (const std::exception&) {}
      }
      try { call(e, first.handle, 0, uintptr_t(positions.p)); assert(false); } catch (const std::invalid_argument&) {}
      try { call(e, foreign.handle); assert(false); } catch (const std::invalid_argument&) {}
      DeviceBuffer<double> other(1);
      { DeviceGuard guard(1); other.ensure(9); }
      try { call(e, first.handle, uintptr_t(other.p)); assert(false); } catch (const std::invalid_argument&) {}
      assert(e.native->calls == before);
      e.set_input_ptr(3, uintptr_t(positions.p), 2, false);
      assert(e.native->input != 0);
      try { e.set_input_ptr(3, uintptr_t(other.p), 2, false); assert(false); } catch (const std::invalid_argument&) {}
      assert(e.native->input == 0);  // replacement failure cannot leave the old input pointer live
      call(e, first.handle);
      auto waits = hip_test::event_waits;
      call(e, second.handle);
      assert(hip_test::event_waits == waits + 1 && queued[first.handle].empty());
      e.release_workspace();
      assert(queued[second.handle].empty());

      call(e, first.handle);
      hip_test::inject("hipEventRecord");
      try { call(e, second.handle); assert(false); } catch (const RuntimeError&) {}
      // An old recorded event on first must not stand in for the new failed record on second.
      assert(queued[second.handle].empty() && synchronized.back() == second.handle);
      assert(energy.p[0] == 7);

      e.prepare_graph(2, 2, 1, uintptr_t(index.p), uintptr_t(index.p), uintptr_t(index.p),
                      uintptr_t(index.p), uintptr_t(images.p), 23, uintptr_t(first.handle));
      auto serial = e.native->version;
      e.prepare_graph(2, 2, 1, uintptr_t(index.p), uintptr_t(index.p), uintptr_t(index.p),
                      uintptr_t(index.p), uintptr_t(images.p), 23, uintptr_t(first.handle));
      assert(e.native->version > serial);  // explicit preparation replaces same-version topology
      auto owned = [&](int64_t version, int64_t S) {
        e.compute_ptr(2, 2, S, uintptr_t(positions.p), uintptr_t(index.p), uintptr_t(index.p), 0, 0, 0,
                      version, true, true, uintptr_t(energy.p), uintptr_t(force.p), uintptr_t(virial.p),
                      uintptr_t(node.p), uintptr_t(second.handle), uintptr_t(cells.p));
      };
      owned(23, 1);
      try { owned(24, 1); assert(false); } catch (const std::invalid_argument&) {}
      try { owned(23, 2); assert(false); } catch (const std::invalid_argument&) {}
      call(e, first.handle);  // explicit edges invalidate the engine-owned graph
      try { owned(23, 1); assert(false); } catch (const std::invalid_argument&) {}
      call(e, second.handle);
      // Destructor must finish second before freeing any engine-owned resources.
    }
    assert(queued[first.handle].empty() && queued[second.handle].empty());
    assert(hip_test::events.empty());
    {
      Engine e(5, 1, 1, 4.0, 0);
      // Null stream is the owning device's default stream, not a null work queue.
      call(e, nullptr);
      e.synchronize();
      e.compute_ptr(0, 0, 1, 0, 0, 0, 0, 0, 0, -1, false, true, uintptr_t(energy.p), 0,
                    uintptr_t(virial.p), 0, 0);
      e.check_geometry();
      assert(energy.p[0] == 0 && virial.p[0] == 0);
    }
  }
  assert(hip_test::allocations.empty() && hip_test::streams.empty() && hip_test::events.empty());
}

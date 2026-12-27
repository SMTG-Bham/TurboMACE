// Pointer ownership and queued-work lifetime stand-in, never GPU qualification.
#include <hip/hip_runtime.h>
#include "runtime_fixture.hpp"
#include <functional>
#include <map>
#include <vector>

namespace {
std::map<hipStream_t, std::vector<std::function<void()>>> queued;
std::vector<hipStream_t> synchronized;
int fail_copy_in = 0;
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(!stream || stream->device == hip_test::current_device);
  if (auto result = hip_test::maybe_fail("hipStreamSynchronize"); result != hipSuccess) return result;
  synchronized.push_back(stream);
  auto work = std::move(queued[stream]);
  queued[stream].clear();
  for (auto& call : work) call();
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t stream) {
  if (fail_copy_in && !--fail_copy_in) {
    hip_test::inject("hipStreamSynchronize");
    return hipErrorOutOfMemory;
  }
  queued[stream].push_back([=] { std::memcpy(dst, src, bytes); });
  return hipSuccess;
}
#include "hip_host_engine.hpp"

struct ResidentNative {
  uintptr_t input = 0, cells = 0;
  std::function<void(int, int64_t)> exchange;
  int64_t owned = -1, total = -1;
  bool reject_setup = false;
  int regen = 0, attached = 0;
  void set_regen_edges(int mode) { assert_drained(); regen = mode; }
  int regen_edges() const { return regen; }
  void prepare_graph_counts(int64_t n, int64_t edges, int64_t s, uintptr_t, uintptr_t, uintptr_t degrees,
                            int64_t serial, uintptr_t user, uintptr_t ghost) {
    assert(n == 2 && edges == 2 && s == 1 && degrees && !ghost);
    ++preparations;
    version = serial;
    stream = reinterpret_cast<hipStream_t>(user);
  }
  void set_cell_list(int64_t n, int64_t s, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                     uintptr_t, uintptr_t, uintptr_t, int64_t length, double cutoff, bool self, uintptr_t user) {
    assert(n == 2 && s == 1 && length == 2 && cutoff == 4. && !self && user);
    ++attached;
    if (reject_setup) throw turbomace::hip_detail::OutOfMemory("injected cell copy failure");
  }
  int64_t halo_width() const { return 7; }
  void set_owned_rows(int64_t n, int64_t N) { assert_drained(); owned = n; total = N; }
  void set_halo(const std::vector<int64_t>&, uintptr_t, const std::vector<int64_t>&, uintptr_t, uintptr_t,
                uintptr_t, int64_t, std::function<void(int, int64_t)> cb, uintptr_t user) {
    assert_drained();
    assert(owned == 2 && total == 4 && synchronized.back() == reinterpret_cast<hipStream_t>(user));
    exchange = std::move(cb);
    if (reject_setup) {
      queued[reinterpret_cast<hipStream_t>(user)].push_back([] {});
      hip_test::inject("hipStreamSynchronize");
      throw std::runtime_error("halo setup");
    }
  }
  void clear_halo() { assert_drained(); exchange = {}; }
  std::map<std::string, int64_t> memory_report() const { return {}; }
  template <class... Args> void set_system_inputs(Args...) { assert(false); }
  int calls = 0, preparations = 0;
  int allocation_failures = 0;
  bool fail_after_enqueue = false;
  int64_t version = -1;
  hipStream_t stream = nullptr;
  int64_t narrow = 0;
  bool recompute = false;
  bool direct = false;
  void set_host_symmetric(bool) {}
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
    if (exchange) {
      exchange(0, 1);
      exchange(1, 1);
    }
    if (allocation_failures) { --allocation_failures; throw turbomace::hip_detail::OutOfMemory("injected host retention failure"); }
    version = serial;
    stream = reinterpret_cast<hipStream_t>(stream_ptr);
    queued[stream].push_back([=] {
      for (int64_t i = 0; i < S; ++i) reinterpret_cast<double*>(en)[i] = 7;
      if (forces) for (int64_t i = 0; i < 3 * N; ++i) reinterpret_cast<double*>(fo)[i] = reinterpret_cast<double*>(x)[i];
      if (virial) for (int64_t i = 0; i < 9 * S; ++i) reinterpret_cast<double*>(vi)[i] = 8;
      if (ne) for (int64_t i = 0; i < N; ++i) reinterpret_cast<double*>(ne)[i] = 9;
    });
    if (fail_after_enqueue) {
      fail_after_enqueue = false;
      hip_test::inject("hipStreamSynchronize");
      throw turbomace::hip_detail::OutOfMemory("failed after partial submission");
    }
  }
};

template <class Feature>
void test_halo() {
  using namespace turbomace::hip_detail;
  Stream first(0), second(0), foreign(1);
  HostEngine<ResidentNative, Feature> e(5, 1, 1, 4., 0);
  DeviceBuffer<int32_t> index, sent, received;
  DeviceBuffer<double> xyz, cells, energy;
  DeviceBuffer<Feature> send, recv;
  index.ensure(4); sent.ensure(2); received.ensure(2);
  xyz.ensure(12); cells.ensure(9); energy.ensure(1);
  send.ensure(2); recv.ensure(2);
  auto prepare = [&] {
    e.prepare_graph(4, 0, 1, uintptr_t(index.p), uintptr_t(index.p), 0, 0, 0, 23, uintptr_t(first.handle));
  };
  auto run = [&](uintptr_t out) {
    e.compute_ptr(4, 0, 1, uintptr_t(xyz.p), uintptr_t(index.p), uintptr_t(index.p), 0, 0, 0,
                  23, false, false, out, 0, 0, 0, uintptr_t(first.handle), uintptr_t(cells.p));
  };
  auto ordinary = [&] {
    e.compute_ptr(4, 0, 1, uintptr_t(xyz.p), uintptr_t(index.p), uintptr_t(index.p), 0, 0, 0,
                  24, false, false, uintptr_t(energy.p), 0, 0, 0, uintptr_t(first.handle));
  };
  std::vector<int64_t> so{0, 1, 2}, ro{0, 1, 2};
  sent.p[0] = 0; sent.p[1] = 0;  // shared by two peers
  received.p[0] = 3; received.p[1] = 2;
  std::vector<int> calls;
  bool callback_error = false;
  auto install = [&](int64_t capacity = 2, uintptr_t output = 0, hipStream_t stream = nullptr) {
    e.set_halo(so, uintptr_t(sent.p), ro, uintptr_t(received.p), uintptr_t(send.p),
               output ? output : uintptr_t(recv.p), capacity, [&](int reverse, int64_t width) {
                 assert(width == 1);
                 calls.push_back(reverse);
                 if (callback_error) throw std::runtime_error("transport");
               }, uintptr_t(stream ? stream : second.handle));
  };
  auto invalid = [](auto fn) {
    try { fn(); assert(false); } catch (const std::invalid_argument&) {}
  };
  invalid([&]{ install(); });
  invalid([&]{ e.set_owned_rows(5, 4); });
  assert(e.halo_width() == 7);
  e.set_owned_rows(2, 4);
  prepare();
  invalid([&]{ run(uintptr_t(energy.p)); });
  invalid([&]{ install(1); });  // no column fits
  invalid([&]{ install(3); });  // stated capacity exceeds allocation
  invalid([&]{ install(2, uintptr_t(send.p)); });
  invalid([&]{ install(2, 0, foreign.handle); });
  for (auto bad : {std::vector<int64_t>{}, {1, 1, 2}, {0, 2, 1}, {0, 2}, {0, 2, 2}}) {
    so = bad;
    invalid([&]{ install(); });
  }
  so = {0, 1, 2};
  received.p[0] = 2;
  invalid([&]{ install(); });  // repeated ghost
  received.p[0] = 1;
  invalid([&]{ install(); });  // a receive overwrites an owned row
  received.p[0] = 3;
  // When the second download and then cleanup fail, the first download
  // must finish before the stack-owned send index vector is destroyed.
  fail_copy_in = 2;
  try { install(); assert(false); } catch (const OutOfMemory&) {}
  assert(queued[second.handle].empty() && !e.native->exchange && hipGetLastError() == hipSuccess);
  sent.p[1] = 2;
  invalid([&]{ install(); });  // a ghost cannot be an owner
  queued[second.handle].push_back([&]{ sent.p[1] = 0; });  // validated on the supplied stream
  e.native->reject_setup = true;
  try { install(); assert(false); } catch (const std::runtime_error&) {}
  assert(!e.native->exchange && !e.halo.active() && hipGetLastError() == hipSuccess);
  e.native->reject_setup = false;
  install();
  assert(e.memory_report().at("halo_buffer_bytes") == int64_t(4 * sizeof(Feature)));
  assert(received.p[0] == 3 && received.p[1] == 2);
  invalid([&]{ e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, nullptr); });
  try { prepare(); assert(false); } catch (const std::runtime_error&) {}
  try { e.set_owned_rows(-1, -1); assert(false); } catch (const std::runtime_error&) {}
  try { ordinary(); assert(false); } catch (const std::runtime_error&) {}
  invalid([&]{ run(uintptr_t(send.p)); });
  run(uintptr_t(energy.p));
  assert((calls == std::vector<int>{0, 1}));
  e.clear_halo();
  assert(queued[first.handle].empty() && !e.native->exchange && !e.memory_report().at("halo_buffer_bytes"));
  install();
  callback_error = true;
  try { run(uintptr_t(energy.p)); assert(false); }
  catch (const std::runtime_error& error) { assert(std::string(error.what()) == "transport"); }
  e.clear_halo();
  invalid([&]{ install(); });  // failed calls invalidate the prepared version
  prepare();
  install();
  callback_error = false;
  run(uintptr_t(energy.p));
  e.clear_halo();
  ordinary();
  e.synchronize();
  assert(e.native->owned == -1 && e.native->total == -1);
  invalid([&]{ run(uintptr_t(energy.p)); });
}

void test_cell_list() {
  using namespace turbomace::hip_detail;
  Stream first(0), second(0);
  DeviceBuffer<double> xyz, cells, energy, tab;
  DeviceBuffer<int32_t> ii, wrap;
  DeviceBuffer<int64_t> index;
  xyz.ensure(6); cells.ensure(9); energy.ensure(1); tab.ensure(30);
  ii.ensure(2); wrap.ensure(6); index.ensure(2);
  HostEngine<ResidentNative> e(5, 1, 1, 4., 0);
  auto attach = [&](bool counts, int64_t version = 3, uintptr_t table = 0, int64_t limit = 2) {
    const auto id = uintptr_t(ii.p), idx = uintptr_t(index.p);
    e.prepare_cells(2, 2, 1, counts ? id : 0, counts ? id : 0, counts ? idx : 0, idx, table ? table : uintptr_t(tab.p),
                    idx, uintptr_t(wrap.p), uintptr_t(xyz.p), idx, idx, 2, 4., false, limit, version, uintptr_t(first.handle));
  };
  auto run = [&] {
    e.compute_ptr(2, 2, 1, uintptr_t(xyz.p), uintptr_t(ii.p), uintptr_t(ii.p), 0, 0, 0,
                  3, false, false, uintptr_t(energy.p), 0, 0, 0, uintptr_t(second.handle), uintptr_t(cells.p));
  };
  auto invalid = [](auto fn) {
    try { fn(); assert(false); } catch (const std::invalid_argument&) {}
  };
  invalid([&] { attach(true); });
  invalid([&] { e.set_regen_edges(2); });
  e.set_regen_edges(1);
  invalid([&] { attach(false); });
  invalid([&] { attach(true, -1); });
  invalid([&] { attach(true, 3, uintptr_t(tab.p + tab.n - 29)); });
  invalid([&] { attach(true, 3, 0, 1); });
  assert(!e.native->attached && !e.native->preparations);
  attach(true);
  const auto serial = e.native->version;
  run();
  e.synchronize();
  assert(energy.p[0] == 7 && e.native->attached == 1);
  invalid([&] { attach(false); });
  e.native->reject_setup = true;
  try { attach(true); assert(false); } catch (const OutOfMemory&) {}
  invalid(run);
  e.native->reject_setup = false;
  attach(true);
  assert(e.native->version > serial);
  run();
  e.set_regen_edges(0);
  invalid(run);
  e.set_regen_edges(1);
  e.prepare_graph(2, 2, 1, uintptr_t(ii.p), uintptr_t(ii.p), uintptr_t(ii.p), uintptr_t(ii.p),
                  uintptr_t(wrap.p), 3, uintptr_t(second.handle));
  invalid([&] { attach(false, 4); });
  attach(false);
  run();
  e.synchronize();
  assert(e.native->attached == 4 && e.native->preparations == 4);
}

int main() {
  using namespace turbomace::hip_detail;
  hip_test::current_device = 0;
  test_halo<float>();
  test_halo<double>();
  test_cell_list();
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
      // Both the native call and the first attempt to drain its queued work fail.
      // Synchronising only the event from the previous success would miss second.
      call(e, first.handle);
      e.native->fail_after_enqueue = true;
      try { call(e, second.handle); assert(false); } catch (const RuntimeError&) {}
      assert(!queued[second.handle].empty() && e.graph_kind == 0);
      e.synchronize();
      assert(queued[second.handle].empty() && synchronized.back() == second.handle);
      assert(!e.resident.pending && hipGetLastError() == hipSuccess);
    }
    {
      Engine e(5, 1, 1, 4.0, 0);
      e.native->fail_after_enqueue = true;
      try { call(e, nullptr); assert(false); } catch (const RuntimeError&) {}
      assert(e.resident.unrecorded && !queued[nullptr].empty());
      hip_test::inject("hipStreamSynchronize");
      try { e.release_workspace(); assert(false); } catch (const RuntimeError&) {}
      assert(e.resident.pending && !queued[nullptr].empty());
      call(e, second.handle);  // wait must finish the unrecorded default-stream work first
      assert(queued[nullptr].empty() && !e.resident.unrecorded);
      assert(!queued[second.handle].empty());
    }
    {
      Engine e(5, 1, 1, 4.0, 0);
      call(e, second.handle);
      hip_test::inject("hipStreamSynchronize");
      hip_test::current_device = 1;  // even the error path must select the owner
    }
    assert(hip_test::current_device == 1);
    assert(queued[second.handle].empty() && hip_test::events.empty());
    hip_test::current_device = 0;
    {
      ResidentState state(0);
      hip_test::inject("hipStreamSynchronize", hipErrorIllegalAddress);
      try { state.drain_before_release(first.handle); assert(false); } catch (const ContextLost&) {}
      assert(state.pending && state.unrecorded);  // never retry and mask context loss
    }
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

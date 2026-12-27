// Exercise only host staging/lifetime contracts, not HIP execution or inference.
#include <hip/hip_runtime.h>
#include "runtime_fixture.hpp"

#include <functional>
#include <stdexcept>
#include <vector>

namespace {
std::vector<std::function<void()>> pending;
bool fail_compute = false;
int allocation_failures = 0;
bool roomy = true;
int host_uploads = 0, fail_upload_in = 0;
bool fail_geometry = false;
}

// Deliberately defer host-pointer access until synchronization, so this test can
// detect a boundary returning while a host transfer still owns the user's array.
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind direction, hipStream_t stream) {
  assert(stream && stream->device == hip_test::current_device);
  if (direction == hipMemcpyHostToDevice) {
    ++host_uploads;
    if (fail_upload_in && !--fail_upload_in) return hipErrorOutOfMemory;
  }
  pending.push_back([=] { assert(hipMemcpy(dst, src, bytes, direction) == hipSuccess); });
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(stream && stream->device == hip_test::current_device);
  if (auto error = hip_test::maybe_fail("hipStreamSynchronize"); error != hipSuccess) return error;
  for (auto& copy : pending) copy();
  pending.clear();
  return hipSuccess;
}

#include "hip_host_engine.hpp"

struct BoundaryNative {
  uintptr_t input = 0;
  int64_t input_size = -1;
  int compute_calls = 0;
  bool checkpoint = false;
  int checkpoint_mode = 0, checkpoint_sets = 0;
  int offload = 0, host_keep = 0;
  void set_tile_host_keep(int v) { assert(hip_test::current_device == 0); host_keep = v; }
  int tile_host_keep() const { assert(hip_test::current_device == 0); return host_keep; }
  void set_host_offload(int v) { assert(hip_test::current_device == 0); offload = v; }
  int host_offload() const { assert(hip_test::current_device == 0); return offload; }
  bool host_offload_active() const { return false; }
  int geom_mode = 0, vir_mode = 1;
  void set_tile_geometry(int v) { assert(hip_test::current_device == 0); geom_mode = v; }
  int tile_geometry() const { assert(hip_test::current_device == 0); return geom_mode; }
  bool geometry_tiled() const { return tile_geometry() == 1; }
  void set_node_virial(int v) { assert(hip_test::current_device == 0); vir_mode = v; }
  int node_virial() const { assert(hip_test::current_device == 0); return vir_mode; }
  int64_t narrow = 0;
  bool recompute = false;
  void set_keep_narrow(int64_t v) { assert(hip_test::current_device == 0); narrow = v; }
  int64_t keep_narrow() const { assert(hip_test::current_device == 0); return narrow; }
  void set_recompute_inputs(bool v) { assert(hip_test::current_device == 0); recompute = v; }
  bool recompute_inputs() const { assert(hip_test::current_device == 0); return recompute; }
  int64_t rows = 0, chunk_rows = 0;
  void set_sender_chunk_rows(int64_t v) { assert(hip_test::current_device == 0); chunk_rows = v; }
  int64_t sender_chunk_rows() const { assert(hip_test::current_device == 0); return chunk_rows; }
  int keep_mode = -1, keep_cached = -1, keep_selected = 0, keep_queries = 0, lazy_mode = 0;
  bool automatic_tiles = false, regrow = false;
  int64_t reserve = 0;
  void set_regrow_tiles(bool v) { assert(hip_test::current_device == 0); regrow = v; }
  bool regrow_tiles() const { return regrow; }
  void set_reserve_external(int64_t bytes) { assert(hip_test::current_device == 0); reserve = bytes; }
  int64_t reserve_external() const { return reserve; }
  std::vector<int32_t> last_species, last_sender;
  std::vector<double> last_shifts;
  int64_t input_systems = 0;
  double charge = 0;
  void set_system_inputs(int64_t count, const double*, const double*, const double* q, const double*, const double*) {
    assert(hip_test::current_device == 0);
    input_systems = count;
    charge = q ? q[0] : 0.;
  }
  void add_output(int id) { assert(id == 3); }
  int64_t value_width(int) const { return 4; }
  void node_output(int id, uintptr_t dst, uintptr_t stream, const std::vector<int>& cols) {
    assert(id == 3 && stream && hip_test::current_device == 0);
    pending.push_back([=] {
      for (size_t k = 0; k < cols.size(); ++k) reinterpret_cast<double*>(dst)[k] = 10 + cols[k];
    });
  }
  inline static bool direct = false;
  void set_host_symmetric(bool on) { symmetric = on; }
  bool symmetric = false;
  void set_static_io(bool on) { assert(hip_test::current_device == 0); direct = on; }
  void set_image_cells(uintptr_t) {}
  void set_owned_rows(int64_t n, int64_t N) { assert(n == -1 && N == -1); }
  template <class... Args> void prepare_graph(Args...) {}
  void set_tile_rows(int64_t v) { assert(hip_test::current_device == 0); rows = v; }
  int64_t tile_rows() const { assert(hip_test::current_device == 0); return rows; }
  void set_keep_tiles(int v) { assert(hip_test::current_device == 0); keep_mode = v; keep_cached = -1; }
  int keep_tiles() const { assert(hip_test::current_device == 0); return keep_mode; }
  void set_auto_tile(bool v) { assert(hip_test::current_device == 0); automatic_tiles = v; }
  bool auto_tile() const { assert(hip_test::current_device == 0); return automatic_tiles; }
  void set_lazy_tile_lists(int v) { assert(hip_test::current_device == 0); lazy_mode = v; }
  int lazy_tile_lists() const { assert(hip_test::current_device == 0); return lazy_mode; }
  bool tile_lists_lazy() const { assert(hip_test::current_device == 0); return lazy_mode == 1; }
  std::map<std::string, int64_t> memory_report() const { return {}; }
  BoundaryNative(int, int, int, double, int) {}
  void set_checkpointing(bool enabled) { assert(hip_test::current_device == 0); checkpoint = enabled; }
  bool checkpointing() const { assert(hip_test::current_device == 0); return checkpoint; }
  void set_auto_checkpoint(int mode) {
    assert(hip_test::current_device == 0);
    if (mode < -1 || mode > 1) throw std::invalid_argument("invalid checkpoint mode");
    checkpoint_mode = mode;
    ++checkpoint_sets;
  }
  int auto_checkpoint() const { assert(hip_test::current_device == 0); return checkpoint_mode; }
  bool checkpoint_active() const { assert(hip_test::current_device == 0); return checkpoint; }
  void release_workspace() { assert(hip_test::current_device == 0); }
  void set_input_ptr(int, uintptr_t pointer, int64_t size, bool) { input = pointer; input_size = size; }
  void add_op(const std::string&, std::vector<int>, int, const turbomace::Params&) {}
  void check_geometry() { if (fail_geometry) throw std::invalid_argument("injected geometry failure"); }
  void compute(int64_t n, int64_t e, int64_t s, uintptr_t x, uintptr_t sp, uintptr_t, uintptr_t sn, uintptr_t,
               uintptr_t sh, int64_t, bool want_forces, bool want_virial, uintptr_t en, uintptr_t fo,
               uintptr_t vi, uintptr_t ne, uintptr_t stream) {
    ++compute_calls;
    if (fail_compute) throw std::runtime_error("injected compute failure before input synchronization");
    if (allocation_failures) { --allocation_failures; throw turbomace::hip_detail::OutOfMemory("injected"); }
    if (keep_mode == -1 && keep_cached == -1) { keep_cached = roomy ? 1 : 0; ++keep_queries; }
    keep_selected = keep_mode == -1 ? keep_cached : keep_mode;
    assert(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream)) == hipSuccess);
    last_species.assign(reinterpret_cast<int32_t*>(sp), reinterpret_cast<int32_t*>(sp) + n);
    last_sender.assign(reinterpret_cast<int32_t*>(sn), reinterpret_cast<int32_t*>(sn) + e);
    last_shifts.assign(reinterpret_cast<double*>(sh), reinterpret_cast<double*>(sh) + 3 * e);
    for (int64_t i = 0; i < s; ++i) reinterpret_cast<double*>(en)[i] = 7;
    if (want_forces)
      for (int64_t i = 0; i < 3 * n; ++i) reinterpret_cast<double*>(fo)[i] = reinterpret_cast<double*>(x)[i];
    if (want_virial)
      for (int64_t i = 0; i < 9 * s; ++i) reinterpret_cast<double*>(vi)[i] = 8;
    if (ne)
      for (int64_t i = 0; i < n; ++i) reinterpret_cast<double*>(ne)[i] = 9;
  }
};

int main() {
  using turbomace::hip_detail::HostEngine;
  using turbomace::hip_detail::OutOfMemory;
  hip_test::current_device = 1;
  hip_test::inject("hipFuncGetAttributes", hipErrorNoBinaryForGpu);
  bool rejected = false;
  try { HostEngine<BoundaryNative> engine(5, 1, 1, 4.0, 0); }
  catch (const turbomace::hip_detail::RuntimeError& e) {
    rejected = std::string(e.what()).find("hip:0 (Mock AMD GPU 0, gfx90a)") != std::string::npos;
  }
  assert(rejected && hip_test::current_device == 1 && hip_test::streams.empty());
  assert(hip_test::probed_device == 0 && hip_test::last_error == hipSuccess);
  {
    HostEngine<BoundaryNative> engine(5, 1, 1, 4.0, 0);
    assert(hip_test::current_device == 1);
    assert(!engine.checkpointing() && engine.auto_checkpoint() == 0 && !engine.checkpoint_active());
    assert(hip_test::current_device == 1);
    engine.set_checkpointing(true);
    assert(engine.checkpointing() && engine.checkpoint_active());
    assert(hip_test::current_device == 1);
    for (int mode : {-1, 0, 1}) {
      engine.set_auto_checkpoint(mode);
      assert(engine.auto_checkpoint() == mode && hip_test::current_device == 1);
      const int before = engine.native->checkpoint_sets;
      engine.release_workspace();
      assert(engine.native->checkpoint_sets == before + (mode == -1 ? 1 : 0));
      assert(hip_test::current_device == 1);
    }
    try { engine.set_auto_checkpoint(2); assert(false); } catch (const std::invalid_argument&) {}
    assert(hip_test::current_device == 1 && engine.auto_checkpoint() == 1);
    const double input[] = {1, 2};
    engine.set_input(3, input, 2, false);
    assert(engine.native->input != 0 && engine.native->input_size == 2);
    hip_test::inject("hipMalloc", hipErrorOutOfMemory);
    try { engine.set_input(3, input, 100, false); assert(false); } catch (const OutOfMemory&) {}
    assert(engine.native->input == 0 && engine.native->input_size == 0);
    assert(hip_test::current_device == 1);
    engine.set_input(3, input, 2, false);
    assert(engine.native->input != 0);
    for (int invalid : {-1, 5}) {
      try { engine.set_input(invalid, input, 2, false); assert(false); } catch (const std::out_of_range&) {}
      try { engine.add_op("unused", {invalid}, 3, {}); assert(false); } catch (const std::out_of_range&) {}
    }
    const double x[] = {1, 2, 3}, shifts[] = {0, 0, 0};
    const int32_t indices[] = {0};
    double energy = 0, force[3]{}, virial[9]{}, node = 0;
    assert(!engine.static_io());
    engine.set_static_io(true);
    assert(engine.static_io() && BoundaryNative::direct);
    engine.compute(1, 1, 1, x, indices, indices, indices, indices, shifts, -1, true, true,
                   &energy, force, virial, &node);
    assert(pending.empty() && energy == 7 && node == 9);
    assert(!BoundaryNative::direct && engine.static_io());  // host arrays stay staged
    engine.set_static_io(false);
    assert(!engine.static_io());
    for (int i = 0; i < 3; ++i) assert(force[i] == x[i]);
    for (double v : virial) assert(v == 8);
    assert(hip_test::current_device == 1);
    {
      HostEngine<BoundaryNative> polar(5, 1, 1, 4., 0);
      polar.add_output(3);
      assert(polar.value_width(3) == 4);
      const double q = -1.;
      polar.set_system_inputs(1, nullptr, nullptr, &q, nullptr, nullptr);
      assert(polar.native->charge == -1. && polar.native->input_systems == 1);
      auto run = [&](int s = 1) {
        polar.compute(1, 1, s, x, indices, indices, indices, indices, shifts, -1, false, false,
                      &energy, nullptr, nullptr, nullptr);
      };
      try { run(2); assert(false); } catch (const std::invalid_argument&) {}
      const std::vector<int> cols{3, 1, 2};
      auto no_output = [&] {
        try { polar.output_shape(3, cols); assert(false); } catch (const std::runtime_error&) {}
      };
      no_output();
      run();
      assert(polar.output_shape(3, cols) == std::make_pair(size_t(1), size_t(3)));
      double d[3]{};
      try { polar.node_output(3, d, 1, 2, cols); assert(false); } catch (const std::invalid_argument&) {}
      try { polar.output_shape(3, {-1}); assert(false); } catch (const std::invalid_argument&) {}
      try { polar.output_shape(3, {4}); assert(false); } catch (const std::invalid_argument&) {}
      try { polar.output_shape(2, cols); assert(false); } catch (const std::invalid_argument&) {}
      hip_test::inject("hipMalloc", hipErrorOutOfMemory);
      try { polar.node_output(3, d, 1, 3, cols); assert(false); } catch (const OutOfMemory&) {}
      assert(pending.empty() && hip_test::current_device == 1);
      polar.node_output(3, d, 1, 3, cols);
      assert(pending.empty() && d[0] == 13 && d[1] == 11 && d[2] == 12);
      fail_compute = true;
      try { run(); assert(false); } catch (const std::runtime_error&) {}
      fail_compute = false;
      no_output();
      polar.compute(0, 0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, -1, false, false,
                    &energy, nullptr, nullptr, nullptr);
      polar.node_output(3, nullptr, 0, 3, cols);
      assert(energy == 0. && pending.empty());
      polar.release_workspace();
      no_output();
      assert(!polar.readback.bytes() && hip_test::current_device == 1);
    }
    // Stable topology owns its device copies, independent of temporary host addresses.
    // Position and Cartesian shift values remain live on every call.
    {
      double live_x[] = {2, 3, 4}, live_sh[] = {5, 6, 7};
      int32_t fresh[] = {0};
      auto cached = [&](int64_t version = 10) {
        const int before = host_uploads;
        engine.compute(1, 1, 1, live_x, fresh, fresh, fresh, fresh, live_sh, version,
                       true, true, &energy, force, virial, &node);
        return host_uploads - before;
      };
      assert(cached() == 6);
      live_x[0] = 19; live_sh[1] = 23;
      assert(cached() == 2 && force[0] == 19 && engine.native->last_shifts[1] == 23);
      const int32_t replacement[] = {0};
      int before = host_uploads;
      engine.compute(1, 1, 1, live_x, replacement, replacement, replacement, replacement, live_sh,
                     10, true, true, &energy, force, virial, &node);
      assert(host_uploads - before == 2);
      const double changed_features[] = {31, 37};
      engine.set_input(3, changed_features, 2, false);
      assert(cached() == 2 && reinterpret_cast<double*>(engine.native->input)[0] == 31);
      before = host_uploads;
      engine.compute(1, 1, 1, live_x, fresh, fresh, fresh, fresh, live_sh, 10,
                     false, false, &energy, nullptr, nullptr, nullptr);
      assert(host_uploads - before == 2 && energy == 7);
      fresh[0] = 1;
      assert(cached(11) == 6 && engine.native->last_species[0] == 1 && engine.native->last_sender[0] == 1);
      fresh[0] = 0;
      assert(cached(-1) == 6 && cached(-1) == 6 && cached() == 6);
      engine.release_workspace();
      assert(cached() == 6 && cached() == 2);
      fail_compute = true;
      try { cached(); assert(false); } catch (const std::runtime_error&) {}
      fail_compute = false;
      assert(pending.empty() && cached() == 6);
      fail_geometry = true;
      try { cached(); assert(false); } catch (const std::invalid_argument&) {}
      fail_geometry = false;
      assert(pending.empty() && cached() == 6);
      fail_geometry = true;
      try { engine.check_geometry(); assert(false); } catch (const std::invalid_argument&) {}
      fail_geometry = false;
      assert(cached() == 6);
      try {
        engine.compute(1, 1, 1, nullptr, fresh, fresh, fresh, fresh, live_sh, 10,
                       false, false, &energy, nullptr, nullptr, nullptr);
        assert(false);
      } catch (const std::invalid_argument&) {}
      assert(cached() == 6);
      for (bool fail_cleanup : {false, true}) {
        engine.release_workspace();
        fail_upload_in = 3;
        if (fail_cleanup) hip_test::inject("hipStreamSynchronize");
        try { cached(); assert(false); } catch (const OutOfMemory&) {}
        // The first two uploads borrow caller memory, even after the third fails.
        assert(pending.empty() && hipGetLastError() == hipSuccess && cached() == 6);
      }
      try { engine.prepare_graph(-1, 0, 1, 0, 0, 0, 0, 0, 10, 0); assert(false); }
      catch (const std::invalid_argument&) {}
      assert(cached() == 6);
      try { engine.compute_ptr(-1, 0, 1, 0, 0, 0, 0, 0, 0, 10, false, false, 0, 0, 0, 0, 0); assert(false); }
      catch (const std::invalid_argument&) {}
      assert(cached() == 6);
    }
    fail_compute = true;
    try {
      engine.compute(1, 1, 1, x, indices, indices, indices, indices, shifts, -1, true, true,
                     &energy, force, virial, &node);
      assert(false);
    } catch (const std::runtime_error&) {}
    assert(pending.empty() && hip_test::current_device == 1);
    fail_compute = false;
    const double x2[] = {1, 2, 3, 4, 5, 6}, sh2[] = {0, 0, 0, 0, 0, 0};
    const int32_t idx2[] = {0, 1}, sys2[] = {0, 0};
    double f2[6]{}, n2[2]{};
    auto compute2 = [&](int64_t version = -1) {
      const int before = host_uploads;
      engine.compute(2, 2, 1, x2, idx2, sys2, idx2, idx2, sh2, version,
                     true, true, &energy, f2, virial, n2);
      return host_uploads - before;
    };
    assert(compute2(10) == 6 && compute2(10) == 2);
    assert(!engine.native->symmetric);
    {
      setenv("TM_HIP_CONV_REVERSE","1",1);
      setenv("TM_HIP_RTC_CONV_RECV","1",1);
      setenv("TM_JIT","1",1);
      unsetenv("TM_HIP_CONV_GHBUF");
      unsetenv("TM_HIP_CONV_LOC");
      HostEngine<BoundaryNative> reverse(5, 2, 1, 4., 0);
      unsetenv("TM_HIP_CONV_REVERSE");
      unsetenv("TM_HIP_RTC_CONV_RECV");
      const int32_t dst[] = {1,0};
      double images[] = {1.,0.,0.,-1.,0.,0.};
      auto run = [&] {
        reverse.compute(2,2,1,x2,idx2,sys2,idx2,dst,images,10,true,true,&energy,f2,virial,n2);
      };
      run();
      assert(reverse.native->symmetric);
      run();
      assert(reverse.memory_report().at("hip_reverse_sorts") == 1);
      images[3] = 0;
      run();
      assert(!reverse.native->symmetric && reverse.memory_report().at("hip_reverse_rejected") == 1);
      reverse.release_workspace();
      assert(reverse.memory_report().at("hip_reverse_host_bytes") == 0);
    }
    engine.compute(1, 1, 1, x, indices, indices, indices, indices, shifts, 10, true, true,
                   &energy, force, virial, &node);
    assert(compute2(10) == 6);  // Counts changed even though the public version did not.
    assert(engine.tile_host_keep() == 0);
    assert(engine.host_offload() == 0 && !engine.host_offload_active());
    assert(!engine.geometry_tiled() && engine.tile_geometry() == 0 && engine.node_virial() == 1);
    for (int v : {-1, 0, 1}) {
      engine.set_tile_host_keep(v);
      assert(engine.tile_host_keep() == v);
      engine.set_host_offload(v);
      assert(engine.host_offload() == v && !engine.host_offload_active());
      engine.set_tile_geometry(v);
      engine.set_node_virial(v);
      assert(engine.tile_geometry() == v && engine.geometry_tiled() == (v == 1) && engine.node_virial() == v);
    }
    for (int v : {-2, 2}) {
      try { engine.set_tile_host_keep(v); assert(false); } catch (const std::invalid_argument&) {}
      try { engine.set_host_offload(v); assert(false); } catch (const std::invalid_argument&) {}
      try { engine.set_tile_geometry(v); assert(false); } catch (const std::invalid_argument&) {}
      try { engine.set_node_virial(v); assert(false); } catch (const std::invalid_argument&) {}
    }
    assert(engine.keep_narrow() == 0 && !engine.recompute_inputs());
    engine.set_keep_narrow(64);
    engine.set_recompute_inputs(true);
    try { engine.set_keep_narrow(-1); assert(false); } catch (const std::invalid_argument&) {}
    assert(engine.keep_narrow() == 64 && engine.recompute_inputs());
    assert(engine.sender_chunk_rows() == 0);
    engine.set_sender_chunk_rows(3);
    assert(engine.sender_chunk_rows() == 3);
    try { engine.set_sender_chunk_rows(-1); assert(false); } catch (const std::invalid_argument&) {}
    assert(engine.sender_chunk_rows() == 3);
    engine.set_sender_chunk_rows(0);
    engine.set_tile_rows(1);
    assert(engine.tile_rows() == 1 && !engine.auto_tile());
    for (int invalid : {-2, 2}) {
      try { engine.set_keep_tiles(invalid); assert(false); } catch (const std::invalid_argument&) {}
      try { engine.set_lazy_tile_lists(invalid); assert(false); } catch (const std::invalid_argument&) {}
    }
    try { engine.set_tile_rows(-1); assert(false); } catch (const std::invalid_argument&) {}
    assert(!engine.regrow_tiles() && engine.reserve_external() == 0);
    engine.set_auto_tile(true);
    engine.set_regrow_tiles(true);
    engine.set_reserve_external(1024);
    try { engine.set_reserve_external(-1); assert(false); } catch (const std::invalid_argument&) {}
    engine.release_workspace();
    assert(engine.auto_tile() && engine.regrow_tiles() && engine.reserve_external() == 1024);
    engine.set_auto_tile(false);
    engine.set_regrow_tiles(false);
    engine.set_reserve_external(0);
    try { engine.set_lazy_tile_lists(-1); assert(false); } catch (const std::invalid_argument&) {}
    engine.set_lazy_tile_lists(1);
    assert(engine.lazy_tile_lists() == 1 && engine.tile_lists_lazy());
    engine.set_lazy_tile_lists(0);
    engine.set_keep_tiles(-1);
    compute2();
    assert(engine.native->keep_selected == 1);
    const int queries = engine.native->keep_queries;
    roomy = false; engine.release_workspace(); compute2();
    assert(engine.native->keep_selected == 0 && engine.native->keep_queries == queries + 1);
    roomy = true; engine.release_workspace(); compute2();
    assert(engine.native->keep_selected == 1 && engine.native->keep_queries == queries + 2);
    const int before_retry = engine.native->compute_calls;
    allocation_failures = 1; compute2();
    assert(engine.native->compute_calls == before_retry + 2 && engine.keep_tiles() == -1);
    assert(engine.native->keep_selected == 0 && engine.memory_report().at("tile_keep_fallbacks") == 1);
    assert(engine.tile_keep_fallback_active);
    engine.set_keep_tiles(1); allocation_failures = 1;
    try { compute2(); assert(false); } catch (const OutOfMemory&) {}
    assert(engine.native->compute_calls == before_retry + 3 && pending.empty() && !engine.tile_keep_fallback_active);
    engine.set_keep_tiles(-1); allocation_failures = 2;
    try { compute2(); assert(false); } catch (const OutOfMemory&) {}
    assert(engine.keep_tiles() == -1 && pending.empty() && !engine.tile_keep_fallback_active);
    engine.set_tile_rows(0);
    const int before_empty = engine.native->compute_calls;
    energy = 17;
    for (double& v : virial) v = 18;
    engine.compute(0, 0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4, true, true,
                   &energy, nullptr, virial, nullptr);
    assert(energy == 0);
    for (double v : virial) assert(v == 0);
    engine.compute(0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4, true, true,
                   nullptr, nullptr, nullptr, nullptr);
    assert(engine.native->compute_calls == before_empty && pending.empty() && hip_test::current_device == 1);
    try {
      engine.compute(0, 1, 1, nullptr, nullptr, nullptr, indices, indices, shifts, 4, false, false,
                     &energy, nullptr, nullptr, nullptr);
      assert(false);
    } catch (const std::invalid_argument&) {}
    try {
      engine.compute(-1, 1, 1, x, indices, indices, indices, indices, shifts, -1, true, true,
                     &energy, force, virial, &node);
      assert(false);
    } catch (const std::invalid_argument&) {}
  }
  assert(hip_test::allocations.empty() && hip_test::streams.empty());
  assert(hip_test::current_device == 1);
}

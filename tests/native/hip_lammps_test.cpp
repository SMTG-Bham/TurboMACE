// Exercise the LAMMPS adapter, real HostEngine boundary and halo checks with
// deterministic host arrays in place of the HIP runtime and kernels.
#define TM_TEST_HIP_LAMMPS
#include <hip/hip_runtime.h>
#include "runtime_fixture.hpp"
#include <functional>
#include <stdexcept>

int pinned = 0, drains = 0;
hipError_t hipHostMalloc(void** p, size_t n) {
  *p = std::malloc(n);
  if (!*p) return hipErrorOutOfMemory;
  ++pinned;
  return hipSuccess;
}
hipError_t hipHostFree(void* p) {
  --pinned;
  std::free(p);
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t stream) {
  assert(!stream && bytes <= 4096);
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
  ++drains;
  return hipSuccess;
}

#include "lammps_hip.hpp"

template <class Real>
struct Probe {
  std::function<void(int, int64_t)> cb;
  std::function<void(int)> tick;
  Real *send = nullptr, *recv = nullptr;
  int64_t owned = -1, nodes = -1, cols = -1;
  int preparations = 0;
  bool fail = false;

  Probe(int, int, int, double, int owner) { assert(owner == 1); }
  void set_stage_hook(std::function<void(int)> hook) { tick = hook; }
  void set_host_symmetric(bool) {}
  void set_static_io(bool) {}
  void set_image_cells(uintptr_t) {}
  void check_geometry() {
    if (fail) throw std::runtime_error("bad geometry");
  }
  void set_owned_rows(int64_t n, int64_t N) {
    assert(!cb);
    owned = n;
    nodes = N;
  }
  void prepare_graph(int64_t n, int64_t e, int64_t s, uintptr_t, uintptr_t sys, uintptr_t sn, uintptr_t rc,
                     uintptr_t sh, int64_t, uintptr_t stream) {
    assert(!cb && !stream && s == 1 && nodes == n);
    for (int i = 0; i < n; ++i) assert(reinterpret_cast<int32_t*>(sys)[i] == 0);
    for (int i = 0; i < e; ++i) {
      assert(reinterpret_cast<int32_t*>(rc)[i] < owned && reinterpret_cast<int32_t*>(sn)[i] < n);
      for (int j = 0; j < 3; ++j) assert(reinterpret_cast<int32_t*>(sh)[3 * i + j] == 0);
    }
    ++preparations;
  }
  void clear_halo() { cb = nullptr; }
  void set_halo(const std::vector<int64_t>& so, uintptr_t, const std::vector<int64_t>& ro, uintptr_t,
                uintptr_t sb, uintptr_t rb, int64_t capacity, std::function<void(int, int64_t)> callback,
                uintptr_t stream) {
    assert(!cb && !stream && so.back() == 3 && ro.back() == 2 && sb != rb);
    cols = capacity / 3;
    send = reinterpret_cast<Real*>(sb);
    recv = reinterpret_cast<Real*>(rb);
    cb = std::move(callback);
  }
  void compute(int64_t n, int64_t, int64_t, uintptr_t x, uintptr_t sp, uintptr_t, uintptr_t sn, uintptr_t rc,
               uintptr_t sh, int64_t, bool forces, bool virial, uintptr_t en, uintptr_t fo, uintptr_t vi, uintptr_t ne,
               uintptr_t stream) {
    assert(!sn && !rc && !sh && !stream && forces && (vi != 0) == virial);
    if (tick) tick(0);
    for (int reverse : {0, 1}) {
      if (cb) {
        for (int i = 0; i < (reverse ? 2 : 3) * cols; ++i) send[i] = Real(10 * reverse + i);
        cb(reverse, cols);
        for (int i = 0; i < cols; ++i) assert(recv[i] == send[i]);
        for (int i = 0; i < (reverse ? 2 : 1) * cols; ++i)
          assert(recv[cols + i] == Real(100 * (1 + reverse) + i));
      }
      if (tick && !reverse) tick(1);
    }
    *reinterpret_cast<double*>(en) = 1;
    for (int i = 0; i < n; ++i) {
      reinterpret_cast<double*>(ne)[i] = 2 + reinterpret_cast<int32_t*>(sp)[i];
      for (int d = 0; d < 3; ++d) reinterpret_cast<double*>(fo)[3 * i + d] = -reinterpret_cast<double*>(x)[3 * i + d];
    }
    if (vi) std::fill_n(reinterpret_cast<double*>(vi), 9, 17.);
  }
};

template <class Real>
void test(int flags) {
  using namespace turbomace::hip_detail;
  TmStageTiming t;
  t.on = true;
  LammpsHip<Probe<Real>, Real> pair(4, 3, 1, 5., 1, t);
  int32_t species[] = {1, 0, 2, 1}, sn[] = {2, 3}, rc[] = {1, 0};
  int32_t ranks[] = {-1, 3}, send[] = {0, 0, 1}, recv[] = {3, 2};
  int64_t so[] = {0, 1, 3}, ro[] = {0, 1, 2};
  tm_halo_spec halo{2, ranks, so, send, ro, recv};
  double x[12] = {}, f[12] = {}, ne[3] = {0, 0, -1}, v[9] = {};
  DeviceBuffer<double> dx(1), df(1), dn(1);
  DeviceBuffer<int32_t> dsp(1), ds(1), dr(1);
  bool din = flags & TM_DEVICE_INPUTS, dout = flags & TM_DEVICE_OUTPUTS;
  if (din) { dsp.upload(species, 4); ds.upload(sn, 2); dr.upload(rc, 2); }
  if (dout) { dn.ensure(2); df.ensure(12); }
  auto callback = [](void* data, int reverse, int64_t w, int size, const void* s, void* r) {
    assert(size == int(sizeof(Real)));
    ++*static_cast<int*>(data);
    for (int i = 0; i < (reverse ? 1 : 2) * w; ++i)
      assert(static_cast<const Real*>(s)[i] == Real(10 * reverse + w + i));
    for (int i = 0; i < (reverse ? 2 : 1) * w; ++i) static_cast<Real*>(r)[i] = Real(100 * (1 + reverse) + i);
  };
  int exchanges = 0;
  auto run = [&](int64_t epoch, int64_t width, bool tensor = true) {
    t.begin();
    x[11] += .1;
    if (din) dx.upload(x, 12);
    pair.run(flags, 2, 2, 2, din ? dx.p : x, din ? dsp.p : species, din ? ds.p : sn, din ? dr.p : rc,
             &halo, epoch, width, callback, &exchanges, dout ? dn.p : ne, dout ? df.p : f, tensor ? v : nullptr);
    t.finish();
    if (dout) { df.download(f, 12); dn.download(ne, 2); }
    assert(ne[0] == 3 && ne[1] == 2 && ne[2] == -1);
    for (int i = 0; i < 12; ++i) assert(f[i] == -x[i]);
    if (tensor) assert(v[0] == 17 && v[8] == 17);
    assert(hip_test::current_device == 0);
  };
  run(42, 2);
  run(42, 2, false);
  assert(exchanges == 4 && pair.builds == 1 && pair.calls == 2 && pair.staged == 24 * sizeof(Real));
  run(42, 1);
  assert(pair.builds == 2);
  pair.engine.native->fail = true;
  try { run(42, 1); assert(false); } catch (const std::runtime_error&) {}
  pair.engine.native->fail = false;
  run(42, 1);
  assert(pair.builds == 3 && t.calls == 4);
  for (int invalid = 0; invalid < 5; ++invalid) {
    int before = drains;
    if (invalid == 0) send[2] = 0;
    if (invalid == 1) recv[1] = 3;
    if (invalid == 2) so[1] = 3;
    if (invalid == 3) halo.n_peers = -1;
    try { run(43, invalid == 4 ? INT64_MAX : 2); assert(false); } catch (const std::exception&) {}
    assert(drains > before && pair.epoch == -1 && hip_test::current_device == 0);
    send[2] = 1; recv[1] = 2; so[1] = 1; halo.n_peers = 2;
  }
  run(-1, 1);
  run(-1, 1);
  assert(pair.builds == 5);
  try {
    pair.run(TM_DEVICE_EXCHANGE, 2, 2, 2, x, species, sn, rc, &halo, 91, 1, callback, &exchanges, ne, f, v);
    assert(false);
  } catch (const std::invalid_argument&) {}
  pair.run(0, 2, 0, 0, x, species, nullptr, nullptr, nullptr, 52, 1, nullptr, nullptr, ne, f, nullptr);
  assert(!pair.engine.native->cb && pair.builds == 6);
  pair.run(0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 53, 1, nullptr, nullptr, nullptr, nullptr, v);
  assert(v[0] == 0 && v[8] == 0);
  pair.report();
}

int main() {
  for (int flags : {0, TM_DEVICE_INPUTS, TM_DEVICE_OUTPUTS, TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS}) {
    test<float>(flags);
    test<double>(flags);
    assert(pinned == 0 && hip_test::allocations.empty() && hip_test::events.empty() && hip_test::streams.empty());
  }
}

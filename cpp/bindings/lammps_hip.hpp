#pragma once

// LAMMPS passes explicit ghost coordinates. The graph therefore uses zero
// image shifts, one system, and an owned prefix followed by the ghost rows.
// Only the MPI part of the packed halo crosses the host/device boundary.
#include "lammps_cpu.hpp"
#include "../src/hip/hip_host_engine.hpp"

#include <cstdio>
#include <exception>
#include <limits>
#include <type_traits>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace turbomace::hip_detail {

struct LammpsPinned {
  void* data = nullptr;
  size_t bytes = 0;
  LammpsPinned() = default;
  LammpsPinned(const LammpsPinned&) = delete;
  LammpsPinned& operator=(const LammpsPinned&) = delete;
  ~LammpsPinned() { if (data) (void)hipHostFree(data); }

  void ensure(size_t count) {
    if (count <= bytes) return;
    void* replacement = nullptr;
    check_hip(hipHostMalloc(&replacement, count), "LAMMPS hipHostMalloc");
    if (data) (void)hipHostFree(data);
    data = replacement;
    bytes = count;
  }
};

template <class Native, class Real>
struct LammpsHip {
  DeviceBuffer<double> positions, energy, node, force, virial, cells;
  DeviceBuffer<int32_t> species, system, sender, receiver, images, send_idx, recv_idx;
  DeviceBuffer<Real> send, recv;
  LammpsPinned outgoing, incoming;
  std::vector<int64_t> send_off, recv_off;
  int64_t n_self = 0, n_peers = 0;
  int64_t epoch = -1, owned = -1, rows = -1, edges = -1, columns = -1;
  int rank = -1;
  int64_t calls = 0, builds = 0;
  uint64_t staged = 0;
  tm_exchange_fn exchange = nullptr;
  void* user = nullptr;
  TmStageTiming& timing;
  // The engine borrows the above buffers and callback. Destroy it first.
  HostEngine<Native, Real> engine;

  LammpsHip(int nv, int ne, int lmax, double cutoff, int device, TmStageTiming& t)
      : timing(t), engine(nv, ne, lmax, cutoff, device) {}

  void report() const {
    if (!calls) return;
    const auto peak = memory_stats(engine.device).peak_bytes;
    long long rss = -1;
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) rss = static_cast<long long>(usage.ru_maxrss) * 1024;
#endif
    std::fprintf(stderr, "[turbomace lammps profile] hip-%s rank %d device %d calls %lld builds %lld owned %lld "
                         "ghosts %lld edges %lld peak_device_buffer_bytes %zu pinned_bytes %zu mpi_staged_bytes %llu "
                         "peak_rss_bytes %lld\n",
                 std::is_same_v<Real, float> ? "fp32" : "fp64", rank, engine.device, (long long)calls,
                 (long long)builds, (long long)owned, (long long)(rows - owned), (long long)edges, peak,
                 outgoing.bytes + incoming.bytes, (unsigned long long)staged, rss);
  }

  // The engine submits packs and unpacks on the default stream. Only the
  // remote part needs a host fence. Images stay in device memory.
  void transfer(int reverse, int64_t width) {
    if (width < 1 || width > columns) throw std::runtime_error("invalid HIP halo chunk width");
    const auto& from = reverse ? recv_off : send_off;
    const auto& to = reverse ? send_off : recv_off;
    TmStageTiming::clk::time_point start;
    if (timing.on) {
      check_hip(hipStreamSynchronize(nullptr), "LAMMPS HIP pack");
      start = TmStageTiming::clk::now();
    }
    const int64_t s0 = from[size_t(n_self)], r0 = to[size_t(n_self)];
    if (s0)
      check_hip(hipMemcpyAsync(recv.p, send.p, size_t(s0 * width) * sizeof(Real), hipMemcpyDeviceToDevice, nullptr),
                "LAMMPS HIP image rows");
    if (n_peers > n_self) {
      const size_t out = size_t((from.back() - s0) * width) * sizeof(Real);
      const size_t in = size_t((to.back() - r0) * width) * sizeof(Real);
      if (out)
        check_hip(hipMemcpyAsync(outgoing.data, send.p + s0 * width, out, hipMemcpyDeviceToHost, nullptr),
                  "LAMMPS HIP stage send");
      check_hip(hipStreamSynchronize(nullptr), "LAMMPS HIP stage send");
      exchange(user, reverse, width, sizeof(Real), outgoing.data, incoming.data);
      if (in)
        check_hip(hipMemcpyAsync(recv.p + r0 * width, incoming.data, in, hipMemcpyHostToDevice, nullptr),
                  "LAMMPS HIP stage receive");
      staged += out + in;
    }
    if (timing.on) {
      check_hip(hipStreamSynchronize(nullptr), "LAMMPS HIP unpack inputs");
      timing.comm[reverse != 0] += std::chrono::duration<double, std::milli>(TmStageTiming::clk::now() - start).count();
    }
  }

  void install_halo(const tm_halo_spec* h, int64_t ghosts) {
    if (h && (h->n_peers < 0 || h->n_peers > INT32_MAX ||
              (h->n_peers && (!h->peer_rank || !h->send_off || !h->recv_off))))
      throw std::invalid_argument("incomplete HIP halo peer metadata");
    // Validate before tm_take_halo subtracts offsets for image peers.
    if (h && h->n_peers)
      for (int64_t i = 0; i <= h->n_peers; ++i)
        if (h->send_off[i] < 0 || h->send_off[i] > INT32_MAX || h->recv_off[i] < 0 || h->recv_off[i] > INT32_MAX)
          throw std::invalid_argument("HIP halo offsets must fit nonnegative int32");
    tm_take_halo(h, send_off, recv_off, n_self, n_peers);
    const int64_t ns = halo_count(send_off), nr = halo_count(recv_off);
    if (nr != ghosts) throw std::invalid_argument("HIP halo needs exactly one receive row per ghost");
    if (!n_peers) return;
    send_idx.upload(h->send_rows, size_t(ns));
    recv_idx.upload(h->recv_rows, size_t(nr));
    const int64_t height = std::max<int64_t>({ns, nr, 1});
    if (columns > INT64_MAX / int64_t(2 * sizeof(Real)) / height)
      throw std::overflow_error("HIP halo rows times chunk exceeds the buffer size limit");
    const int64_t capacity = height * columns;
    send.ensure(size_t(capacity));
    recv.ensure(size_t(capacity));
    if (n_peers > n_self) {
      // Directions swap during the backward pass.
      const size_t bytes = size_t(std::max<int64_t>({ns - send_off[size_t(n_self)],
                                                    nr - recv_off[size_t(n_self)], 1}) * columns) * sizeof(Real);
      outgoing.ensure(bytes);
      incoming.ensure(bytes);
    }
    engine.set_halo(send_off, uintptr_t(send_idx.p), recv_off, uintptr_t(recv_idx.p), uintptr_t(send.p),
                    uintptr_t(recv.p), capacity, [this](int rev, int64_t w) { transfer(rev, w); }, 0);
  }

  void run(int flags, int64_t local, int64_t ghosts, int64_t e, const double* x, const int32_t* sp,
           const int32_t* sn, const int32_t* rc, const tm_halo_spec* halo, int64_t version, int64_t chunk,
           tm_exchange_fn callback, void* context, double* ne, double* f, double* v) {
    if (flags & ~(TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS))
      throw std::invalid_argument("HIP LAMMPS uses host-staged MPI only");
    if (local < 0 || ghosts < 0 || local > INT32_MAX || ghosts > INT32_MAX - local || e < 0 || e > INT32_MAX)
      throw std::invalid_argument("invalid HIP LAMMPS row or edge count");
    const int64_t n = local + ghosts;
    const bool din = flags & TM_DEVICE_INPUTS, dout = flags & TM_DEVICE_OUTPUTS;
    const int64_t cols = std::max<int64_t>(chunk, 1);
    const bool rebuild = epoch < 0 || version != epoch || rows != n || owned != local || edges != e || cols != columns;
    if ((n && (!x || !f)) || (local && !ne) || (rebuild && ((n && !sp) || (e && (!sn || !rc)))))
      throw std::invalid_argument("missing HIP LAMMPS input or output");
    DeviceGuard guard(engine.device);
    // A failed preparation can still be reading the caller's device list.
    // Finish those reads before LAMMPS is allowed to release its views.
    struct Drain {
      int count = std::uncaught_exceptions();
      ~Drain() {
        if (std::uncaught_exceptions() > count) (void)hipStreamSynchronize(nullptr);
      }
    } drain;
    epoch = -1;  // a partial failure must replace both graph and callback
    exchange = callback;
    user = context;
    if (rebuild) {
      engine.clear_halo();
      engine.set_owned_rows(local, n);
      columns = cols;
      // The graph owns copies of the edge arrays. Keep species for every
      // resident call, including calls after LAMMPS has recycled its list.
      if (din) {
        device_span(uintptr_t(sp), size_t(n) * 4, 4, engine.device);
        species.ensure(size_t(n));
        if (n) check_hip(hipMemcpyAsync(species.p, sp, size_t(n) * 4, hipMemcpyDeviceToDevice, nullptr),
                         "LAMMPS HIP species");
      } else {
        species.upload(sp, size_t(n));
        sender.upload(sn, size_t(e));
        receiver.upload(rc, size_t(e));
        sn = sender.p;
        rc = receiver.p;
      }
      system.ensure(size_t(n));
      images.ensure(size_t(3 * e));
      cells.ensure(9);
      if (n) check_hip(hipMemsetAsync(system.p, 0, size_t(n) * 4, nullptr), "LAMMPS HIP systems");
      if (e) check_hip(hipMemsetAsync(images.p, 0, size_t(e) * 12, nullptr), "LAMMPS HIP images");
      check_hip(hipMemsetAsync(cells.p, 0, 9 * sizeof(double), nullptr), "LAMMPS HIP cells");
      engine.prepare_graph(n, e, 1, uintptr_t(species.p), uintptr_t(system.p), uintptr_t(sn), uintptr_t(rc),
                           uintptr_t(images.p), std::max<int64_t>(version, 0), 0);
      install_halo(halo, ghosts);
      owned = local;
      rows = n;
      edges = e;
      ++builds;
    }
    if (n_peers > n_self && !exchange) throw std::invalid_argument("HIP MPI halo requires an exchange callback");
    timing.lap(TmStageTiming::Graph);
    if (!din) {
      positions.upload(x, size_t(3 * n));
      x = positions.p;
    }
    energy.ensure(1);
    node.ensure(size_t(n));
    if (v) virial.ensure(9);
    if (!dout) force.ensure(size_t(3 * n));
    if (dout) {
      const auto energies = device_span(uintptr_t(ne), size_t(local) * 8, 8, engine.device);
      if (overlaps(energies, device_span(uintptr_t(f), size_t(n) * 24, 8, engine.device)) ||
          overlaps(energies, device_span(uintptr_t(x), size_t(n) * 24, 8, engine.device)))
        throw std::invalid_argument("overlapping HIP LAMMPS outputs");
    }
    timing.lap(TmStageTiming::H2D);
    tm_stage_hook(*engine.native, timing);
    engine.compute_ptr(n, e, 1, uintptr_t(x), uintptr_t(species.p), uintptr_t(system.p), 0, 0, 0,
                       std::max<int64_t>(version, 0), true, v != nullptr, uintptr_t(energy.p),
                       uintptr_t(dout ? f : force.p), v ? uintptr_t(virial.p) : 0, uintptr_t(node.p), 0,
                       uintptr_t(cells.p));
    engine.check_geometry();
    timing.engine_done();
    if (v) virial.download(v, 9);
    if (dout) {
      if (local) check_hip(hipMemcpy(ne, node.p, size_t(local) * 8, hipMemcpyDeviceToDevice), "LAMMPS HIP energies");
      check_hip(hipStreamSynchronize(nullptr), "LAMMPS HIP outputs");
    } else {
      node.download(ne, size_t(local));
      force.download(f, size_t(3 * n));
    }
    timing.lap(TmStageTiming::D2H);
    epoch = version;
    ++calls;
  }
};

}  // namespace turbomace::hip_detail

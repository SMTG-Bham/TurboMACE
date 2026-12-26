// Exercise the generated staging boundary and real GraphReplay state machine.
// The HIP stand-in captures pointer values and replays the saved operations.
#include "hip_graph_stub.hpp"

#include <array>
#include <memory>

namespace hip_detail = turbomace::hip_detail;
#define CK(call) assert((call) == hipSuccess)
#define CB(call) CK(call)

namespace {
size_t copied = 0;
void drain() {
  for (auto& item : graph_test::inflight)
    if (!item.second.empty()) CK(hipStreamSynchronize(item.first));
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, int kind, hipStream_t) {
  assert(kind == hipMemcpyDeviceToDevice);
  drain();  // model the caller's wait on the completion event
  std::memcpy(dst, src, n);
  copied += n;
  return hipSuccess;
}
hipError_t hipblasSetStream(int, hipStream_t) { return hipSuccess; }

struct Buffer {
  std::unique_ptr<double[]> storage;
  double* p = nullptr;
  size_t n = 0;
  void ensure(size_t count) {
    if (count > n) {
      storage = std::make_unique<double[]>(count);
      p = storage.get();
      n = count;
    }
  }
};

struct State {
  std::array<int64_t, 2> hip_reductions{}, hip_graph_reductions{};
  int device = 0, blas = 0, lr_epoch = 0, graph_epoch = 1;
  bool static_io = false, hip_graph_drop_deferred = false;
  const double* image_cells = nullptr;
  hipStream_t stream;
  Buffer st_pos, st_shift, st_en, st_fo, st_vi, st_ne, st_cells;
  std::unique_ptr<GraphReplay> hip_replay;
  int64_t hip_graph_warmups = 0, hip_graph_captures = 0, hip_graph_updates = 0;
  int64_t hip_graph_reinstantiates = 0, hip_graph_replays = 0, hip_graph_fallbacks = 0;
  int64_t hip_graph_direct_calls = 0, hip_graph_direct_replays = 0;
  int64_t hip_graph_direct_bytes = 0, hip_graph_staged_bytes = 0;
  void notify(const char*) { assert(false); }
  void hip_graph_invalidate(bool) { assert(false); }
};

struct Args {
  uintptr_t positions, shifts, cells, energy, forces, virial, node_energy = 0;
};

void call(State& E, hipStream_t user, Args args, bool internal = false, int64_t N = 1) {
  const auto [positions, shifts, cells, energy, forces, virial, node_energy] = args;
  const int64_t Ne = 1, S = 1, nl_version = 4;
  const bool need_forces = forces != 0, need_virial = virial != 0, ishift = cells != 0;
  struct { bool internal_shifts; } g{internal};
  E.image_cells = reinterpret_cast<double*>(cells);
  E.stream = user;
  auto pipeline = [&](uintptr_t pos, uintptr_t sh, uintptr_t cell, uintptr_t en, uintptr_t fo,
                      uintptr_t vi, uintptr_t ne) {
    ++E.hip_reductions[0];
    if (ne) E.hip_reductions[1] += 3;
    graph_test::enqueue(E.stream, [=] {
      double x = *reinterpret_cast<const double*>(pos);
      if (ishift) {
        x += *reinterpret_cast<const double*>(cell);
        if (!internal) x += *reinterpret_cast<const int*>(sh);
      } else {
        x += *reinterpret_cast<const double*>(sh);
      }
      *reinterpret_cast<double*>(en) = x;
      if (need_forces) *reinterpret_cast<double*>(fo) = x + 1;
      if (need_virial) *reinterpret_cast<double*>(vi) = x + 2;
      if (ne && node_energy) {
        for (int64_t i = 0; i < N; ++i)
          reinterpret_cast<double*>(ne)[i] = x + 3 + i;
      }
    });
  };
#include "direct_io.inc"
  drain();
  assert(E.stream == user);
}
}  // namespace

int main() {
  hipStream_t stream = nullptr;
  CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  {
    State E;
    double x[3]{1}, dx[3]{2}, out = 0, fo[3]{}, vi[9]{}, node = 0;
    Args a{uintptr_t(x), uintptr_t(dx), 0, uintptr_t(&out), uintptr_t(fo), uintptr_t(vi)};
    E.static_io = true;
    for (int i = 0; i < 4; ++i) {
      x[0] = 11 + i;
      call(E, stream, a);
      assert(out == 13 + i && fo[0] == out + 1 && vi[0] == out + 2);
    }
    assert(E.hip_graph_direct_replays == 2 && E.hip_graph_direct_calls == 4);
    // Only warmup and capture run the callback. The two replays must
    // retain the single captured submission without incrementing the host count.
    assert(E.hip_reductions[0] == 2 && E.hip_graph_reductions[0] == 1 && E.hip_graph_reductions[1] == 0);
    assert(!copied && !E.st_pos.p && E.hip_graph_direct_bytes == 4 * 152);
    // Change only one address at a time. A stale graph writes to the old outputs.
    double x2[3]{20}, dx2[3]{4}, out2 = 0, fo2[3]{}, vi2[9]{};
    auto replace = [&](uintptr_t& address, uintptr_t next) {
      auto warm = E.hip_graph_warmups;
      auto replays = E.hip_graph_direct_replays;
      address = next;
      call(E, stream, a);
      call(E, stream, a);
      call(E, stream, a);
      assert(E.hip_graph_warmups == warm + 1 && E.hip_graph_direct_replays == replays + 1);
    };
    replace(a.energy, uintptr_t(&out2));
    replace(a.forces, uintptr_t(fo2));
    replace(a.virial, uintptr_t(vi2));
    replace(a.positions, uintptr_t(x2));
    replace(a.shifts, uintptr_t(dx2));
    assert(out == 16 && out2 == 24 && fo2[0] == 25 && vi2[0] == 26);
    replace(a.forces, 0);
    int images[3]{1};
    double cell[9]{30}, other_cell[9]{40};
    a.shifts = uintptr_t(images);
    replace(a.cells, uintptr_t(cell));
    replace(a.cells, uintptr_t(other_cell));
    assert(out2 == 61 && !copied && !E.st_cells.p);
    ++E.graph_epoch;
    a.shifts = 0;
    call(E, stream, a, true);
    assert(out2 == 60);

    // Node energies force staging even with the request still enabled.
    const auto direct = E.hip_graph_direct_calls;
    a.node_energy = uintptr_t(&node);
    for (int i = 0; i < 3; ++i) {
      other_cell[0] += 1;
      call(E, stream, a, true);
      assert(node == out2 + 3 && out2 == 61 + i);
    }
    assert(copied == 3 * (24 + 72 + 8 + 72 + 8));
    assert(E.hip_reductions[1] == 6 && E.hip_graph_reductions[1] == 3);
    assert(E.hip_graph_direct_calls == direct && E.hip_graph_staged_bytes == int64_t(copied));
    // Grow the node output, then shrink it again without touching the old tail.
    double batch[6]{7}, nodes[2]{-1, -1};
    auto larger = a;
    larger.positions = uintptr_t(batch);
    larger.node_energy = uintptr_t(nodes);
    ++E.graph_epoch;
    call(E, stream, larger, true, 2);
    assert(nodes[0] == 53 && nodes[1] == 54);
    nodes[1] = -7;
    batch[0] = 8;
    ++E.graph_epoch;
    call(E, stream, larger, true, 1);
    assert(nodes[0] == 54 && nodes[1] == -7);
    assert(copied == 3 * (24 + 72 + 8 + 72 + 8) + (48 + 72 + 8 + 72 + 16) + (24 + 72 + 8 + 72 + 8));
    assert(E.hip_graph_direct_calls == direct && E.hip_graph_staged_bytes == int64_t(copied));
    E.static_io = false;
    a.node_energy = 0;
    a.shifts = uintptr_t(images);
    ++E.graph_epoch;
    call(E, stream, a);
    assert(out2 == 64 && E.hip_graph_staged_bytes == int64_t(copied));
  }
  CK(hipStreamDestroy(stream));
}

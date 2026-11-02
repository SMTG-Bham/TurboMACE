// The C function table behind turbomace/lammps_api.h (#40): the LAMMPS pair style drives the CUDA engine
// through it with host arrays. Built into _core with the CUDA backend.
#include "turbomace/lammps_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <string>
#include <vector>

#include "turbomace/cuda_engine.hpp"

namespace {

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buf {  // device buffer, grow only
  void* p = nullptr;
  size_t n = 0;
  void ensure(size_t bytes) {
    if (bytes <= n) return;
    if (p) cudaFree(p);
    p = nullptr;
    n = 0;
    ck(cudaMalloc(&p, std::max<size_t>(bytes, 16)), "cudaMalloc");
    n = std::max<size_t>(bytes, 16);
  }
  ~Buf() {
    if (p) cudaFree(p);
  }
  uintptr_t u() const { return reinterpret_cast<uintptr_t>(p); }
};

struct Pinned {  // page-locked host staging buffer (faster device copies than pageable memory), grow only
  void* p = nullptr;
  size_t n = 0;
  void ensure(size_t bytes) {
    if (bytes <= n) return;
    if (p) cudaFreeHost(p);
    p = nullptr;
    n = 0;
    ck(cudaMallocHost(&p, std::max<size_t>(bytes, 16)), "cudaMallocHost");
    n = std::max<size_t>(bytes, 16);
  }
  ~Pinned() {
    if (p) cudaFreeHost(p);
  }
};

struct State {
  void* engine = nullptr;
  int kind = 0, device = 0;
  Buf pos, species, system, energy, forces, virial, node_e, send_idx, recv_idx, sendbuf, recvbuf, cells;
  Pinned hsend, hrecv;
  int64_t version = -1, n_rows = -1, n_edges = -1;
  std::vector<int64_t> send_off, recv_off;  // the halo of the current graph version (copied from the spec)
  int64_t n_self = 0, n_peers = 0;          // peers with peer_rank -1 first
};

template <class Eng>
void run(State& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
         const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo, int64_t version, int64_t chunk,
         tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial) {
  Eng& e = *static_cast<Eng*>(s.engine);
  ck(cudaSetDevice(s.device), "cudaSetDevice");
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  const size_t esz = s.kind == 1 ? sizeof(float) : sizeof(double);
  s.pos.ensure(size_t(N) * 3 * sizeof(double));
  ck(cudaMemcpy(s.pos.p, x, size_t(N) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy positions");
  if (!s.cells.p) {  // image cells for the engine's packed shifts: every shift is zero (ghosts carry images)
    s.cells.ensure(9 * sizeof(double));
    ck(cudaMemset(s.cells.p, 0, 9 * sizeof(double)), "zero cells");
  }
  e.set_image_cells(s.cells.u());
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    s.species.ensure(size_t(N) * 4);
    s.system.ensure(size_t(N) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(N) * 4, cudaMemcpyHostToDevice), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(N) * 4), "zero systems");
    {  // the engine builds and owns the graph (packed one-byte image shifts); the edge arrays are freed after
      Buf snd, rcv, ish;
      snd.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
      rcv.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
      ish.ensure(size_t(std::max<int64_t>(E, 1)) * 3 * 4);
      if (E) {
        ck(cudaMemcpy(snd.p, sender, size_t(E) * 4, cudaMemcpyHostToDevice), "copy senders");
        ck(cudaMemcpy(rcv.p, receiver, size_t(E) * 4, cudaMemcpyHostToDevice), "copy receivers");
      }
      ck(cudaMemset(ish.p, 0, size_t(std::max<int64_t>(E, 1)) * 3 * 4), "zero image shifts");
      size_t free_b = 0, total_b = 0;  // room for the graph build (about 64 bytes per edge) next to the last plan
      ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
      if (double(free_b) < 64.0 * 1.1 * double(E) + double(size_t(1) << 30)) e.release_workspace();
      e.set_owned_rows(nlocal, N);  // ghosts after the owned atoms: tiled layers skip them (#40)
      e.prepare_graph(N, E, 1, s.species.u(), s.system.u(), snd.u(), rcv.u(), ish.u(), version, 0);
      ck(cudaDeviceSynchronize(), "graph build");
    }
    // the halo peers: images of own rows first (device copies), then MPI peers
    s.n_peers = halo ? halo->n_peers : 0;
    s.send_off.assign(halo && s.n_peers ? halo->send_off : nullptr, halo && s.n_peers ? halo->send_off + s.n_peers + 1 : nullptr);
    s.recv_off.assign(halo && s.n_peers ? halo->recv_off : nullptr, halo && s.n_peers ? halo->recv_off + s.n_peers + 1 : nullptr);
    if (s.send_off.empty()) {  // no ghosts to fill: one empty peer
      s.send_off = {0, 0};
      s.recv_off = {0, 0};
    }
    s.n_self = 0;
    while (s.n_self < s.n_peers && halo->peer_rank[s.n_self] < 0) {
      if (s.send_off[size_t(s.n_self) + 1] - s.send_off[size_t(s.n_self)] !=
          s.recv_off[size_t(s.n_self) + 1] - s.recv_off[size_t(s.n_self)])
        throw std::runtime_error("an image peer needs as many send rows as ghost rows");
      ++s.n_self;
    }
    for (int64_t p = s.n_self; p < s.n_peers; ++p)
      if (halo->peer_rank[p] < 0) throw std::runtime_error("image peers (rank -1) must come first");
    const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
    s.send_idx.ensure(size_t(std::max<int64_t>(ns, 1)) * 4);
    s.recv_idx.ensure(size_t(std::max<int64_t>(nr, 1)) * 4);
    if (ns) ck(cudaMemcpy(s.send_idx.p, halo->send_rows, size_t(ns) * 4, cudaMemcpyHostToDevice), "copy send rows");
    if (nr) ck(cudaMemcpy(s.recv_idx.p, halo->recv_rows, size_t(nr) * 4, cudaMemcpyHostToDevice), "copy ghost rows");
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
  const int64_t cap = std::max<int64_t>({ns, nr, 1}) * std::max<int64_t>(chunk, 1);
  s.sendbuf.ensure(size_t(cap) * esz);
  if (s.n_self == s.n_peers) {
    // only images of own rows: send and receive layouts are the same, so one buffer is both and the engine's
    // pack and unpack kernels do the exchange (no copy, no host)
    struct Nop {
      void operator()(int, int64_t) const {}
    };
    e.set_halo(s.send_off, s.send_idx.u(), s.recv_off, s.recv_idx.u(), s.sendbuf.u(), s.sendbuf.u(), cap, Nop{});
  } else {
    // image peers: device copies; MPI peers: their rows staged through pinned host memory to the caller
    s.recvbuf.ensure(size_t(cap) * esz);
    const int64_t s0 = s.send_off[size_t(s.n_self)], r0 = s.recv_off[size_t(s.n_self)];
    s.hsend.ensure(size_t(std::max<int64_t>({ns - s0, nr - r0, 1}) * std::max<int64_t>(chunk, 1)) * esz);
    s.hrecv.ensure(size_t(std::max<int64_t>({ns - s0, nr - r0, 1}) * std::max<int64_t>(chunk, 1)) * esz);
    auto cb = [&s, esz, exchange, user, ns, nr, s0, r0](int kind, int64_t w) {
      char* sb = static_cast<char*>(s.sendbuf.p);
      char* rb = static_cast<char*>(s.recvbuf.p);
      const std::vector<int64_t>& from = kind == 0 ? s.send_off : s.recv_off;  // layout of what was packed
      const std::vector<int64_t>& to = kind == 0 ? s.recv_off : s.send_off;    // layout the engine unpacks
      for (int64_t p = 0; p < s.n_self; ++p) {
        const int64_t rows = from[size_t(p) + 1] - from[size_t(p)];
        if (rows)
          ck(cudaMemcpyAsync(rb + size_t(to[size_t(p)] * w) * esz, sb + size_t(from[size_t(p)] * w) * esz,
                             size_t(rows * w) * esz, cudaMemcpyDeviceToDevice, 0),
             "image rows");
      }
      const int64_t out0 = kind == 0 ? s0 : r0, out1 = kind == 0 ? ns : nr;
      const int64_t in0 = kind == 0 ? r0 : s0, in1 = kind == 0 ? nr : ns;
      if (out1 > out0)
        ck(cudaMemcpy(s.hsend.p, sb + size_t(out0 * w) * esz, size_t((out1 - out0) * w) * esz, cudaMemcpyDeviceToHost),
           "halo out");
      exchange(user, kind, w, int(esz), s.hsend.p, s.hrecv.p);
      if (in1 > in0)
        ck(cudaMemcpy(rb + size_t(in0 * w) * esz, s.hrecv.p, size_t((in1 - in0) * w) * esz, cudaMemcpyHostToDevice),
           "halo in");
      ck(cudaDeviceSynchronize(), "image rows");
    };
    e.set_halo(s.send_off, s.send_idx.u(), s.recv_off, s.recv_idx.u(), s.sendbuf.u(), s.recvbuf.u(), cap, cb);
  }
  struct Clear {
    Eng& e;
    ~Clear() { e.clear_halo(); }
  } clear{e};
  s.energy.ensure(sizeof(double));
  s.forces.ensure(size_t(N) * 3 * sizeof(double));
  s.virial.ensure(9 * sizeof(double));
  s.node_e.ensure(size_t(N) * sizeof(double));
  e.compute(N, E, 1, s.pos.u(), s.species.u(), s.system.u(), 0, 0, 0, version, true, virial != nullptr,
            s.energy.u(), s.forces.u(), s.virial.u(), s.node_e.u(), 0);
  ck(cudaDeviceSynchronize(), "compute");
  if (nlocal) ck(cudaMemcpy(node_energy, s.node_e.p, size_t(nlocal) * sizeof(double), cudaMemcpyDeviceToHost), "energies");
  ck(cudaMemcpy(forces, s.forces.p, size_t(N) * 3 * sizeof(double), cudaMemcpyDeviceToHost), "forces");
  if (virial) ck(cudaMemcpy(virial, s.virial.p, 9 * sizeof(double), cudaMemcpyDeviceToHost), "virial");
}

void set_err(char* err, int errlen, const char* msg) {
  if (err && errlen > 0) {
    std::strncpy(err, msg, size_t(errlen) - 1);
    err[errlen - 1] = 0;
  }
}

void* tm_create(void* engine, int kind, int device, char* err, int errlen) {
  if (!engine || (kind != 0 && kind != 1)) {
    set_err(err, errlen, "turbomace: invalid engine handle");
    return nullptr;
  }
  auto* s = new State;
  s->engine = engine;
  s->kind = kind;
  s->device = device;
  return s;
}
void tm_destroy(void* state) {
  auto* s = static_cast<State*>(state);
  if (s) cudaSetDevice(s->device);
  delete s;
}
int tm_compute(void* state, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
               const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo, int64_t version, int64_t chunk,
               tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial, char* err,
               int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (s.kind == 0)
      run<turbomace::CudaEngine>(s, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk, exchange,
                                 user, node_energy, forces, virial);
    else
      run<turbomace::CudaEngineF32>(s, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk, exchange,
                                    user, node_energy, forces, virial);
    return 0;
  } catch (const std::exception& ex) {
    s.version = -1;  // rebuild everything next time
    set_err(err, errlen, ex.what());
    return 1;
  }
}
int64_t tm_halo_width(void* state) {
  auto& s = *static_cast<State*>(state);
  return s.kind == 0 ? static_cast<turbomace::CudaEngine*>(s.engine)->halo_width()
                     : static_cast<turbomace::CudaEngineF32*>(s.engine)->halo_width();
}

const tm_lammps_api kApi = {TM_LAMMPS_API_VERSION, tm_create, tm_destroy, tm_compute, tm_halo_width};

}  // namespace

const tm_lammps_api* turbomace_lammps_api() { return &kApi; }

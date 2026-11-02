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
  std::vector<int64_t> peer_off;  // device-local exchange: per image peer, prefix offsets (send = recv layout)
};

template <class Eng>
void run(State& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
         const int32_t* sender, const int32_t* receiver, int64_t n_send, const int32_t* send_rows,
         const int32_t* ghost_src, int64_t version, int64_t chunk, tm_exchange_fn exchange,
         void* user, double* node_energy, double* forces, double* virial) {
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
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list or new atoms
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
      e.prepare_graph(N, E, 1, s.species.u(), s.system.u(), snd.u(), rcv.u(), ish.u(), version, 0);
      ck(cudaDeviceSynchronize(), "graph build");
    }
    if (ghost_src) {  // every ghost is an image of an owned row here: one peer per image number (a source row
      // appears once per peer), send and recv rows aligned, so the engine's pack and unpack do the whole exchange
      std::vector<int32_t> seen(size_t(std::max<int64_t>(nlocal, 1)), 0);
      std::vector<std::vector<int32_t>> src, dst;
      for (int64_t k = 0; k < nghost; ++k) {
        const int32_t r = ghost_src[k];
        if (r < 0 || r >= nlocal) throw std::runtime_error("ghost_src names a row that is not owned");
        const int p = seen[size_t(r)]++;
        if (p >= int(src.size())) {
          src.emplace_back();
          dst.emplace_back();
        }
        src[size_t(p)].push_back(r);
        dst[size_t(p)].push_back(int32_t(nlocal + k));
      }
      std::vector<int32_t> sidx, ridx;
      s.peer_off.assign(1, 0);
      for (size_t p = 0; p < src.size(); ++p) {
        sidx.insert(sidx.end(), src[p].begin(), src[p].end());
        ridx.insert(ridx.end(), dst[p].begin(), dst[p].end());
        s.peer_off.push_back(int64_t(sidx.size()));
      }
      if (src.empty()) s.peer_off.push_back(0);
      s.send_idx.ensure(std::max<size_t>(sidx.size(), 1) * 4);
      s.recv_idx.ensure(std::max<size_t>(ridx.size(), 1) * 4);
      if (!sidx.empty()) {
        ck(cudaMemcpy(s.send_idx.p, sidx.data(), sidx.size() * 4, cudaMemcpyHostToDevice), "copy image sources");
        ck(cudaMemcpy(s.recv_idx.p, ridx.data(), ridx.size() * 4, cudaMemcpyHostToDevice), "copy image rows");
      }
    } else {  // the halo rows, one peer (LAMMPS moves the rows): the border rows out, all ghosts in
      s.peer_off.clear();
      std::vector<int32_t> gh(size_t(std::max<int64_t>(nghost, 1)));
      std::iota(gh.begin(), gh.end(), int32_t(nlocal));
      s.send_idx.ensure(size_t(std::max<int64_t>(n_send, 1)) * 4);
      s.recv_idx.ensure(gh.size() * 4);
      if (n_send) ck(cudaMemcpy(s.send_idx.p, send_rows, size_t(n_send) * 4, cudaMemcpyHostToDevice), "copy send rows");
      ck(cudaMemcpy(s.recv_idx.p, gh.data(), gh.size() * 4, cudaMemcpyHostToDevice), "copy ghost rows");
    }
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  const int64_t rows = std::max<int64_t>({ghost_src ? nghost : n_send, nghost, 1});
  const int64_t cap = rows * std::max<int64_t>(chunk, 1);
  s.sendbuf.ensure(size_t(cap) * esz);
  if (ghost_src) {  // one buffer: the packed source rows are the ghost rows' data (and back)
    struct Nop {
      void operator()(int, int64_t) const {}
    };
    e.set_halo(s.peer_off, s.send_idx.u(), s.peer_off, s.recv_idx.u(), s.sendbuf.u(), s.sendbuf.u(), cap, Nop{});
  }
  if (!ghost_src) {
  s.recvbuf.ensure(size_t(cap) * esz);
  s.hsend.ensure(size_t(cap) * esz);
  s.hrecv.ensure(size_t(cap) * esz);
  auto cb = [&s, n_send, nghost, esz, exchange, user](int kind, int64_t width) {
    const int64_t ns = kind == 0 ? n_send : nghost, nr = kind == 0 ? nghost : n_send;
    if (ns) ck(cudaMemcpy(s.hsend.p, s.sendbuf.p, size_t(ns * width) * esz, cudaMemcpyDeviceToHost), "halo out");
    exchange(user, kind, width, int(esz), s.hsend.p, s.hrecv.p);
    if (nr) ck(cudaMemcpy(s.recvbuf.p, s.hrecv.p, size_t(nr * width) * esz, cudaMemcpyHostToDevice), "halo in");
  };
  e.set_halo({0, n_send}, s.send_idx.u(), {0, nghost}, s.recv_idx.u(), s.sendbuf.u(), s.recvbuf.u(), cap, cb);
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
               const int32_t* sender, const int32_t* receiver, int64_t n_send, const int32_t* send_rows,
               const int32_t* ghost_src, int64_t version, int64_t chunk,
               tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial, char* err,
               int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (s.kind == 0)
      run<turbomace::CudaEngine>(s, nlocal, nghost, E, x, species, sender, receiver, n_send, send_rows, ghost_src, version,
                                 chunk, exchange, user,
                                 node_energy, forces, virial);
    else
      run<turbomace::CudaEngineF32>(s, nlocal, nghost, E, x, species, sender, receiver, n_send, send_rows, ghost_src, version,
                                    chunk, exchange, user, node_energy, forces, virial);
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

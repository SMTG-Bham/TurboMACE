// The C function table behind turbomace/lammps_api.h (#40): the LAMMPS pair styles load a .tmace file with
// the native reader and drive the CUDA engine (or, with TM_LOAD_METAL, the Metal engine; with any other device
// < 0, the CPU engine) through it. Built into libturbomace_lammps (no Python).
#include "turbomace/lammps_api.h"

#ifdef TURBOMACE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef TURBOMACE_CUDA
#include "turbomace/cuda_engine.hpp"
#include "../src/cuda/cuda_buffer.hpp"
#endif
#ifdef TURBOMACE_METAL
#include "turbomace/metal_engine.hpp"
#endif
#include "lammps_cpu.hpp"
#include "turbomace/tmace_reader.hpp"

namespace {

enum Kind { kCuda64 = 0, kCuda32 = 1, kCpu64 = 2, kCpu32 = 3, kMetal = 4 };

#ifdef TURBOMACE_CUDA
// the engine's CUDA error classes (cuda_buffer.hpp): an allocation failure is cuda_detail::OutOfMemory
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) turbomace::cuda_detail::throw_cuda_error(e, std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buf : turbomace::cuda_detail::DeviceBuffer<char> {
  void ensure(size_t bytes) {
    if (bytes > n) ensure_exact(std::max<size_t>(bytes, 16));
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

#endif  // TURBOMACE_CUDA

struct State {
  void* engine = nullptr;  // owned, by kind: CudaEngine, CudaEngineF32, Engine (CPU), f32::Engine (CPU), MetalEngine
  int kind = 0, device = 0;
  std::vector<int> atomic_numbers;
  double r_max = 0.0;
  bool node_inputs = false;
  // polar models (#429, set_polar): the structure's inputs and the all-reduce over the ranks
  bool long_range = false, polar_set = false, polar_first = false;
  double cell[9] = {0}, pbc[3] = {1, 1, 1}, total_charge = 0.0, total_spin = 1.0;
  tm_allreduce_fn allreduce = nullptr;
  void* allreduce_user = nullptr;
#ifdef TURBOMACE_CUDA
  Buf pos, species, system, energy, forces, virial, node_e, send_idx, recv_idx, sendbuf, recvbuf, cells, atom_vir;
  Pinned hsend, hrecv, hred;  // hred: the polar all-reduce staged through the host (#429)
#endif
  int64_t version = -1, n_rows = -1, n_edges = -1;
  std::vector<int64_t> send_off, recv_off;  // the halo of the current graph version (copied from the spec)
  int64_t n_self = 0, n_peers = 0;          // peers with peer_rank -1 first
  TmLammpsCpu cpu;  // CPU engines
  // Metal: the graph folded onto the owned rows (senders are owners, the bond vector rides in the shift)
  std::vector<int32_t> owner, m_sender, m_system;
  std::vector<double> m_shifts;
  std::vector<double> atom_vir9;  // the per-atom virials of a call that asks for them, [rows][9] (#429)
};

#ifdef TURBOMACE_CUDA

template <class Eng>
void run(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
         const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo, int64_t version, int64_t chunk,
         tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial,
         double* atom_virial9) {
  Eng& e = *static_cast<Eng*>(s.engine);
  ck(cudaSetDevice(s.device), "cudaSetDevice");
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  const bool din = flags & TM_DEVICE_INPUTS, dout = flags & TM_DEVICE_OUTPUTS, dex = flags & TM_DEVICE_EXCHANGE;
  const cudaMemcpyKind in_kind = din ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  const cudaMemcpyKind out_kind = dout ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  const size_t esz = s.kind == 1 ? sizeof(float) : sizeof(double);
  uintptr_t pos = reinterpret_cast<uintptr_t>(x);  // device positions are used in place
  if (!din) {
    s.pos.ensure(size_t(N) * 3 * sizeof(double));
    ck(cudaMemcpy(s.pos.p, x, size_t(N) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy positions");
    pos = s.pos.u();
  }
  if (!s.cells.p) {  // image cells for the engine's packed shifts: every shift is zero (ghosts carry images)
    s.cells.ensure(9 * sizeof(double));
    ck(cudaMemset(s.cells.p, 0, 9 * sizeof(double)), "zero cells");
  }
  e.set_image_cells(s.cells.u());
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    s.species.ensure(size_t(N) * 4);
    s.system.ensure(size_t(N) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(N) * 4, in_kind), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(N) * 4), "zero systems");
    {  // the engine builds and owns the graph (packed one-byte image shifts); the edge arrays are freed after
      Buf snd, rcv, ish;
      snd.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
      rcv.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
      ish.ensure(size_t(std::max<int64_t>(E, 1)) * 3 * 4);
      if (E) {
        ck(cudaMemcpy(snd.p, sender, size_t(E) * 4, in_kind), "copy senders");
        ck(cudaMemcpy(rcv.p, receiver, size_t(E) * 4, in_kind), "copy receivers");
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
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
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
  // `chunk` comes from the C API unclamped (#490): rows x columns x element bytes is checked before it sizes the
  // buffers, so a product that wraps cannot allocate a small buffer the engine then fills to `cap` (a few compares)
  const int64_t halo_rows = std::max<int64_t>({ns, nr, 1}), halo_cols = std::max<int64_t>(chunk, 1);
  if (halo_cols > std::numeric_limits<int64_t>::max() / int64_t(esz) / halo_rows)
    throw std::overflow_error("halo exchange: rows x columns (chunk) x element size exceeds the integer range");
  const int64_t cap = halo_rows * halo_cols;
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
    if (!dex) {
      s.hsend.ensure(size_t(std::max<int64_t>({ns - s0, nr - r0, 1}) * std::max<int64_t>(chunk, 1)) * esz);
      s.hrecv.ensure(size_t(std::max<int64_t>({ns - s0, nr - r0, 1}) * std::max<int64_t>(chunk, 1)) * esz);
    }
    auto cb = [&s, esz, exchange, user, ns, nr, s0, r0, dex](int kind, int64_t w) {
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
      if (dex) {  // GPU-aware MPI: the peers' rows straight from and into the engine's buffers
        ck(cudaDeviceSynchronize(), "halo pack");
        exchange(user, kind, w, int(esz), sb + size_t(out0 * w) * esz, rb + size_t(in0 * w) * esz);
        ck(cudaDeviceSynchronize(), "image rows");
        return;
      }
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
  struct Clear {  // the halo and the per-atom virial output (#429) only for this call
    Eng& e;
    ~Clear() {
      e.clear_halo();
      e.set_atom_virial_output(0);
    }
  } clear{e};
  s.energy.ensure(sizeof(double));
  s.forces.ensure(size_t(N) * 3 * sizeof(double));
  s.virial.ensure(9 * sizeof(double));
  s.node_e.ensure(size_t(N) * sizeof(double));
  if (atom_virial9) {
    s.atom_vir.ensure(size_t(N) * 9 * sizeof(double));
    e.set_atom_virial_output(s.atom_vir.u());
  }
  if (s.long_range) {  // a polar model (#429): the structure's inputs, and its long-range sums over the ranks
    if (!s.polar_set) throw std::invalid_argument("a polar model needs set_polar (cell, charge, spin) before compute");
    const double field[3] = {0.0, 0.0, 0.0};
    e.set_system_inputs(1, s.cell, s.pbc, &s.total_charge, &s.total_spin, field);
    e.set_halo_allreduce(  // after set_halo, which resets it; the engine has synchronised its stream
        [&s, dex](uintptr_t p, int64_t n) {
          if (dex) {  // a GPU-aware MPI sums the device buffer in place
            s.allreduce(s.allreduce_user, reinterpret_cast<double*>(p), n, 1);
            return;
          }
          const size_t b = size_t(n) * sizeof(double);
          s.hred.ensure(b);
          ck(cudaMemcpy(s.hred.p, reinterpret_cast<void*>(p), b, cudaMemcpyDeviceToHost), "polar sums out");
          s.allreduce(s.allreduce_user, static_cast<double*>(s.hred.p), n, 0);
          ck(cudaMemcpy(reinterpret_cast<void*>(p), s.hred.p, b, cudaMemcpyHostToDevice), "polar sums in");
        },
        s.polar_first);
  }
  e.compute(N, E, 1, pos, s.species.u(), s.system.u(), 0, 0, 0, version, true, virial != nullptr,
            s.energy.u(), s.forces.u(), s.virial.u(), s.node_e.u(), 0);
  if (atom_virial9) {
    ck(cudaDeviceSynchronize(), "compute");
    ck(cudaMemcpy(atom_virial9, s.atom_vir.p, size_t(N) * 9 * sizeof(double), cudaMemcpyDeviceToHost),
       "per-atom virials");
  }
  ck(cudaDeviceSynchronize(), "compute");
  if (nlocal) ck(cudaMemcpy(node_energy, s.node_e.p, size_t(nlocal) * sizeof(double), out_kind), "energies");
  ck(cudaMemcpy(forces, s.forces.p, size_t(N) * 3 * sizeof(double), out_kind), "forces");
  if (virial) ck(cudaMemcpy(virial, s.virial.p, 9 * sizeof(double), cudaMemcpyDeviceToHost), "virial");
}
#endif  // TURBOMACE_CUDA

#ifdef TURBOMACE_METAL
// The Metal engine has no halo exchange, so on one MPI rank (every ghost a periodic image of an owned atom) the
// ghosts fold onto their owners: an edge from ghost g to owned atom i becomes an edge from owner(g) with the shift
// x[owner(g)] - x[g] (the engine's vector is x[i] - x[sender] + shift = x[i] - x[g]). The engine then sees a
// periodic graph of the owned atoms, as the Metal ASE path does; ghost forces are already summed into the owners,
// so the ghost rows get zeros. The shifts follow the positions every call (a changing box moves the images).
void run_metal(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
               const int32_t* species, const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo,
               int64_t version, double* node_energy, double* forces, double* virial) {
  if (flags & (TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS | TM_DEVICE_EXCHANGE))
    throw std::invalid_argument("device pointers need a CUDA engine (this model was loaded on the Metal GPU, "
                                "which takes host arrays)");
  auto& e = *static_cast<turbomace::MetalEngine*>(s.engine);
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    s.version = -1;  // until the fold below is complete
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    if (s.n_self != s.n_peers)
      throw std::runtime_error("the Metal engine runs on one MPI rank: this rank has ghost atoms owned by other "
                               "ranks (run LAMMPS on a single rank, or use device cpu or cuda)");
    s.owner.assign(size_t(N), -1);
    std::iota(s.owner.begin(), s.owner.begin() + nlocal, 0);
    const int64_t ns = s.send_off[size_t(s.n_self)];  // image peers: send and ghost rows pair up in order
    for (int64_t k = 0; k < ns; ++k) {
      const int32_t own = halo->send_rows[k], g = halo->recv_rows[k];
      if (own < 0 || own >= nlocal || g < nlocal || g >= N)
        throw std::runtime_error("halo rows out of range (image peers send owned rows to ghost rows)");
      s.owner[size_t(g)] = own;
    }
    s.m_sender.resize(size_t(E));
    for (int64_t k = 0; k < E; ++k) {
      const int32_t snd = sender[k], rcv = receiver[k];
      if (snd < 0 || snd >= N || rcv < 0 || rcv >= nlocal)
        throw std::runtime_error("edge rows out of range (senders are rows, receivers owned rows)");
      const int32_t own = s.owner[size_t(snd)];
      if (own < 0)
        throw std::runtime_error("ghost row " + std::to_string(snd) + " is a neighbour but not in the halo");
      s.m_sender[size_t(k)] = own;
    }
    s.m_system.assign(size_t(std::max<int64_t>(nlocal, 1)), 0);
    s.m_shifts.resize(size_t(std::max<int64_t>(E, 1)) * 3);
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  for (int64_t k = 0; k < E; ++k) {
    const int64_t g = sender[k], own = s.m_sender[size_t(k)];
    for (int c = 0; c < 3; ++c) s.m_shifts[size_t(3 * k + c)] = g == own ? 0.0 : x[3 * own + c] - x[3 * g + c];
  }
  std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
  if (nlocal == 0) {
    if (virial) std::fill(virial, virial + 9, 0.0);
    return;
  }
  double energy = 0.0;
  e.compute(nlocal, E, 1, x, species, s.m_system.data(), s.m_sender.data(), receiver, s.m_shifts.data(), version,
            true, virial != nullptr, &energy, forces, virial, node_energy);
}
#endif  // TURBOMACE_METAL

void set_err(char* err, int errlen, const char* msg) {
  if (err && errlen > 0) {
    std::strncpy(err, msg, size_t(errlen) - 1);
    err[errlen - 1] = 0;
  }
}

#ifdef TURBOMACE_CUDA
template <class Eng>
void* build(const turbomace::tmace::Lowered& L, int device, double tol, int64_t budget) {
  auto e = std::make_unique<Eng>(L.n_values, L.n_elements, L.sh_lmax, L.r_max, device);
  turbomace::Options o;
  o.spline = true;
  o.spline_tol = tol;
  o.spline_mem_budget = budget;
  e->set_options(o);
  turbomace::tmace::add_ops(*e, L);
  return e.release();
}
#endif

void* tm_load(const char* path, int fp32, int device, double tol, int64_t budget, char* err, int errlen) {
  try {
    if (!path) throw std::invalid_argument("no model path");
    if (tol <= 0) tol = 1e-7;
    const int64_t MiB = int64_t(1) << 20;
    const turbomace::tmace::Lowered L = turbomace::tmace::read(path);
    // polar models (#429): the CUDA engine all-reduces the long-range sums over the ranks; the CPU and Metal engines
    // do not run them with a halo
    if (L.long_range && device < 0)
      throw std::invalid_argument("polar (long-range electrostatic) models run on CUDA only in pair_style turbomace "
                                  "(device cuda)");
    auto s = std::make_unique<State>();
    s->device = device;
    s->atomic_numbers = L.atomic_numbers;
    s->r_max = L.r_max;
    s->node_inputs = L.node_inputs;
    s->long_range = L.long_range;
    if (device == TM_LOAD_METAL) {
#ifdef TURBOMACE_METAL
      if (!fp32)
        throw std::invalid_argument("the Metal engine computes in float32 (Apple GPUs have no float64): use "
                                    "precision fp32");
      if (budget <= 0) budget = 512 * MiB;  // turbomace.model.default_spline_budget for Metal
      auto e = std::make_unique<turbomace::MetalEngine>(L.n_values, L.n_elements, L.sh_lmax, L.r_max, 0);
      turbomace::Options o;
      o.spline = true;
      o.spline_tol = tol;
      o.spline_mem_budget = budget;
      e->set_options(o);
      turbomace::tmace::add_ops(*e, L);
      s->kind = kMetal;
      s->engine = e.release();
      return s.release();
#else
      throw std::runtime_error("libturbomace_lammps was built without the Metal backend (macOS only)");
#endif
    }
    if (device < 0) {  // CPU (turbomace.model.default_spline_budget: 4 GiB, #491; over it the exact radial MLP)
      if (budget <= 0) budget = 4096 * MiB;
      s->kind = fp32 ? kCpu32 : kCpu64;
      s->engine = fp32 ? tm_cpu_build_32(L, tol, budget) : tm_cpu_build_64(L, tol, budget);
      return s.release();
    }
#ifdef TURBOMACE_CUDA
    ck(cudaSetDevice(device), "cudaSetDevice");
    if (budget <= 0) {  // turbomace.model.default_spline_budget for CUDA
      cudaDeviceProp prop{};
      ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
      budget = std::min<int64_t>(4096 * MiB, std::max<int64_t>(512 * MiB, int64_t(prop.totalGlobalMem / 16)));
    }
    s->kind = fp32 ? kCuda32 : kCuda64;
    s->engine = fp32 ? build<turbomace::CudaEngineF32>(L, device, tol, budget)
                     : build<turbomace::CudaEngine>(L, device, tol, budget);
    return s.release();
#else
    throw std::runtime_error("libturbomace_lammps was built without CUDA: load on the CPU (device < 0)");
#endif
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return nullptr;
  }
}
void tm_destroy(void* state) {
  auto* s = static_cast<State*>(state);
  if (!s) return;
  switch (s->kind) {
#ifdef TURBOMACE_CUDA
    case kCuda64: cudaSetDevice(s->device); delete static_cast<turbomace::CudaEngine*>(s->engine); break;
    case kCuda32: cudaSetDevice(s->device); delete static_cast<turbomace::CudaEngineF32*>(s->engine); break;
#endif
    case kCpu64: tm_cpu_report_64(s->engine, s->cpu); tm_cpu_destroy_64(s->engine); break;
    case kCpu32: tm_cpu_report_32(s->engine, s->cpu); tm_cpu_destroy_32(s->engine); break;
#ifdef TURBOMACE_METAL
    case kMetal: delete static_cast<turbomace::MetalEngine*>(s->engine); break;
#endif
    default: break;
  }
  delete s;
}
int tm_compute(void* state, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
               const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo, int64_t version, int64_t chunk,
               tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial,
               double* atom_virial, char* err, int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    const int64_t rows = std::max<int64_t>(nlocal + nghost, 0);
    double* av9 = nullptr;  // the engines' [rows][9] per-atom virials, to atom_virial's [rows][6] below (#429)
    if (atom_virial) {
      if (s.kind == kMetal)
        throw std::invalid_argument("per-atom virials are not available on the Metal engine (use device cpu or cuda)");
      s.atom_vir9.assign(size_t(std::max<int64_t>(rows, 1)) * 9, 0.0);
      av9 = s.atom_vir9.data();
    }
    switch (s.kind) {
#ifdef TURBOMACE_CUDA
      case kCuda64:
        run<turbomace::CudaEngine>(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk,
                                   exchange, user, node_energy, forces, virial, av9);
        break;
      case kCuda32:
        run<turbomace::CudaEngineF32>(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk,
                                      exchange, user, node_energy, forces, virial, av9);
        break;
#endif
      case kCpu64:
      case kCpu32:
        if (flags & (TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS | TM_DEVICE_EXCHANGE))
          throw std::invalid_argument("device pointers need a CUDA engine (this model was loaded on the CPU)");
        (s.kind == kCpu64 ? tm_cpu_run_64 : tm_cpu_run_32)(s.engine, s.cpu, nlocal, nghost, E, x, species, sender,
                                                           receiver, halo, version, chunk, exchange, user,
                                                           node_energy, forces, virial, av9);
        break;
#ifdef TURBOMACE_METAL
      case kMetal:
        run_metal(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, node_energy, forces,
                  virial);
        break;
#endif
      default: throw std::logic_error("bad engine kind");
    }
    if (atom_virial)  // xx yy zz xy xz yz of the symmetric [3][3]
      for (int64_t i = 0; i < rows; ++i) {
        const double* w = av9 + 9 * i;
        double* o = atom_virial + 6 * i;
        o[0] = w[0];
        o[1] = w[4];
        o[2] = w[8];
        o[3] = w[1];
        o[4] = w[2];
        o[5] = w[5];
      }
    return 0;
  } catch (const std::exception& ex) {
    s.version = -1;  // rebuild everything next time
    set_err(err, errlen, ex.what());
    return 1;
  }
}
void tm_info(void* state, tm_model_info* out) {
  auto& s = *static_cast<State*>(state);
  out->r_max = s.r_max;
  out->n_elements = int(s.atomic_numbers.size());
  out->atomic_numbers = s.atomic_numbers.data();
  switch (s.kind) {
#ifdef TURBOMACE_CUDA
    case kCuda64: out->halo_width = static_cast<turbomace::CudaEngine*>(s.engine)->halo_width(); break;
    case kCuda32: out->halo_width = static_cast<turbomace::CudaEngineF32*>(s.engine)->halo_width(); break;
#endif
    case kCpu64: out->halo_width = tm_cpu_halo_width_64(s.engine); break;
    case kCpu32: out->halo_width = tm_cpu_halo_width_32(s.engine); break;
    default: out->halo_width = 0;  // Metal: no exchange (one rank)
  }
  out->node_inputs = s.node_inputs ? 1 : 0;
  out->on_cpu = s.kind == kCpu64 || s.kind == kCpu32;
  out->on_metal = s.kind == kMetal;
  out->long_range = s.long_range ? 1 : 0;
}

int tm_set_polar(void* state, const double* cell, const int* pbc, double total_charge, double total_spin,
                 tm_allreduce_fn allreduce, void* user, int first, char* err, int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (!s.long_range) throw std::invalid_argument("set_polar: not a polar model");
    if (!cell || !pbc || !allreduce) throw std::invalid_argument("set_polar needs the cell, pbc and allreduce");
    if (!(pbc[0] && pbc[1] && pbc[2]))
      throw std::invalid_argument("polar models need a box periodic in all three directions in pair_style turbomace: "
                                  "the long-range sums of open and slab boxes need every atom on every rank");
    if (!std::isfinite(total_charge) || !std::isfinite(total_spin) || total_spin < 1.0)
      throw std::invalid_argument("set_polar: the total charge must be finite and the spin multiplicity at least 1");
    for (int k = 0; k < 9; ++k)
      if (!std::isfinite(cell[k])) throw std::invalid_argument("set_polar: the cell must be finite");
    std::copy(cell, cell + 9, s.cell);
    for (int k = 0; k < 3; ++k) s.pbc[k] = 1.0;
    s.total_charge = total_charge;
    s.total_spin = total_spin;
    s.allreduce = allreduce;
    s.allreduce_user = user;
    s.polar_first = first != 0;
    s.polar_set = true;
    return 0;
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return 1;
  }
}

int tm_set_option(void* state, const char* name, int64_t value, char* err, int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (!name || std::string(name) != "conv_ghbuf")
      throw std::invalid_argument(std::string("unknown option ") + (name ? name : "(null)"));
    if (value < -1 || value > 1) throw std::invalid_argument("conv_ghbuf must be -1 (auto), 0 or 1");
    switch (s.kind) {
#ifdef TURBOMACE_CUDA
      case kCuda64:
        cudaSetDevice(s.device);
        static_cast<turbomace::CudaEngine*>(s.engine)->set_conv_ghbuf(int(value));
        break;
      case kCuda32:
        cudaSetDevice(s.device);
        static_cast<turbomace::CudaEngineF32*>(s.engine)->set_conv_ghbuf(int(value));
        break;
#endif
      default: break;  // the CPU and Metal engines have no per-edge dE/dH buffer
    }
    return 0;
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return 1;
  }
}

int tm_cuda_devices(void) {
#ifdef TURBOMACE_CUDA
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n;
#else
  return 0;
#endif
}

int tm_metal_devices(void) {
#ifdef TURBOMACE_METAL
  try {
    return int(turbomace::MetalEngine::list_devices().size());
  } catch (...) {
    return 0;
  }
#else
  return 0;
#endif
}

const tm_lammps_api kApi = {TM_LAMMPS_API_VERSION, tm_load, tm_destroy, tm_info, tm_compute, tm_cuda_devices,
                         tm_set_option, tm_metal_devices, tm_set_polar};

}  // namespace

extern "C" __attribute__((visibility("default"))) const tm_lammps_api* turbomace_lammps_api(void) { return &kApi; }

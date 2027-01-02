// The C function table behind turbomace/lammps_api.h: the LAMMPS pair styles load a .tmace file with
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
#include "turbomace/cuda_fold.hpp"
#include "turbomace/cuda_neighbors.hpp"
#include "turbomace/nl_table.hpp"
#endif
#ifdef TURBOMACE_METAL
#include "turbomace/metal_engine.hpp"
#endif
#include "lammps_cpu.hpp"
#ifdef TURBOMACE_LAMMPS_HIP
#include "lammps_hip.hpp"
#endif
#ifdef TURBOMACE_LAMMPS_FD3
#include "turbomace/fourier_d3.hpp"
#endif
#include "turbomace/env.hpp"
#include "turbomace/tmace_reader.hpp"
#include "turbomace_build_info.h"

// Build provenance, read from the file by turbomace_doctor
extern "C" __attribute__((visibility("default"), used)) const char tm_lammps_build_info_marker[] =
    "TURBOMACE_BUILD_INFO_BEGIN" TM_BUILD_INFO_JSON "TURBOMACE_BUILD_INFO_END";

namespace {

enum Kind { kCuda64 = 0, kCuda32 = 1, kCpu64 = 2, kCpu32 = 3, kMetal = 4, kHip64 = 5, kHip32 = 6 };

#ifdef TURBOMACE_LAMMPS_HIP
using Hip64 = turbomace::hip_detail::LammpsHip<turbomace::HipNativeEngine, double>;
using Hip32 = turbomace::hip_detail::LammpsHip<turbomace::HipNativeEngineF32, float>;
#endif

#ifdef TURBOMACE_CUDA
// the engine's CUDA error classes (cuda_buffer.hpp): an allocation failure is cuda_detail::OutOfMemory
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) turbomace::cuda_detail::throw_cuda_error(e, std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buf : turbomace::cuda_detail::DeviceBuffer<char> {
  void ensure(size_t bytes) {
    if (bytes > n) ensure_exact(std::max<size_t>(bytes, 16));
  }
  // grow-only with an eighth to spare, for arrays whose size drifts from one neighbour list to the next
  void ensure_spare(size_t bytes) {
    if (bytes > n) ensure_exact(std::max<size_t>(bytes + bytes / 8, 16));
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

// The arrays of search_graph, about 90 bytes per row. Up to kKeepRows rows they stay from one neighbour list to the next.
struct SearchArrays {
  static constexpr int64_t kKeepRows = int64_t(1) << 20;
  Buf sys, tab, bin, wrap, xw, order, start, counts, ghosts, status, inverse, extent;
};

// The send buffers of other processes, mapped into this one (turbomace_lammps_peer_open).
struct PeerBuffers {
  std::vector<void*> p;
  void close() {
    for (void* q : p) cudaIpcCloseMemHandle(q);
    p.clear();
  }
  ~PeerBuffers() { close(); }
};

#endif  // TURBOMACE_CUDA

struct State {
  void* engine = nullptr;  // owned, by kind: CudaEngine, CudaEngineF32, Engine (CPU), f32::Engine (CPU), MetalEngine
  int kind = 0, device = 0;
  std::vector<int> atomic_numbers;
  double r_max = 0.0;
  bool node_inputs = false;
  // polar models (set_polar): the structure's inputs and the all-reduce over the ranks
  bool long_range = false, polar_set = false, polar_first = false;
  bool field_model = false;  // a MACEField model (set_field): the CPU, CUDA and Metal engines
  // a MACELES model: long_range too, so it takes the polar models' paths (set_polar's box; the CUDA engine's
  // latent Ewald op all-reduces its structure factors over the ranks, the CPU engines fold the ghosts on one rank)
  bool les = false;
  double cell[9] = {0}, pbc[3] = {1, 1, 1}, total_charge = 0.0, total_spin = 1.0, field[3] = {0, 0, 0};
  tm_allreduce_fn allreduce = nullptr;
  void* allreduce_user = nullptr;
#ifdef TURBOMACE_CUDA
  Buf pos, species, system, energy, forces, virial, node_e, send_idx, recv_idx, sendbuf, recvbuf, cells, atom_vir;
  Pinned hsend, hrecv, hred;  // hred: the polar all-reduce staged through the host
  PeerBuffers peers;
  // every ghost an image of an own row: the ghosts folded onto their owners (run_images)
  bool folded = false;  // the current graph is
  Buf f_sender, f_receiver, f_images, f_owner, f_ghost_images, f_flag;
  double f_cell[9] = {0};  // the box in `cells`
  bool f_cell_set = false;
  double search_cut = 0.0;  // turbomace_lammps_search: > 0: the engine finds the neighbours within this distance
  int search_pbc[3] = {1, 1, 1};
  bool searched = false;  // the current graph was
  std::unique_ptr<SearchArrays> search_arrays;
  int64_t n_calls = 0, n_builds = 0, n_engine_rows = 0;  // TM_LAMMPS_PROFILE=1: printed when the state goes
  int64_t f_refused = -1;  // the graph version run_images returned false for: it keeps its ghost rows
  // the engine's halo stays set from one neighbour list to the next; the exchange callback reads the call's
  // `exchange`, `user` and device_exchange from here
  bool halo_set = false, device_exchange = false;
  int64_t halo_chunk = -1;
#endif
  bool box_set = false;  // turbomace_lammps_set_box: this step's box, rows a, b, c
  double box[9] = {0};
  int64_t version = -1, n_rows = -1, n_edges = -1;
  std::vector<int64_t> send_off, recv_off;  // the halo of the current graph version (copied from the spec)
  int64_t n_self = 0, n_peers = 0;          // peers with peer_rank -1 first
  TmLammpsCpu cpu;  // CPU engines
  // Metal on one rank: the graph folded onto the owned rows (senders are owners, the bond vector rides in the shift)
  std::vector<int32_t> owner, m_sender, m_system, m_images;
  std::vector<double> m_shifts;
  // Metal with ghosts of other ranks: the engine's halo instead of the fold; the exchange of the call
  bool m_halo = false;
  std::vector<double> m_node_e;
  tm_exchange_fn exchange = nullptr;
  void* user = nullptr;
  std::vector<double> atom_vir9;  // the per-atom virials of a call that asks for them, [rows][9]
};

#ifdef TURBOMACE_CUDA

// The inverse of a box with rows a, b, c; false without a volume.
bool invert_box(const double* c, double* inv) {
  const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                     c[2] * (c[3] * c[7] - c[4] * c[6]);
  if (!(std::fabs(det) > 0.0)) return false;
  const double v[9] = {(c[4] * c[8] - c[5] * c[7]) / det, (c[2] * c[7] - c[1] * c[8]) / det,
                       (c[1] * c[5] - c[2] * c[4]) / det, (c[5] * c[6] - c[3] * c[8]) / det,
                       (c[0] * c[8] - c[2] * c[6]) / det, (c[2] * c[3] - c[0] * c[5]) / det,
                       (c[3] * c[7] - c[4] * c[6]) / det, (c[1] * c[6] - c[0] * c[7]) / det,
                       (c[0] * c[4] - c[1] * c[3]) / det};
  std::copy(v, v + 9, inv);
  return true;
}

// The engine's graph from its own neighbour search (turbomace_lammps_search), without edge arrays: the counts-only
// search of turbomace.neighbors on the device positions of rows [0, N), then prepare_graph_counts and the cell list
// from which the engine regenerates the edges, in the same order: once, to store them, while they take little of the
// device (faster per step), else for every tile of every call. Edges run into rows [0, nlocal) only. With ghosts
// of other ranks N includes every ghost and no axis is periodic; else N == nlocal and the box's images are found by
// the search. Returns the number of edges.
template <class Eng>
int64_t search_graph(State& s, Eng& e, int64_t N, int64_t nlocal, uintptr_t pos, int64_t version) {
  using turbomace::NlSys;
  if (!s.box_set) throw std::invalid_argument("the engine's neighbour search needs the box (turbomace_lammps_set_box)");
  size_t free_b = 0, total_b = 0;
  ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  if (double(free_b) < 300.0 * double(N) + double(size_t(1) << 30)) e.release_workspace();  // as turbomace.neighbors
  const size_t n = size_t(N), d = sizeof(double);
  const bool keep = N <= SearchArrays::kKeepRows;
  std::unique_ptr<SearchArrays> arrays = std::move(s.search_arrays);  // an error below frees them
  if (!arrays) arrays = std::make_unique<SearchArrays>();
  Buf &sys = arrays->sys, &tab = arrays->tab, &bin = arrays->bin, &wrap = arrays->wrap, &xw = arrays->xw;
  Buf &order = arrays->order, &start = arrays->start, &counts = arrays->counts, &ghosts = arrays->ghosts;
  Buf &status = arrays->status, &inverse = arrays->inverse, &extent = arrays->extent;
  auto room = [&](Buf& b, size_t bytes) { keep ? b.ensure_spare(bytes) : b.ensure(bytes); };
  const bool domain = nlocal < N;
  uint8_t pbc[3];
  for (int k = 0; k < 3; ++k) pbc[k] = !domain && s.search_pbc[k] ? 1 : 0;
  const uint8_t used = 1;
  double cinv[9], lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  if (!invert_box(s.box, cinv)) throw std::invalid_argument("neighbour search: the box has no volume");
  room(sys, n * 8);
  ck(cudaMemset(sys.p, 0, n * 8), "zero systems");
  if (!(pbc[0] && pbc[1] && pbc[2])) {  // the other axes are binned over the extent of the atoms
    inverse.ensure(9 * d);
    extent.ensure(8 * d);
    ck(cudaMemcpy(inverse.p, cinv, 9 * d, cudaMemcpyHostToDevice), "copy inverse box");
    turbomace::cuda_nl_extent(N, pos, sys.u(), inverse.u(), 1, extent.u(), 0);
    double ext[8];
    ck(cudaMemcpy(ext, extent.p, 8 * d, cudaMemcpyDeviceToHost), "extent");
    uint64_t bad;
    std::memcpy(&bad, ext + 7, 8);
    if (bad) throw std::runtime_error("neighbour search: nonfinite position");
    std::copy(ext, ext + 3, lo);
    std::copy(ext + 3, ext + 6, hi);
  }
  NlSys t{};
  int64_t bins = 0;
  int code = turbomace::nl_table_host(1, N, s.box, cinv, pbc, lo, hi, &used, s.search_cut, 0.0, &t, &bins);
  if (code == 3)
    code = turbomace::nl_table_host(1, N, s.box, cinv, pbc, lo, hi, &used, s.search_cut,
                                    std::cbrt((8.0 * double(N) + 64.0) / double(bins)), &t, &bins);
  if (code) throw std::runtime_error("neighbour search: no usable cell grid for this box and cutoff");
  tab.ensure(sizeof(NlSys));
  ck(cudaMemcpy(tab.p, &t, sizeof(NlSys), cudaMemcpyHostToDevice), "copy bin table");
  room(bin, n * 8);
  room(wrap, n * 12);
  room(xw, n * 3 * d);
  room(order, n * 8);
  room(start, size_t(bins + 1) * 8);
  int64_t st[4] = {0, 0, int64_t(1) << 62, 0};  // error bits, edges, smallest coincident pair
  status.ensure(sizeof(st));
  ck(cudaMemcpy(status.p, st, sizeof(st), cudaMemcpyHostToDevice), "search status");
  turbomace::cuda_nl_assign(N, pos, sys.u(), tab.u(), bin.u(), wrap.u(), xw.u(), status.u(), 0);
  turbomace::cuda_nl_sort(N, bins, bin.u(), order.u(), start.u(), 0);
  room(counts, n * 8);
  auto count = [&](Buf& c, int64_t receivers) {
    turbomace::cuda_nl_pairs(false, N, pos, sys.u(), tab.u(), bin.u(), wrap.u(), xw.u(), order.u(), start.u(),
                             s.search_cut, false, c.u(), 0, 0, 0, status.u(), status.u() + 16, 0, receivers);
  };
  count(counts, -1);
  if (domain) {  // the owned rows' neighbours, and how many of them are ghosts
    room(ghosts, n * 8);
    count(ghosts, nlocal);
    turbomace::cuda_nl_ghosts(N, nlocal, counts.u(), ghosts.u(), 0);
  }
  turbomace::cuda_nl_total(nlocal, counts.u(), status.u() + 8, 0);
  ck(cudaMemcpy(st, status.p, sizeof(st), cudaMemcpyDeviceToHost), "search status");
  if (st[0] & (1 | 16)) throw std::runtime_error("neighbour search: nonfinite position");
  if (st[0] & (2 | 8)) throw std::runtime_error("neighbour search: an atom is too many boxes away");
  if (st[0] & 4) throw std::runtime_error("neighbour search: two atoms at the same position");
  const int64_t E = st[1];
  if (!E) {  // no pairs: an ordinary empty graph
    e.prepare_graph(N, 0, 1, s.species.u(), s.system.u(), status.u(), status.u(), status.u(), version, 0);
  } else {
    // (36 bytes per edge: the stored list and its tile lists; TM_LAMMPS_STORE_EDGES=0 or 1 decides instead. fp64 tiles
    // need about twice the memory per atom, so there the edges get a smaller share)
    static const long long store = turbomace::env_int("TM_LAMMPS_STORE_EDGES", -1);
    const double share = std::is_same<Eng, turbomace::CudaEngineF32>::value ? 0.4 : 0.25;
    const bool fits = E <= int64_t(std::numeric_limits<int32_t>::max()) &&
                      (store > 0 || (store < 0 && 36.0 * double(E) < share * double(total_b)));
    if (e.regen_edges() != (fits ? 0 : -1)) e.set_regen_edges(fits ? 0 : -1);  // before the cell list, which 0 drops
    e.prepare_graph_counts(N, E, 1, s.species.u(), s.system.u(), counts.u(), version, 0, domain ? ghosts.u() : 0);
    e.set_cell_list(N, 1, pos, sys.u(), tab.u(), bin.u(), wrap.u(), xw.u(), order.u(), start.u(), bins + 1,
                    s.search_cut, false, 0);
  }
  ck(cudaDeviceSynchronize(), "graph build");
  if (keep) s.search_arrays = std::move(arrays);
  return E;
}

// Edge arrays are indexed with 32 bits
void check_edges(int64_t E) {
  if (E > int64_t(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument(
        std::to_string(E) + " neighbour pairs on one rank are more than the 2^31 - 1 of a LAMMPS neighbour list; the "
        "engine's own search has no such limit but does not run with pair_style hybrid, NULL types, neigh_modify "
        "exclude, molecular atom styles or TM_LAMMPS_SEARCH=0 (or use more ranks)");
}

// The engine without the halo an earlier graph of this state left set (the folds run without one).
template <class Eng>
void drop_halo(State& s) {
  if (s.halo_set) static_cast<Eng*>(s.engine)->clear_halo();
  s.halo_set = false;
}

// A polar model in a box open in some direction, or with an external field: one rank, the ghosts folded onto
// their owners (tm_fold_graph) so the engine runs the structure of the owned atoms, as compute(atoms) does. The
// halo path's long-range ops sum over the owned atoms only, which is right for the k-space sums of a fully periodic
// box but not for the real-space and slab sums or the field term, which see the ghost images as atoms. The edges'
// integer image indices follow from the folded shifts (lattice vectors of the box), and the engine forms the
// Cartesian shifts from the cell each call, so a changing box needs no new graph.
template <class Eng>
void run_folded(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
                const int32_t* species, const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo,
                int64_t version, double* node_energy, double* forces, double* virial) {
  Eng& e = *static_cast<Eng*>(s.engine);
  ck(cudaSetDevice(s.device), "cudaSetDevice");
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  if (flags & (TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS))
    throw std::invalid_argument("polar models in an open or slab box, or with a field, take host arrays");
  std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
  if (nlocal == 0) {
    if (virial) std::fill(virial, virial + 9, 0.0);
    return;
  }
  drop_halo<Eng>(s);
  const double* c = s.cell;  // rows a, b, c
  s.cells.ensure(9 * sizeof(double));
  ck(cudaMemcpy(s.cells.p, c, 9 * sizeof(double), cudaMemcpyHostToDevice), "copy cell");
  e.set_image_cells(s.cells.u());
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list or atoms
    s.version = -1;
    tm_fold_graph(halo, s.send_off, s.recv_off, s.n_self, s.n_peers, nlocal, nghost, E,
                  sender, receiver, "CUDA engine with a polar model in an open or slab box, or with a field",
                  s.owner, s.m_sender, s.m_system, s.m_shifts);
    tm_fold_shifts(s.m_sender, E, x, sender, s.m_shifts);
    // n with shift = n0 a + n1 b + n2 c: n = shift C^-1 (rows of C are a, b, c)
    double inv[9];
    if (!invert_box(c, inv)) throw std::invalid_argument("polar: the box has no volume");
    s.m_images.assign(size_t(std::max<int64_t>(E, 1)) * 3, 0);
    for (int64_t k = 0; k < E; ++k) {
      const double* d = &s.m_shifts[size_t(3 * k)];
      for (int j = 0; j < 3; ++j) {
        const double n = d[0] * inv[j] + d[1] * inv[3 + j] + d[2] * inv[6 + j];
        const double r = std::round(n);
        if (std::fabs(n - r) > 1e-3 || std::fabs(r) > 1e6)
          throw std::runtime_error("a folded ghost is not an image of its owner by a lattice vector of the box");
        s.m_images[size_t(3 * k + j)] = int32_t(r);
      }
    }
    s.species.ensure(size_t(nlocal) * 4);
    s.system.ensure(size_t(nlocal) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(nlocal) * 4, cudaMemcpyHostToDevice), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(nlocal) * 4), "zero systems");
    Buf snd, rcv, ish;
    snd.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
    rcv.ensure(size_t(std::max<int64_t>(E, 1)) * 4);
    ish.ensure(size_t(std::max<int64_t>(E, 1)) * 3 * 4);
    if (E) {
      ck(cudaMemcpy(snd.p, s.m_sender.data(), size_t(E) * 4, cudaMemcpyHostToDevice), "copy senders");
      ck(cudaMemcpy(rcv.p, receiver, size_t(E) * 4, cudaMemcpyHostToDevice), "copy receivers");
      ck(cudaMemcpy(ish.p, s.m_images.data(), size_t(E) * 3 * 4, cudaMemcpyHostToDevice), "copy images");
    }
    e.prepare_graph(nlocal, E, 1, s.species.u(), s.system.u(), snd.u(), rcv.u(), ish.u(), version, 0);
    ck(cudaDeviceSynchronize(), "graph build");
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  TmStageTiming& tt = s.cpu.timing;  // compute turbomace/timing
  tt.lap(TmStageTiming::Graph);
  s.pos.ensure(size_t(nlocal) * 3 * sizeof(double));
  ck(cudaMemcpy(s.pos.p, x, size_t(nlocal) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy positions");
  tt.lap(TmStageTiming::H2D);
  s.energy.ensure(sizeof(double));
  s.forces.ensure(size_t(nlocal) * 3 * sizeof(double));
  s.virial.ensure(9 * sizeof(double));
  s.node_e.ensure(size_t(nlocal) * sizeof(double));
  e.set_system_inputs(1, s.cell, s.pbc, &s.total_charge, &s.total_spin, s.field);
  tm_stage_hook(e, tt);
  e.compute(nlocal, E, 1, s.pos.u(), s.species.u(), s.system.u(), 0, 0, 0, version, true, virial != nullptr,
            s.energy.u(), s.forces.u(), s.virial.u(), s.node_e.u(), 0);
  ck(cudaDeviceSynchronize(), "compute");
  tt.engine_done();
  ck(cudaMemcpy(node_energy, s.node_e.p, size_t(nlocal) * sizeof(double), cudaMemcpyDeviceToHost), "energies");
  ck(cudaMemcpy(forces, s.forces.p, size_t(nlocal) * 3 * sizeof(double), cudaMemcpyDeviceToHost), "forces");
  if (virial) ck(cudaMemcpy(virial, s.virial.p, 9 * sizeof(double), cudaMemcpyDeviceToHost), "virial");
  tt.lap(TmStageTiming::D2H);
}

// An ordinary model whose ghosts are all images of this rank's own atoms (one rank, or a box with no other rank in
// reach): the same fold on the device, for host or device arrays. Without a halo the engine has its single-domain
// kernels and CUDA-graph replay, and no ghost rows. The edge arrays are kept between neighbour lists up to 2^23
// edges, like the engine's own build scratch, and freed after the build beyond that. Returns false, with nothing
// evaluated, when a ghost is not an image by a lattice vector of the box: the caller then keeps the ghost rows.
template <class Eng>
bool run_images(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
                const int32_t* species, const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo,
                int64_t version, double* node_energy, double* forces, double* virial, double* atom_virial9) {
  Eng& e = *static_cast<Eng*>(s.engine);
  ck(cudaSetDevice(s.device), "cudaSetDevice");
  const int64_t N = nlocal + nghost;
  const bool din = flags & TM_DEVICE_INPUTS, dout = flags & TM_DEVICE_OUTPUTS;
  const cudaMemcpyKind in_kind = din ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  TmStageTiming& tt = s.cpu.timing;  // compute turbomace/timing
  const bool search = E < 0;  // turbomace_lammps_search
  const bool rebuild = version != s.version || N != s.n_rows || (search ? !s.searched : E != s.n_edges) || !s.folded;
  if (search) E = s.n_edges;  // (of the current graph)
  uintptr_t pos = reinterpret_cast<uintptr_t>(x);  // device positions are used in place
  if (!din) {
    const int64_t rows = rebuild && !search ? N : nlocal;  // the ghosts' only tell a new graph which images they are
    s.pos.ensure_spare(size_t(N) * 3 * sizeof(double));
    ck(cudaMemcpy(s.pos.p, x, size_t(rows) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy positions");
    pos = s.pos.u();
  }
  if (!s.f_cell_set || !std::equal(s.box, s.box + 9, s.f_cell)) {
    s.cells.ensure(9 * sizeof(double));
    ck(cudaMemcpy(s.cells.p, s.box, 9 * sizeof(double), cudaMemcpyHostToDevice), "copy box");
    std::copy(s.box, s.box + 9, s.f_cell);
    s.f_cell_set = true;
  }
  tt.lap(TmStageTiming::H2D);
  auto built = [&] {
    s.folded = true;
    s.searched = search;
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
    s.n_engine_rows = nlocal;
    ++s.n_builds;
  };
  if (rebuild && search) {  // the periodic structure of the owned atoms: no ghosts and no edges from LAMMPS
    s.version = -1;
    s.species.ensure_spare(size_t(nlocal) * 4);
    s.system.ensure_spare(size_t(nlocal) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(nlocal) * 4, in_kind), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(nlocal) * 4), "zero systems");
    drop_halo<Eng>(s);
    e.set_owned_rows(-1, -1);
    e.set_image_cells(s.cells.u());
    e.set_order_positions(pos);
    E = search_graph<Eng>(s, e, nlocal, nlocal, pos, version);
    built();
  } else if (rebuild) {
    check_edges(E);
    s.version = -1;
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    const int64_t ng = s.send_off.back();
    s.send_idx.ensure_spare(size_t(std::max<int64_t>(ng, 1)) * 4);
    s.recv_idx.ensure_spare(size_t(std::max<int64_t>(ng, 1)) * 4);
    if (ng) {
      ck(cudaMemcpy(s.send_idx.p, halo->send_rows, size_t(ng) * 4, cudaMemcpyHostToDevice), "copy owner rows");
      ck(cudaMemcpy(s.recv_idx.p, halo->recv_rows, size_t(ng) * 4, cudaMemcpyHostToDevice), "copy ghost rows");
    }
    const size_t eb = size_t(std::max<int64_t>(E, 1)) * 4;
    s.species.ensure_spare(size_t(nlocal) * 4);
    s.system.ensure_spare(size_t(nlocal) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(nlocal) * 4, in_kind), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(nlocal) * 4), "zero systems");
    s.f_owner.ensure_spare(size_t(N) * 4);
    s.f_ghost_images.ensure_spare(size_t(N) * 3 * 4);
    s.f_flag.ensure(sizeof(int));
    const bool keep = E <= (int64_t(1) << 23);
    struct Free {  // large edge arrays only for the build (also when it throws)
      State& s;
      bool on;
      ~Free() {
        if (!on) return;
        s.f_sender = Buf();
        s.f_receiver = Buf();
        s.f_images = Buf();
      }
    } free_edges{s, !keep};
    auto room = [keep](Buf& b, size_t bytes) { keep ? b.ensure_spare(bytes) : b.ensure(bytes); };
    if (!keep) {  // room for the edges and the graph build next to the last plan, as in run()
      size_t free_b = 0, total_b = 0;
      ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
      if (double(free_b) < 84.0 * 1.1 * double(E) + double(size_t(1) << 30)) e.release_workspace();
    }
    room(s.f_sender, eb);
    room(s.f_images, 3 * eb);
    uintptr_t snd = reinterpret_cast<uintptr_t>(sender), rcv = reinterpret_cast<uintptr_t>(receiver);
    if (!din) {
      room(s.f_receiver, eb);
      if (E) {
        ck(cudaMemcpy(s.f_sender.p, sender, size_t(E) * 4, cudaMemcpyHostToDevice), "copy senders");
        ck(cudaMemcpy(s.f_receiver.p, receiver, size_t(E) * 4, cudaMemcpyHostToDevice), "copy receivers");
      }
      snd = s.f_sender.u();
      rcv = s.f_receiver.u();
    }
    const int bad = turbomace::cuda_fold_images(N, nlocal, ng, E, s.box, pos, s.send_idx.u(), s.recv_idx.u(), snd, rcv,
                                                s.f_owner.u(), s.f_ghost_images.u(), s.f_flag.u(), s.f_sender.u(),
                                                s.f_images.u(), 0);
    if (bad & 1) throw std::runtime_error("edge or halo rows out of range (senders are rows, receivers owned rows)");
    if (bad & 2) throw std::runtime_error("a ghost row is a neighbour but not in the halo");
    if (bad) {
      s.f_refused = version;
      return false;
    }
    drop_halo<Eng>(s);
    e.set_owned_rows(-1, -1);
    e.set_image_cells(s.cells.u());
    e.set_order_positions(pos);  // the graph's rows along a space-filling curve, as compute(atoms) orders them
    e.prepare_graph(nlocal, E, 1, s.species.u(), s.system.u(), s.f_sender.u(), rcv, s.f_images.u(), version, 0);
    ck(cudaDeviceSynchronize(), "graph build");
    built();
  }
  ++s.n_calls;
  e.set_image_cells(s.cells.u());
  tt.lap(TmStageTiming::Graph);
  uintptr_t frc = reinterpret_cast<uintptr_t>(forces), ne = reinterpret_cast<uintptr_t>(node_energy);
  if (!dout) {
    s.forces.ensure_spare(size_t(nlocal) * 3 * sizeof(double));
    s.node_e.ensure_spare(size_t(nlocal) * sizeof(double));
    frc = s.forces.u();
    ne = s.node_e.u();
  }
  s.energy.ensure(sizeof(double));
  s.virial.ensure(9 * sizeof(double));
  struct Clear {  // the per-atom virial output only for this call
    Eng& e;
    bool on;
    ~Clear() {
      if (on) e.set_atom_virial_output(0);
    }
  } clear{e, atom_virial9 != nullptr};
  if (atom_virial9) {
    s.atom_vir.ensure_spare(size_t(nlocal) * 9 * sizeof(double));
    e.set_atom_virial_output(s.atom_vir.u());
  }
  if (s.field_model) e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, s.field);
  tm_stage_hook(e, tt);
  e.compute(nlocal, E, 1, pos, s.species.u(), s.system.u(), 0, 0, 0, version, true, virial != nullptr, s.energy.u(),
            frc, s.virial.u(), ne, 0);
  ck(cudaDeviceSynchronize(), "compute");
  tt.engine_done();
  // the ghosts' forces and virials are already in their owners' rows
  if (dout) {
    if (nghost) ck(cudaMemset(forces + 3 * nlocal, 0, size_t(nghost) * 3 * sizeof(double)), "zero ghost forces");
  } else {
    ck(cudaMemcpy(node_energy, s.node_e.p, size_t(nlocal) * sizeof(double), cudaMemcpyDeviceToHost), "energies");
    ck(cudaMemcpy(forces, s.forces.p, size_t(nlocal) * 3 * sizeof(double), cudaMemcpyDeviceToHost), "forces");
    std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
  }
  if (atom_virial9) {
    ck(cudaMemcpy(atom_virial9, s.atom_vir.p, size_t(nlocal) * 9 * sizeof(double), cudaMemcpyDeviceToHost),
       "per-atom virials");
    std::fill(atom_virial9 + 9 * nlocal, atom_virial9 + 9 * N, 0.0);
  }
  if (virial) ck(cudaMemcpy(virial, s.virial.p, 9 * sizeof(double), cudaMemcpyDeviceToHost), "virial");
  tt.lap(TmStageTiming::D2H);
  return true;
}

template <class Eng>
void run(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x, const int32_t* species,
         const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo, int64_t version, int64_t chunk,
         tm_exchange_fn exchange, void* user, double* node_energy, double* forces, double* virial,
         double* atom_virial9) {
  if (s.long_range && s.polar_set &&
      (!(s.pbc[0] != 0.0 && s.pbc[1] != 0.0 && s.pbc[2] != 0.0) || s.field[0] != 0.0 || s.field[1] != 0.0 ||
       s.field[2] != 0.0)) {
    if (atom_virial9) throw std::invalid_argument("per-atom virials are not available for polar models");
    run_folded<Eng>(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, node_energy, forces,
                    virial);
    return;
  }
  if (s.box_set && !s.long_range && nlocal > 0 && version != s.f_refused && turbomace::env_on("TM_LAMMPS_FOLD") &&
      std::none_of(halo ? halo->peer_rank : nullptr, halo ? halo->peer_rank + halo->n_peers : nullptr,
                   [](int32_t r) { return r >= 0; }) &&
      run_images<Eng>(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, node_energy, forces,
                      virial, atom_virial9))
    return;
  Eng& e = *static_cast<Eng*>(s.engine);
  ck(cudaSetDevice(s.device), "cudaSetDevice");
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  const bool din = flags & TM_DEVICE_INPUTS, dout = flags & TM_DEVICE_OUTPUTS, dex = flags & TM_DEVICE_EXCHANGE;
  const cudaMemcpyKind in_kind = din ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  const cudaMemcpyKind out_kind = dout ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  const size_t esz = s.kind == 1 ? sizeof(float) : sizeof(double);
  TmStageTiming& tt = s.cpu.timing;  // compute turbomace/timing
  uintptr_t pos = reinterpret_cast<uintptr_t>(x);  // device positions are used in place
  if (!din) {
    s.pos.ensure_spare(size_t(N) * 3 * sizeof(double));
    ck(cudaMemcpy(s.pos.p, x, size_t(N) * 3 * sizeof(double), cudaMemcpyHostToDevice), "copy positions");
    pos = s.pos.u();
  }
  tt.lap(TmStageTiming::H2D);
  if (!s.cells.p) {  // image cells for the engine's packed shifts: every shift is zero (ghosts carry images)
    s.f_cell_set = false;
    s.cells.ensure(9 * sizeof(double));
    ck(cudaMemset(s.cells.p, 0, 9 * sizeof(double)), "zero cells");
  }
  e.set_image_cells(s.cells.u());
  const bool search = E < 0;  // turbomace_lammps_search
  const bool rebuild = version != s.version || N != s.n_rows || (search ? !s.searched : E != s.n_edges) || s.folded;
  if (search) E = s.n_edges;  // (of the current graph)
  if (rebuild) {  // a new neighbour list, halo or atoms
    if (!search) check_edges(E);
    s.folded = false;
    s.searched = search;
    s.version = -1;  // until the graph and the halo below are complete
    s.species.ensure_spare(size_t(N) * 4);
    s.system.ensure_spare(size_t(N) * 4);
    ck(cudaMemcpy(s.species.p, species, size_t(N) * 4, in_kind), "copy species");
    ck(cudaMemset(s.system.p, 0, size_t(N) * 4), "zero systems");
    if (search) {  // the ghosts are rows, so their positions carry the images
      e.set_owned_rows(nlocal, N);
      E = search_graph<Eng>(s, e, N, nlocal, pos, version);
    } else {  // the engine builds and owns the graph (packed one-byte image shifts); the edge arrays are kept for the next
       // neighbour list up to 2^23 edges, as in run_images, and freed after the build beyond that
      const size_t eb = size_t(std::max<int64_t>(E, 1)) * 4;
      const bool keep = E <= (int64_t(1) << 23);
      struct Free {
        State& s;
        bool on;
        ~Free() {
          if (!on) return;
          s.f_sender = Buf();
          s.f_receiver = Buf();
          s.f_images = Buf();
        }
      } free_edges{s, !keep};
      auto room = [keep](Buf& b, size_t bytes) { keep ? b.ensure_spare(bytes) : b.ensure(bytes); };
      if (!keep) {  // room for the edges and the graph build (about 84 bytes per edge) next to the last plan
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (double(free_b) < 84.0 * 1.1 * double(E) + double(size_t(1) << 30)) e.release_workspace();
      }
      room(s.f_images, 3 * eb);
      ck(cudaMemset(s.f_images.p, 0, 3 * eb), "zero image shifts");
      uintptr_t snd = reinterpret_cast<uintptr_t>(sender), rcv = reinterpret_cast<uintptr_t>(receiver);
      if (!din || !E) {
        room(s.f_sender, eb);
        room(s.f_receiver, eb);
        if (E) {
          ck(cudaMemcpy(s.f_sender.p, sender, size_t(E) * 4, cudaMemcpyHostToDevice), "copy senders");
          ck(cudaMemcpy(s.f_receiver.p, receiver, size_t(E) * 4, cudaMemcpyHostToDevice), "copy receivers");
        }
        snd = s.f_sender.u();
        rcv = s.f_receiver.u();
      }
      e.set_owned_rows(nlocal, N);  // ghosts after the owned atoms: tiled layers skip them
      e.prepare_graph(N, E, 1, s.species.u(), s.system.u(), snd, rcv, s.f_images.u(), version, 0);
      ck(cudaDeviceSynchronize(), "graph build");
    }
    // the halo peers: images of own rows first (device copies), then MPI peers
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
    s.send_idx.ensure_spare(size_t(std::max<int64_t>(ns, 1)) * 4);
    s.recv_idx.ensure_spare(size_t(std::max<int64_t>(nr, 1)) * 4);
    if (ns) ck(cudaMemcpy(s.send_idx.p, halo->send_rows, size_t(ns) * 4, cudaMemcpyHostToDevice), "copy send rows");
    if (nr) ck(cudaMemcpy(s.recv_idx.p, halo->recv_rows, size_t(nr) * 4, cudaMemcpyHostToDevice), "copy ghost rows");
    s.n_rows = s.n_engine_rows = N;
    s.n_edges = E;
    ++s.n_builds;
  }
  ++s.n_calls;
  tt.lap(TmStageTiming::Graph);
  s.exchange = exchange;  // this call's (the halo callback reads them)
  s.user = user;
  s.device_exchange = dex || (flags & TM_PEER_EXCHANGE);
  struct Failed {  // a call that throws leaves no halo and no graph behind: the next one sets both again
    State& s;
    int n_exc = std::uncaught_exceptions();
    ~Failed() {
      if (std::uncaught_exceptions() == n_exc) return;
      s.version = -1;
      try {
        drop_halo<Eng>(s);
      } catch (...) {
      }
    }
  } failed{s};
  if (rebuild || !s.halo_set || chunk != s.halo_chunk) {
    const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
    // `chunk` comes from the C API unclamped: rows x columns x element bytes is checked before it sizes the
    // buffers, so a product that wraps cannot allocate a small buffer the engine then fills to `cap`
    const int64_t halo_rows = std::max<int64_t>({ns, nr, 1}), halo_cols = std::max<int64_t>(chunk, 1);
    if (halo_cols > std::numeric_limits<int64_t>::max() / int64_t(esz) / halo_rows)
      throw std::overflow_error("halo exchange: rows x columns (chunk) x element size exceeds the integer range");
    const int64_t cap = halo_rows * halo_cols;
    s.sendbuf.ensure_spare(size_t(cap) * esz);
    if (s.n_self == s.n_peers) {
      // only images of own rows: send and receive layouts are the same, so one buffer is both and the engine's
      // pack and unpack kernels do the exchange (no copy, no host)
      struct Nop {
        void operator()(int, int64_t) const {}
      };
      e.set_halo(s.send_off, s.send_idx.u(), s.recv_off, s.recv_idx.u(), s.sendbuf.u(), s.sendbuf.u(), cap, Nop{});
    } else {
      // image peers: device copies; MPI peers: their rows staged through pinned host memory to the caller
      s.recvbuf.ensure_spare(size_t(cap) * esz);
      const int64_t s0 = s.send_off[size_t(s.n_self)], r0 = s.recv_off[size_t(s.n_self)];
      const size_t staged = size_t(std::max<int64_t>({ns - s0, nr - r0, 1}) * halo_cols) * esz;
      auto cb = [&s, esz, staged, ns, nr, s0, r0](int kind, int64_t w) {
        // compute turbomace/timing: the exchange from the packed rows on (the packing kernels are the pass's),
        // image copies, staging and MPI included
        struct Comm {
          TmStageTiming& t;
          int k;
          bool timed = t.on;
          TmStageTiming::clk::time_point c0;
          ~Comm() {
            if (timed)
              t.comm[k] += std::chrono::duration<double, std::milli>(TmStageTiming::clk::now() - c0).count();
          }
        } comm{s.cpu.timing, kind != 0};
        if (comm.timed) {
          ck(cudaDeviceSynchronize(), "halo pack");
          comm.c0 = TmStageTiming::clk::now();
        }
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
        if (s.device_exchange) {  // the peers' rows straight from and into the engine's buffers
          ck(cudaDeviceSynchronize(), "halo pack");
          s.exchange(s.user, kind, w, int(esz), sb + size_t(out0 * w) * esz, rb + size_t(in0 * w) * esz);
          ck(cudaDeviceSynchronize(), "image rows");
          return;
        }
        s.hsend.ensure(staged);
        s.hrecv.ensure(staged);
        if (out1 > out0)
          ck(cudaMemcpy(s.hsend.p, sb + size_t(out0 * w) * esz, size_t((out1 - out0) * w) * esz,
                        cudaMemcpyDeviceToHost),
             "halo out");
        s.exchange(s.user, kind, w, int(esz), s.hsend.p, s.hrecv.p);
        if (in1 > in0)
          ck(cudaMemcpy(rb + size_t(in0 * w) * esz, s.hrecv.p, size_t((in1 - in0) * w) * esz,
                        cudaMemcpyHostToDevice),
             "halo in");
        ck(cudaDeviceSynchronize(), "image rows");
      };
      e.set_halo(s.send_off, s.send_idx.u(), s.recv_off, s.recv_idx.u(), s.sendbuf.u(), s.recvbuf.u(), cap, cb);
    }
    s.halo_set = true;
    s.halo_chunk = chunk;
  }
  s.version = version;
  struct Clear {  // the per-atom virial output only for this call
    Eng& e;
    ~Clear() { e.set_atom_virial_output(0); }
  } clear{e};
  s.energy.ensure(sizeof(double));
  s.forces.ensure_spare(size_t(N) * 3 * sizeof(double));
  s.virial.ensure(9 * sizeof(double));
  s.node_e.ensure_spare(size_t(N) * sizeof(double));
  if (atom_virial9) {
    s.atom_vir.ensure_spare(size_t(N) * 9 * sizeof(double));
    e.set_atom_virial_output(s.atom_vir.u());
  }
  if (s.long_range) {  // a polar model: the structure's inputs, and its long-range sums over the ranks
    if (!s.polar_set) throw std::invalid_argument("a polar model needs set_polar (cell, charge, spin) before compute");
    e.set_system_inputs(1, s.cell, s.pbc, &s.total_charge, &s.total_spin, s.field);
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
  // a MACEField model: the structure's external field (set_field) on every row, owned and ghost (the field blocks
  // are row-local, so the ghosts' layer inputs, exchanged per layer, see the field their owners do)
  if (s.field_model) e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, s.field);
  tm_stage_hook(e, tt);
  e.compute(N, E, 1, pos, s.species.u(), s.system.u(), 0, 0, 0, version, true, virial != nullptr,
            s.energy.u(), s.forces.u(), s.virial.u(), s.node_e.u(), 0);
  ck(cudaDeviceSynchronize(), "compute");
  tt.engine_done();
  if (atom_virial9)
    ck(cudaMemcpy(atom_virial9, s.atom_vir.p, size_t(N) * 9 * sizeof(double), cudaMemcpyDeviceToHost),
       "per-atom virials");
  if (nlocal) ck(cudaMemcpy(node_energy, s.node_e.p, size_t(nlocal) * sizeof(double), out_kind), "energies");
  ck(cudaMemcpy(forces, s.forces.p, size_t(N) * 3 * sizeof(double), out_kind), "forces");
  if (virial) ck(cudaMemcpy(virial, s.virial.p, 9 * sizeof(double), cudaMemcpyDeviceToHost), "virial");
  tt.lap(TmStageTiming::D2H);
}
#endif  // TURBOMACE_CUDA

#ifdef TURBOMACE_METAL
// Two paths. One MPI rank (every ghost a periodic image of an owned atom): the ghosts fold onto their owners.
// An edge from ghost g to owned atom i becomes an edge from owner(g) with the shift x[owner(g)] - x[g] (the engine's
// vector is x[i] - x[sender] + shift = x[i] - x[g]); the engine then sees a periodic graph of the owned atoms, as the
// Metal ASE path does, and the ghost rows get zero forces (already summed into the owners). The shifts follow the
// positions every call (a changing box moves the images). Polar models take this path only (one rank).
// Ghosts owned by other ranks: the engine's halo (MetalEngine::set_halo), as the CPU engine. The graph holds the
// owned atoms and the ghosts (zero shifts: the ghosts carry the images), the layer inputs at the ghosts come from
// their owners through the caller's exchange (float32 rows in host memory: host-staged MPI, as Apple GPUs have no
// GPU-aware MPI), and the ghost rows get forces that LAMMPS sums back (newton pair). TM_LAMMPS_METAL_HALO=1 takes the
// halo path on one rank too (image copies only; for tests).
void run_metal(State& s, int flags, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
               const int32_t* species, const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo,
               int64_t version, int64_t chunk, tm_exchange_fn exchange, void* user, double* node_energy,
               double* forces, double* virial, double* atom_virial9) {
  if (flags & (TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS | TM_DEVICE_EXCHANGE))
    throw std::invalid_argument("device pointers need a CUDA engine (this model was loaded on the Metal GPU, "
                                "which takes host arrays)");
  if (atom_virial9 && s.long_range) throw std::invalid_argument("per-atom virials are not available for polar models");
  auto& e = *static_cast<turbomace::MetalEngine*>(s.engine);
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  // per-atom virials: [rows][9] in the caller's row order, set for this call only. The halo path writes every
  // row (a ghost's half of its edges, which newton pair sums back to the owner); the fold path writes the owned rows
  // (a folded edge's half goes to the owner directly, so the ghost rows stay zero, as their forces)
  struct Unset {
    turbomace::MetalEngine& e;
    ~Unset() { e.set_atom_virial_output(nullptr); }
  } unset{e};
  e.set_atom_virial_output(atom_virial9);
  s.exchange = exchange;  // this call's (the halo callback reads them)
  s.user = user;
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    s.version = -1;  // until the graph below is complete
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    static const bool force_halo = turbomace::env_flag("TM_LAMMPS_METAL_HALO");
    // polar and MACELES models: the halo only with other ranks (their sums over the ranks); one rank folds
    s.m_halo = s.n_self < s.n_peers || (force_halo && !s.long_range);
    if (s.m_halo) {
      s.m_system.assign(size_t(N), 0);
      s.m_shifts.assign(size_t(std::max<int64_t>(E, 1)) * 3, 0.0);
      const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
      static const int32_t none = 0;
      State* sp = &s;
      e.set_halo(s.send_off, ns ? halo->send_rows : &none, s.recv_off, nr ? halo->recv_rows : &none,
                 std::max<int64_t>(chunk, 1), [sp](int kind, int64_t w, const float* sb, float* rb) {
                   const State& st = *sp;
                   const std::vector<int64_t>& from = kind == 0 ? st.send_off : st.recv_off;  // layout packed
                   const std::vector<int64_t>& to = kind == 0 ? st.recv_off : st.send_off;    // layout unpacked
                   for (int64_t p = 0; p < st.n_self; ++p)  // images of own rows: a copy
                     std::memcpy(rb + to[size_t(p)] * w, sb + from[size_t(p)] * w,
                                 size_t((from[size_t(p) + 1] - from[size_t(p)]) * w) * sizeof(float));
                   if (st.n_self < st.n_peers) {  // the other ranks' rows, from the first MPI peer on
                     if (!st.exchange) throw std::invalid_argument("ghosts owned by other ranks need an exchange");
                     st.exchange(st.user, kind, w, int(sizeof(float)), sb + from[size_t(st.n_self)] * w,
                                 rb + to[size_t(st.n_self)] * w);
                   }
                 });
    } else {
      e.clear_halo();
      tm_fold_graph(halo, s.send_off, s.recv_off, s.n_self, s.n_peers, nlocal, nghost, E, sender, receiver,
                    s.field_model ? "Metal engine with a MACEField model" : "Metal engine with a polar model",
                    s.owner, s.m_sender, s.m_system, s.m_shifts);
    }
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  // a MACEField model: the structure's external field (set_field), on the halo and the fold path alike (the
  // field blocks are row-local: the host engine runs them on the owned rows under a halo, metal_polar.mm)
  if (s.field_model) e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, s.field);
  if (s.long_range && s.m_halo) {  // several ranks: the structure's inputs, the long-range sums over the ranks
    if (!s.polar_set) throw std::invalid_argument("a polar model needs set_polar (cell, charge, spin) before compute");
    e.set_system_inputs(1, s.cell, s.pbc, &s.total_charge, &s.total_spin, s.field);
    State* sp = &s;
    e.set_halo_allreduce([sp](double* p, int64_t n) { sp->allreduce(sp->allreduce_user, p, n, 0); }, s.polar_first);
  }
  double energy = 0.0;
  if (s.m_halo) {  // every row, ghosts included: a rank of ghosts only still takes part in the exchanges
    static const int32_t none_edge = 0;
    s.m_node_e.resize(size_t(N));
    e.compute(N, E, 1, x, species, s.m_system.data(), E ? sender : &none_edge, E ? receiver : &none_edge,
              s.m_shifts.data(), version, true, virial != nullptr, &energy, forces, virial, s.m_node_e.data());
    std::copy(s.m_node_e.begin(), s.m_node_e.begin() + nlocal, node_energy);
    return;
  }
  tm_fold_shifts(s.m_sender, E, x, sender, s.m_shifts);
  std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
  if (atom_virial9) std::fill(atom_virial9 + 9 * nlocal, atom_virial9 + 9 * N, 0.0);
  if (nlocal == 0) {
    if (virial) std::fill(virial, virial + 9, 0.0);
    return;
  }
  if (s.long_range) {  // a polar model: the folded structure's cell, pbc, charge, spin and field
    if (!s.polar_set) throw std::invalid_argument("a polar model needs set_polar (cell, charge, spin) before compute");
    e.set_system_inputs(1, s.cell, s.pbc, &s.total_charge, &s.total_spin, s.field);
  }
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

#ifdef TURBOMACE_LAMMPS_HIP
template <class Pair>
void* build_hip(const turbomace::tmace::Lowered& l, int device, double tol, int64_t budget, TmStageTiming& timing) {
  auto pair = std::make_unique<Pair>(l.n_values, l.n_elements, l.sh_lmax, l.r_max, device, timing);
  turbomace::Options options;
  options.spline = true;
  options.spline_tol = tol;
  options.spline_mem_budget = budget;
  pair->engine.set_options(options);
  turbomace::tmace::add_ops(*pair->engine.native, l);
  return pair.release();
}
#endif

void* tm_load_program(const char* path, const char* head, int fp32, int device, double tol, int64_t budget,
                      char* err, int errlen, bool hip = false) {
  try {
    if (!path) throw std::invalid_argument("no model path");
    if (tol <= 0) tol = 1e-7;
    const int64_t MiB = int64_t(1) << 20;
    turbomace::tmace::Lowered L = turbomace::tmace::read(path, head);
    // polar models: the CUDA engine all-reduces the long-range sums over the ranks; the CPU and Metal engines
    // run them on one rank with the ghosts folded onto their owners
    auto s = std::make_unique<State>();
    s->device = device;
    s->atomic_numbers = L.atomic_numbers;
    s->r_max = L.r_max;
    s->node_inputs = L.node_inputs;
    s->long_range = L.long_range || L.les;
    s->les = L.les;
    s->field_model = L.field_model;
    if (hip) {
#ifdef TURBOMACE_LAMMPS_HIP
      if (device < 0) throw std::invalid_argument("HIP device ordinal must be nonnegative");
      if (s->long_range || s->field_model || s->node_inputs)
        throw std::invalid_argument("HIP LAMMPS requires a short-range model without per-atom inputs");
      turbomace::hip_detail::DeviceGuard guard(device);
      if (budget <= 0) {
        hipDeviceProp_t prop{};
        turbomace::hip_detail::check_hip(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
        budget = std::min<int64_t>(4096 * MiB, std::max<int64_t>(512 * MiB, int64_t(prop.totalGlobalMem / 16)));
      }
      s->kind = fp32 ? kHip32 : kHip64;
      s->engine = fp32 ? build_hip<Hip32>(L, device, tol, budget, s->cpu.timing)
                       : build_hip<Hip64>(L, device, tol, budget, s->cpu.timing);
      return s.release();
#else
      throw std::runtime_error("libturbomace_lammps was built without HIP");
#endif
    }
    if (device == TM_LOAD_METAL) {
#ifdef TURBOMACE_METAL
      if (!fp32)
        throw std::invalid_argument("the Metal engine computes in float32 (Apple GPUs have no float64): use "
                                    "precision fp32");
      auto e = std::make_unique<turbomace::MetalEngine>(L.n_values, L.n_elements, L.sh_lmax, L.r_max, 0);
      turbomace::Options o;
      o.spline = true;
      o.spline_tol = tol;
      if (budget > 0) o.spline_mem_budget = budget;
      e->set_options(o, budget <= 0);  // the LAMMPS API uses nonpositive values for automatic selection
      turbomace::tmace::add_ops(*e, L);
      s->kind = kMetal;
      s->engine = e.release();
      return s.release();
#else
      throw std::runtime_error("libturbomace_lammps was built without the Metal backend (macOS only)");
#endif
    }
    if (device < 0) {  // CPU (turbomace.model.default_spline_budget: 4 GiB; over it the exact radial MLP)
      if (budget <= 0) budget = 4096 * MiB;
      turbomace::tmace::drop_dead_weights(L, !fp32);
      if (turbomace::tmace::default_lin_fold()) turbomace::tmace::fold_linears(L);  // (#771; the CUDA engine composes its own)
      s->kind = fp32 ? kCpu32 : kCpu64;
      s->engine = fp32 ? tm_cpu().build_32(L, tol, budget) : tm_cpu().build_64(L, tol, budget);
      return s.release();
    }
#ifdef TURBOMACE_CUDA
    ck(cudaSetDevice(device), "cudaSetDevice");
    if (budget <= 0) {  // turbomace.model.default_spline_budget for CUDA
      cudaDeviceProp prop{};
      ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
      budget = std::min<int64_t>(4096 * MiB, std::max<int64_t>(512 * MiB, int64_t(prop.totalGlobalMem / 16)));
    }
    turbomace::tmace::drop_dead_weights(L, !fp32, false);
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
void* tm_load(const char* path, int fp32, int device, double tol, int64_t budget, char* err, int errlen) {
  return tm_load_program(path, nullptr, fp32, device, tol, budget, err, errlen);
}

void* tm_load_head(const char* path, const char* head, int fp32, int device, double tol, int64_t budget,
                   char* err, int errlen) {
  return tm_load_program(path, head ? head : "", fp32, device, tol, budget, err, errlen);
}

#ifdef TURBOMACE_CUDA
// TM_LAMMPS_PROFILE=1: what a CUDA state ran, one line per rank (the CPU engines' report also has their times)
void report_cuda(const State& s) {
  if (!s.n_calls || !turbomace::env_flag("TM_LAMMPS_PROFILE")) return;
  std::fprintf(stderr, "[turbomace lammps profile] cuda-%s calls %lld builds %lld rows %lld edges %lld%s%s\n",
               s.kind == kCuda32 ? "fp32" : "fp64", (long long)s.n_calls, (long long)s.n_builds,
               (long long)s.n_engine_rows, (long long)s.n_edges, s.folded ? " (images folded)" : "",
               s.searched ? " (searched)" : "");
}
#endif
void tm_destroy(void* state) {
  auto* s = static_cast<State*>(state);
  if (!s) return;
#ifdef TURBOMACE_CUDA
  report_cuda(*s);
#endif
  switch (s->kind) {
#ifdef TURBOMACE_CUDA
    case kCuda64: cudaSetDevice(s->device); delete static_cast<turbomace::CudaEngine*>(s->engine); break;
    case kCuda32: cudaSetDevice(s->device); delete static_cast<turbomace::CudaEngineF32*>(s->engine); break;
#endif
#ifdef TURBOMACE_LAMMPS_HIP
    case kHip64:
    case kHip32: {
      auto destroy = [](auto* pair) {
        try {
          if (turbomace::env_flag("TM_LAMMPS_PROFILE")) pair->report();
        } catch (...) {}  // diagnostics must not prevent teardown
        delete pair;
      };
      if (s->kind == kHip64) destroy(static_cast<Hip64*>(s->engine));
      else destroy(static_cast<Hip32*>(s->engine));
      break;
    }
#endif
    case kCpu64: tm_cpu().report_64(s->engine, s->cpu); tm_cpu().destroy_64(s->engine); break;
    case kCpu32: tm_cpu().report_32(s->engine, s->cpu); tm_cpu().destroy_32(s->engine); break;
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
    s.cpu.timing.begin();  // compute turbomace/timing; off: nothing
#ifdef TURBOMACE_LAMMPS_HIP
    if (s.kind == kHip64 || s.kind == kHip32) {
      if (atom_virial) throw std::invalid_argument("HIP LAMMPS does not supply per-atom virials");
      auto run_pair = [&](auto* pair) {
        pair->run(flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk, exchange,
                  user, node_energy, forces, virial);
      };
      if (s.kind == kHip64) run_pair(static_cast<Hip64*>(s.engine));
      else run_pair(static_cast<Hip32*>(s.engine));
      s.cpu.timing.finish();
      return 0;
    }
#endif
    const int64_t rows = std::max<int64_t>(nlocal + nghost, 0);
#ifdef TURBOMACE_CUDA
    const bool searches = s.search_cut > 0.0;
#else
    const bool searches = false;
#endif
    if (E < 0 && !searches) throw std::invalid_argument("compute without edges needs turbomace_lammps_search first");
    double* av9 = nullptr;  // the engines' [rows][9] per-atom virials, to atom_virial's [rows][6] below
    if (atom_virial) {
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
        if (s.long_range) {
          if (!s.polar_set) throw std::invalid_argument("a polar model needs set_polar (cell, charge, spin) before compute");
          if (av9) throw std::invalid_argument("per-atom virials are not available for polar models");
          // several ranks: the halo path, each rank's owned atoms in the long-range sums, summed over the
          // ranks with MPI (as CUDA's); one rank: the ghosts folded onto their owners
          bool others = false;
          for (int64_t p = 0; halo && p < halo->n_peers; ++p) others = others || halo->peer_rank[p] >= 0;
          auto& P = s.cpu.polar;
          if (P.on != others) s.cpu.version = -1;  // the other path's graph
          P.on = others;
          if (others) {
            std::copy(s.cell, s.cell + 9, P.cell);
            std::copy(s.pbc, s.pbc + 3, P.pbc);
            P.charge = s.total_charge;
            P.spin = s.total_spin;
            State* sp = &s;
            P.reduce = [sp](double* p, int64_t n) { sp->allreduce(sp->allreduce_user, p, n, 0); };
            P.first = s.polar_first;
            (s.kind == kCpu64 ? tm_cpu().run_64 : tm_cpu().run_32)(s.engine, s.cpu, nlocal, nghost, E, x, species,
                                                               sender, receiver, halo, version, chunk, exchange, user,
                                                               node_energy, forces, virial, nullptr, nullptr);
            break;
          }
          (s.kind == kCpu64 ? tm_cpu().run_polar_64 : tm_cpu().run_polar_32)(
              s.engine, s.cpu, nlocal, nghost, E, x, species, sender, receiver, halo, version, s.cell, s.pbc,
              s.total_charge, s.total_spin, s.field, node_energy, forces, virial);
          break;
        }
        (s.kind == kCpu64 ? tm_cpu().run_64 : tm_cpu().run_32)(s.engine, s.cpu, nlocal, nghost, E, x, species, sender,
                                                           receiver, halo, version, chunk, exchange, user,
                                                           node_energy, forces, virial, av9,
                                                           s.field_model ? s.field : nullptr);
        break;
#ifdef TURBOMACE_METAL
      case kMetal:
        run_metal(s, flags, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk, exchange, user,
                  node_energy, forces, virial, av9);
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
    s.cpu.timing.finish();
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
#ifdef TURBOMACE_LAMMPS_HIP
    case kHip64: out->halo_width = static_cast<Hip64*>(s.engine)->engine.halo_width(); break;
    case kHip32: out->halo_width = static_cast<Hip32*>(s.engine)->engine.halo_width(); break;
#endif
    case kCpu64: out->halo_width = tm_cpu().halo_width_64(s.engine); break;
    case kCpu32: out->halo_width = tm_cpu().halo_width_32(s.engine); break;
#ifdef TURBOMACE_METAL
    case kMetal: out->halo_width = static_cast<turbomace::MetalEngine*>(s.engine)->halo_width(); break;
#endif
    default: out->halo_width = 0;
  }
  out->node_inputs = s.node_inputs ? 1 : 0;
  out->on_cpu = s.kind == kCpu64 || s.kind == kCpu32;
  out->on_metal = s.kind == kMetal;
  out->long_range = s.long_range ? 1 : 0;
  out->field_model = s.field_model ? 1 : 0;
  out->les = s.les ? 1 : 0;
}

int tm_set_field(void* state, const double* field, char* err, int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (!s.field_model) throw std::invalid_argument("set_field: not a MACEField model");
    if (!field) throw std::invalid_argument("set_field needs the external field (3 values, V/Angstrom)");
    for (int k = 0; k < 3; ++k)
      if (!std::isfinite(field[k])) throw std::invalid_argument("set_field: the electric field must be finite");
    for (int k = 0; k < 3; ++k) s.field[k] = field[k];
    return 0;
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return 1;
  }
}

int tm_set_polar(void* state, const double* cell, const int* pbc, double total_charge, double total_spin,
                 const double* field, tm_allreduce_fn allreduce, void* user, int first, char* err, int errlen) {
  auto& s = *static_cast<State*>(state);
  try {
    if (!s.long_range) throw std::invalid_argument("set_polar: not a polar model");
    if (!cell || !pbc || !allreduce) throw std::invalid_argument("set_polar needs the cell, pbc and allreduce");
    if (!field) throw std::invalid_argument("set_polar needs the external field (3 values, V/Angstrom)");
    for (int k = 0; k < 3; ++k)
      if (!std::isfinite(field[k])) throw std::invalid_argument("set_polar: the electric field must be finite");
    if (!std::isfinite(total_charge) || !std::isfinite(total_spin) || total_spin < 1.0)
      throw std::invalid_argument("set_polar: the total charge must be finite and the spin multiplicity at least 1");
    if (s.les && (total_charge != 0.0 || total_spin != 1.0 || field[0] != 0.0 || field[1] != 0.0 || field[2] != 0.0))
      throw std::invalid_argument("set_polar: a MACELES model takes no total charge, spin or external field");
    if (s.les && !((pbc[0] && pbc[1] && pbc[2]) || (!pbc[0] && !pbc[1] && !pbc[2])))
      throw std::invalid_argument("MACELES models need a box periodic in all three directions or in none: "
                                  "slabs and wires are not supported (as in turbomace.compute)");
    for (int k = 0; k < 9; ++k)
      if (!std::isfinite(cell[k])) throw std::invalid_argument("set_polar: the cell must be finite");
    std::copy(cell, cell + 9, s.cell);
    for (int k = 0; k < 3; ++k) {
      s.pbc[k] = pbc[k] ? 1.0 : 0.0;
      s.field[k] = field[k];
    }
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
#ifdef TURBOMACE_LAMMPS_HIP
    if (name && std::string(name) == "mpi_rank" && (s.kind == kHip64 || s.kind == kHip32)) {
      if (value < 0 || value > INT32_MAX) throw std::invalid_argument("invalid MPI rank");
      if (s.kind == kHip64) static_cast<Hip64*>(s.engine)->rank = int(value);
      else static_cast<Hip32*>(s.engine)->rank = int(value);
      return 0;
    }
#endif
    if (name && std::string(name) == "mixed") {  // mixed precision: the CUDA float32 engine only
      if (value < 0 || value > 1) throw std::invalid_argument("mixed must be 0 or 1");
#ifdef TURBOMACE_CUDA
      if (s.kind == kCuda32) {
        cudaSetDevice(s.device);
        static_cast<turbomace::CudaEngineF32*>(s.engine)->set_mixed(value != 0);
        return 0;
      }
#endif
      if (value) throw std::invalid_argument("mixed precision runs on the CUDA float32 engine only");
      return 0;
    }
    if (!name || std::string(name) != "conv_ghbuf")
      throw std::invalid_argument(std::string("unknown option ") + (name ? name : "(null)"));
    if (value < -1 || value > 1) throw std::invalid_argument("conv_ghbuf must be -1 (auto), 0 or 1");
    switch (s.kind) {
#ifdef TURBOMACE_LAMMPS_HIP
      case kHip64:
      case kHip32: {
        // The generic HIP convolution recomputes these rows. Forcing
        // CUDA's planner here would reserve a buffer no HIP op consumes.
        if (value > 0) throw std::invalid_argument("ghbuf yes needs the CUDA convolution backend");
        break;
      }
#endif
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

// FourierD3 (v12): host or CUDA context of a whole structure; host arrays in and out.
struct Fd3 {
#ifdef TURBOMACE_LAMMPS_FD3
  std::unique_ptr<turbomace::HostFourierD3Context> host;
#ifdef TURBOMACE_FOURIER_D3_CUDA
  std::unique_ptr<turbomace::CudaFourierD3Context> cuda;
  int device = 0;
  double* d_buf = nullptr;  // x [n*3], then energy [1], forces [n*3], virial [9], node_energy [n]
  int64_t capacity = 0;
#endif
#endif
  int64_t n = 0;
  bool started = false;  // the default mesh is that of the first cell
};

void* tm_fd3_create(const int32_t* numbers, int64_t n, const double* real_params, const int32_t* int_params, int device,
                    char* err, int errlen) {
  try {
#ifdef TURBOMACE_LAMMPS_FD3
    if (n < 0 || (n > 0 && !numbers) || !real_params || !int_params)
      throw std::invalid_argument("fd3_create needs the atomic numbers and the parameters");
    turbomace::FourierD3Options o;
    o.s6 = real_params[0];
    o.s8 = real_params[1];
    o.a1 = real_params[2];
    o.a2 = real_params[3];
    o.cn_cutoff = real_params[4];
    o.mesh_spacing = real_params[5];
    o.rank_tol = real_params[6];
    o.mesh = {int_params[0], int_params[1], int_params[2]};
    o.order = int_params[3];
    o.max_rank = int_params[4];
    std::vector<int32_t> z(numbers, numbers + n);
    auto out = std::make_unique<Fd3>();
    out->n = n;
    if (device < 0) {
      out->host = std::make_unique<turbomace::HostFourierD3Context>(std::move(z), o);
    } else {
#ifdef TURBOMACE_FOURIER_D3_CUDA
      out->cuda = std::make_unique<turbomace::CudaFourierD3Context>(std::move(z), o, device);
      out->device = device;
#else
      throw std::invalid_argument("this libturbomace_lammps has no CUDA FourierD3");
#endif
    }
    return out.release();
#else
    (void)numbers, (void)n, (void)real_params, (void)int_params, (void)device;
    throw std::invalid_argument("libturbomace_lammps was built without dispersion (TURBOMACE_DISPERSION=OFF)");
#endif
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return nullptr;
  }
}

void tm_fd3_destroy(void* p) {
  auto* f = static_cast<Fd3*>(p);
  if (!f) return;
#if defined(TURBOMACE_LAMMPS_FD3) && defined(TURBOMACE_FOURIER_D3_CUDA)
  if (f->d_buf) {
    cudaSetDevice(f->device);
    cudaFree(f->d_buf);
  }
#endif
  delete f;
}

int tm_fd3_compute(void* p, const double* x, const double* cell, double* energy, double* forces, double* virial,
                   double* node_energy, char* err, int errlen) {
  try {
    auto& f = *static_cast<Fd3*>(p);
    if ((f.n > 0 && !x) || !cell || !energy || (f.n > 0 && !forces) || !virial)
      throw std::invalid_argument("fd3_compute needs x, cell, energy, forces and virial");
    static const bool periodic[3] = {true, true, true};
#ifdef TURBOMACE_LAMMPS_FD3
    if (!f.started) {
      if (f.host) f.host->set_start_cell(cell);
#ifdef TURBOMACE_FOURIER_D3_CUDA
      if (f.cuda) f.cuda->set_start_cell(cell);
#endif
      f.started = true;
    }
    if (f.host) {
      f.host->compute(x, cell, periodic, energy, forces, virial, node_energy, false);
      return 0;
    }
#ifdef TURBOMACE_FOURIER_D3_CUDA
    const int64_t n = f.n, need = 3 * n + 1 + 3 * n + 9 + n;
    auto ok = [](cudaError_t e, const char* what) {
      if (e != cudaSuccess) throw std::runtime_error(std::string("fd3_compute: ") + what + ": " + cudaGetErrorString(e));
    };
    ok(cudaSetDevice(f.device), "cudaSetDevice");
    if (need > f.capacity) {
      if (f.d_buf) cudaFree(f.d_buf);
      f.d_buf = nullptr;
      ok(cudaMalloc(&f.d_buf, size_t(need) * sizeof(double)), "cudaMalloc");
      f.capacity = need;
    }
    double* dx = f.d_buf;
    double* de = dx + 3 * n;
    double* df = de + 1;
    double* dw = df + 3 * n;
    double* dn = dw + 9;
    if (n) ok(cudaMemcpy(dx, x, size_t(3 * n) * sizeof(double), cudaMemcpyHostToDevice), "copy");
    f.cuda->compute_ptr(reinterpret_cast<uintptr_t>(dx), cell, periodic, reinterpret_cast<uintptr_t>(de),
                        reinterpret_cast<uintptr_t>(df), reinterpret_cast<uintptr_t>(dw),
                        node_energy ? reinterpret_cast<uintptr_t>(dn) : 0, 0, false);
    ok(cudaMemcpy(energy, de, sizeof(double), cudaMemcpyDeviceToHost), "copy");
    if (n) ok(cudaMemcpy(forces, df, size_t(3 * n) * sizeof(double), cudaMemcpyDeviceToHost), "copy");
    ok(cudaMemcpy(virial, dw, 9 * sizeof(double), cudaMemcpyDeviceToHost), "copy");
    if (node_energy && n) ok(cudaMemcpy(node_energy, dn, size_t(n) * sizeof(double), cudaMemcpyDeviceToHost), "copy");
    return 0;
#endif
#endif
    (void)x, (void)cell, (void)energy, (void)forces, (void)virial, (void)node_energy;
    throw std::invalid_argument("fd3_compute: no FourierD3 context");
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return 1;
  }
}

#ifdef TURBOMACE_LAMMPS_HIP
int tm_hip_devices() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess ? count : 0;
}
void* tm_load_hip(const char* path, const char* head, int fp32, int device, double tol, int64_t budget,
                  char* err, int errlen) {
  return tm_load_program(path, head ? head : "", fp32, device, tol, budget, err, errlen, true);
}
const tm_lammps_hip_api kHipApi = {TM_LAMMPS_HIP_API_VERSION, tm_hip_devices, tm_load_hip};
#endif

const tm_lammps_api kApi = {TM_LAMMPS_API_VERSION, tm_load, tm_destroy, tm_info, tm_compute, tm_cuda_devices,
                         tm_set_option, tm_metal_devices, tm_set_polar, tm_load_head, tm_set_field,
                         tm_fd3_create, tm_fd3_destroy, tm_fd3_compute};

}  // namespace

extern "C" __attribute__((visibility("default"))) const tm_lammps_api* turbomace_lammps_api(void) { return &kApi; }

extern "C" __attribute__((visibility("default"))) const tm_lammps_hip_api* turbomace_lammps_hip_api(void) {
#ifdef TURBOMACE_LAMMPS_HIP
  return &kHipApi;
#else
  return nullptr;
#endif
}

extern "C" __attribute__((visibility("default"))) const char* turbomace_lammps_build(void) {
  static const std::string text = std::string(TM_BUILD_INFO_VERSION) + " (commit " +
                                  std::string(TM_BUILD_INFO_COMMIT).substr(0, 8) +
                                  (std::string(TM_BUILD_INFO_DIRTY) == "true" ? ", modified)" : ")");
  return text.c_str();
}

// compute turbomace/timing, outside the table (see lammps_api.h)
static_assert(int(TmStageTiming::NStages) == int(TM_TIMING_CALLS) && int(TmStageTiming::Graph) == int(TM_TIMING_GRAPH) &&
                  int(TmStageTiming::CommRev) == int(TM_TIMING_COMM_REV),
              "the stage record and the TM_TIMING_* order agree");
extern "C" __attribute__((visibility("default"))) int turbomace_lammps_set_timing(void* state, int on) {
  if (!state) return -1;
  TmStageTiming& t = static_cast<State*>(state)->cpu.timing;
  t.on = on != 0;
  t.clear();
  return 0;
}

// one spline-table copy for several ranks, outside the table (see lammps_api.h)
extern "C" __attribute__((visibility("default"))) int turbomace_lammps_table_buffers(void* state, const void** p,
                                                                                      size_t* n, int cap) {
  if (!state || (cap > 0 && (!p || !n))) return -1;
  const State& s = *static_cast<State*>(state);
  if (s.kind == kCpu64) return tm_cpu().tables_64(s.engine, p, n, cap);
  if (s.kind == kCpu32) return tm_cpu().tables_32(s.engine, p, n, cap);
  return -1;
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_adopt_tables(void* state, const void* const* p,
                                                                                     const size_t* n, int count) {
  if (!state || count < 0 || (count > 0 && (!p || !n))) return -1;
  const State& s = *static_cast<State*>(state);
  if (s.kind == kCpu64) return tm_cpu().adopt_64(s.engine, p, n, count);
  if (s.kind == kCpu32) return tm_cpu().adopt_32(s.engine, p, n, count);
  return -1;
}

// this step's box, outside the table (see lammps_api.h)
extern "C" __attribute__((visibility("default"))) int turbomace_lammps_set_box(void* state, const double* cell) {
  if (!state) return -1;
  State& s = *static_cast<State*>(state);
  s.box_set = cell != nullptr;
  if (cell) std::copy(cell, cell + 9, s.box);
  return 0;
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_search(void* state, double atoms, double cutoff,
                                                                              const int* periodic) {
  if (!state) return -1;
#ifdef TURBOMACE_CUDA
  State& s = *static_cast<State*>(state);
  const bool on = (s.kind == kCuda64 || s.kind == kCuda32) && !s.long_range && periodic && cutoff > 0.0 &&
                  atoms > 0.0 && turbomace::env_on("TM_LAMMPS_FOLD") && turbomace::env_on("TM_LAMMPS_SEARCH");
  if (!on && s.searched) s.version = -1;  // the next graph comes from the caller's edges
  s.search_cut = on ? cutoff : 0.0;
  if (on) std::copy(periodic, periodic + 3, s.search_pbc);
  return on ? 1 : 0;
#else
  (void)atoms, (void)cutoff, (void)periodic;
  return 0;
#endif
}

namespace {
std::string& peer_error() {
  static thread_local std::string e;
  return e;
}

// f on a CUDA state; -1 with a message if it throws.
template <class F>
int with_cuda_state(void* state, F&& f) {
#ifdef TURBOMACE_CUDA
  try {
    if (!state) throw std::invalid_argument("no model");
    State& s = *static_cast<State*>(state);
    if (s.kind != kCuda64 && s.kind != kCuda32) throw std::invalid_argument("not a CUDA engine");
    ck(cudaSetDevice(s.device), "cudaSetDevice");
    return f(s);
  } catch (const std::exception& e) {
    peer_error() = e.what();
  }
#else
  (void)state, (void)f;
  peer_error() = "built without CUDA";
#endif
  return -1;
}
}  // namespace

// the halo from GPU to GPU between processes, outside the table (see lammps_api.h)
extern "C" __attribute__((visibility("default"))) const char* turbomace_lammps_peer_error(void) {
  return peer_error().c_str();
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_peer_export(
    void* state, [[maybe_unused]] int64_t bytes, [[maybe_unused]] void* handle) {
  return with_cuda_state(state, [&]([[maybe_unused]] auto& s) {
#ifdef TURBOMACE_CUDA
    static_assert(sizeof(cudaIpcMemHandle_t) == TM_PEER_HANDLE);
    const bool moves = size_t(bytes) > s.sendbuf.n;
    if (!handle) return int(moves);
    if (moves) s.version = -1;  // the engine holds the old address
    s.sendbuf.ensure_spare(size_t(bytes));
    ck(cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle), s.sendbuf.p), "cudaIpcGetMemHandle");
    return int(moves);
#else
    return 0;
#endif
  });
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_peer_open(
    void* state, [[maybe_unused]] int n, [[maybe_unused]] const void* handles) {
  return with_cuda_state(state, [&]([[maybe_unused]] auto& s) {
#ifdef TURBOMACE_CUDA
    s.peers.close();
    for (int k = 0; k < n; ++k) {
      cudaIpcMemHandle_t h;
      std::memcpy(&h, static_cast<const char*>(handles) + size_t(k) * sizeof(h), sizeof(h));
      void* p = nullptr;
      ck(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
      s.peers.p.push_back(p);
      s.recvbuf.ensure_spare(16);
      ck(cudaMemcpy(s.recvbuf.p, p, 16, cudaMemcpyDeviceToDevice), "reading the memory of another GPU");
      ck(cudaDeviceSynchronize(), "reading the memory of another GPU");
    }
#endif
    return 0;
  });
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_peer_copy(
    void* state, [[maybe_unused]] void* dst, [[maybe_unused]] int peer, [[maybe_unused]] int64_t offset,
    [[maybe_unused]] int64_t bytes) {
  return with_cuda_state(state, [&]([[maybe_unused]] auto& s) {
#ifdef TURBOMACE_CUDA
    if (!dst) {
      ck(cudaDeviceSynchronize(), "halo rows of another GPU");
      return 0;
    }
    ck(cudaMemcpyAsync(dst, static_cast<const char*>(s.peers.p.at(size_t(peer))) + offset, size_t(bytes),
                       cudaMemcpyDeviceToDevice, 0),
       "halo rows of another GPU");
#endif
    return 0;
  });
}

extern "C" __attribute__((visibility("default"))) int turbomace_lammps_read_timing(void* state, double* out, int n) {
  if (!state || !out || n < 0) return -1;
  TmStageTiming& t = static_cast<State*>(state)->cpu.timing;
  double rec[TM_TIMING_NVALUES];
  for (int k = 0; k < TmStageTiming::NStages; ++k) rec[k] = t.ms[k];
  rec[TM_TIMING_CALLS] = double(t.calls);
  const int m = std::min(n, int(TM_TIMING_NVALUES));
  std::copy(rec, rec + m, out);
  t.clear();
  return m;
}

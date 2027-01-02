// The CPU engines behind the LAMMPS C table (turbomace/lammps_api.h). lammps_cpu.cpp is compiled twice
// (lammps_cpu_f32.cpp defines TM_CPU_F32 first), like the CPU engine itself: *_64 drive turbomace::Engine,
// *_32 turbomace::f32::Engine.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/lammps_api.h"
#include "turbomace/tmace_reader.hpp"

// LAMMPS compute turbomace/timing: a state's time record while timing is on (turbomace_lammps_set_timing), in
// ms summed over the compute calls since the last read. A lap clock charges each interval of a call to one stage: the
// glue's own laps (lap), the engine's phase marks (mark: 0 the graph is ready, 1 the energies are) and the end of the
// engine's work (engine_done). The halo callbacks add their time to comm by direction; it is taken out of the forward
// and backward passes it ran in. Off (the default), nothing is timed and the engines get no hook.
struct TmStageTiming {
  using clk = std::chrono::steady_clock;
  enum Stage { Graph, H2D, Forward, Backward, D2H, CommFwd, CommRev, NStages };
  bool on = false, hooked = false;  // hooked: the engine has the phase hook (tm_stage_hook)
  double ms[NStages] = {};
  int64_t calls = 0;
  // the current call
  clk::time_point last;
  int phase = 2;  // -1 before the graph mark, 0 forward, 1 backward, 2 the engine is done
  double comm[2] = {0.0, 0.0};
  double since() {
    const auto t = clk::now();
    const double d = std::chrono::duration<double, std::milli>(t - last).count();
    last = t;
    return d;
  }
  void begin() {
    if (!on) return;
    last = clk::now();
    phase = -1;
    comm[0] = comm[1] = 0.0;
  }
  void lap(Stage s) {
    if (on) ms[s] += since();
  }
  void mark(int p) {  // the engine's phase hook
    if (!on || phase == 2) return;
    if (p == 0) {
      ms[Graph] += since();
    } else {
      ms[Forward] += since() - comm[0];
      ms[CommFwd] += comm[0];
      comm[0] = 0.0;
    }
    phase = p;
  }
  void engine_done() {  // everything since the last mark: backward, or the whole pass of an engine without marks
    if (!on || phase == 2) return;
    ms[phase == 1 ? Backward : Forward] += since() - comm[0] - comm[1];
    ms[CommFwd] += comm[0];
    ms[CommRev] += comm[1];
    comm[0] = comm[1] = 0.0;
    phase = 2;
  }
  void finish() {
    if (!on) return;
    engine_done();
    ++calls;
  }
  void clear() {
    std::fill(ms, ms + NStages, 0.0);
    calls = 0;
    phase = 2;
  }
};

// The phase hook of an engine follows the record's switch (a compare per call while it is unchanged)
template <class Eng>
void tm_stage_hook(Eng& e, TmStageTiming& t) {
  if (t.on == t.hooked) return;
  if (t.on)
    e.set_stage_hook([&t](int p) { t.mark(p); });
  else
    e.set_stage_hook(nullptr);
  t.hooked = t.on;
}

// Per-state host data of a CPU engine and the halo of its current graph version.
struct TmLammpsCpu {
  // a polar or MACELES model on several ranks: the structure's cell, pbc, charge and spin for every call, and
  // the long-range sums over the ranks (Engine::set_halo_allreduce; first: the rank that counts the per-k terms)
  struct Polar {
    bool on = false;
    double cell[9] = {0}, pbc[3] = {1, 1, 1}, charge = 0.0, spin = 1.0;
    std::function<void(double*, int64_t)> reduce;
    bool first = false;
  } polar;
  int64_t version = -1, n_rows = -1, n_edges = -1;
  std::vector<int64_t> send_off, recv_off;
  int64_t n_self = 0, n_peers = 0;  // peers with peer_rank -1 (images of own rows) first
  std::vector<int32_t> system;
  std::vector<double> shifts, node_e;
  tm_exchange_fn exchange = nullptr;  // this call's
  void* user = nullptr;
  // polar models: one rank, the ghosts folded onto their owners (tm_fold_graph); fold_version moves with the
  // folded shifts, which follow the box
  std::vector<int32_t> fold_owner, fold_sender, fold_system;
  std::vector<double> fold_shifts, fold_shifts_prev;
  int64_t fold_version = 0;
  // TM_LAMMPS_FOLD (default on): the ghosts that are periodic images of this rank's own atoms are folded onto
  // their owners (the bond keeps its vector as a shift), so the engine's rows are the owned atoms, then the ghosts
  // of other ranks (compact rows, LAMMPS order) and its halo has MPI peers only (none on one rank). tm_fold_images.
  bool fold = false;
  int64_t n_crow = 0;                         // engine rows: nlocal owned, then the other ranks' ghosts
  std::vector<int32_t> c_row;                 // compact row -> LAMMPS row
  std::vector<int32_t> c_sender, c_species, c_recv_rows, c_send_rows;
  std::vector<int64_t> c_send_off, c_recv_off;  // MPI peers only, from 0
  std::vector<int64_t> img_edge;              // folded edges: edge index, its ghost sender and the owner
  std::vector<int32_t> img_ghost, img_owner;
  std::vector<double> c_x, c_forces, c_avir;
  // TM_LAMMPS_PROFILE=1: calls, graph builds and glue time since the first call
  int64_t n_calls = 0, n_builds = 0, n_local = 0, n_engine_rows = 0;
  double setup_ms = 0.0, outside_ms = 0.0;
  TmStageTiming timing;  // compute turbomace/timing; the state's record for every engine kind
};

// The halo spec of a new graph version: offsets, the number of image peers (rank -1, first), checks.
inline void tm_take_halo(const tm_halo_spec* halo, std::vector<int64_t>& send_off, std::vector<int64_t>& recv_off,
                         int64_t& n_self, int64_t& n_peers) {
  n_peers = halo ? halo->n_peers : 0;
  send_off.assign(halo && n_peers ? halo->send_off : nullptr, halo && n_peers ? halo->send_off + n_peers + 1 : nullptr);
  recv_off.assign(halo && n_peers ? halo->recv_off : nullptr, halo && n_peers ? halo->recv_off + n_peers + 1 : nullptr);
  if (send_off.empty()) {  // no ghosts to fill: one empty peer
    send_off = {0, 0};
    recv_off = {0, 0};
  }
  n_self = 0;
  while (n_self < n_peers && halo->peer_rank[n_self] < 0) {
    if (send_off[size_t(n_self) + 1] - send_off[size_t(n_self)] != recv_off[size_t(n_self) + 1] - recv_off[size_t(n_self)])
      throw std::runtime_error("an image peer needs as many send rows as ghost rows");
    ++n_self;
  }
  for (int64_t p = n_self; p < n_peers; ++p)
    if (halo->peer_rank[p] < 0) throw std::runtime_error("image peers (rank -1) must come first");
}

// One MPI rank, every ghost a periodic image of an owned atom (halo peers with peer_rank -1 only): fold each ghost
// onto its owner. An edge from ghost g to owned atom i becomes an edge from owner(g) with the shift
// x[owner(g)] - x[g] (the engines' bond vector is x[i] - x[sender] + shift = x[i] - x[g]), so the engine sees an
// ordinary periodic structure of the owned atoms (what a model with long-range sums needs; the Metal engine
// does the same). `who` names the engine in the error. Call on a new graph version, then tm_fold_shifts on
// every call.
inline void tm_fold_graph(const tm_halo_spec* halo, std::vector<int64_t>& send_off, std::vector<int64_t>& recv_off,
                          int64_t& n_self, int64_t& n_peers, int64_t nlocal, int64_t nghost, int64_t E,
                          const int32_t* sender, const int32_t* receiver, const char* who,
                          std::vector<int32_t>& owner, std::vector<int32_t>& fold_sender,
                          std::vector<int32_t>& system, std::vector<double>& shifts) {
  const int64_t N = nlocal + nghost;
  tm_take_halo(halo, send_off, recv_off, n_self, n_peers);
  if (n_self != n_peers)
    throw std::runtime_error(std::string("the ") + who + " runs on one MPI rank: this rank has ghost atoms owned by "
                             "other ranks (run LAMMPS on a single rank, or use device cpu or cuda)");
  owner.assign(size_t(N), -1);
  for (int64_t i = 0; i < nlocal; ++i) owner[size_t(i)] = int32_t(i);
  const int64_t ns = send_off[size_t(n_self)];  // image peers: send and ghost rows pair up in order
  for (int64_t k = 0; k < ns; ++k) {
    const int32_t own = halo->send_rows[k], g = halo->recv_rows[k];
    if (own < 0 || own >= nlocal || g < nlocal || g >= N)
      throw std::runtime_error("halo rows out of range (image peers send owned rows to ghost rows)");
    owner[size_t(g)] = own;
  }
  fold_sender.resize(size_t(E));
  for (int64_t k = 0; k < E; ++k) {
    const int32_t snd = sender[k], rcv = receiver[k];
    if (snd < 0 || snd >= N || rcv < 0 || rcv >= nlocal)
      throw std::runtime_error("edge rows out of range (senders are rows, receivers owned rows)");
    const int32_t own = owner[size_t(snd)];
    if (own < 0)
      throw std::runtime_error("ghost row " + std::to_string(snd) + " is a neighbour but not in the halo");
    fold_sender[size_t(k)] = own;
  }
  system.assign(size_t(std::max<int64_t>(nlocal, 1)), 0);
  shifts.resize(size_t(std::max<int64_t>(E, 1)) * 3);
}

// Any number of MPI ranks (TM_LAMMPS_FOLD): fold the ghosts that are images of this rank's own rows (image
// peers, peer_rank -1) onto their owners, as tm_fold_graph does on one rank, and keep the ghosts of other ranks as
// rows of the engine's halo. Engine rows: 0 .. nlocal-1 the owned atoms, then the other ranks' ghosts in LAMMPS order
// (c_row maps them back). The halo keeps the MPI peers only, in the caller's order, with their ghost rows renumbered,
// so the caller's exchange buffers keep their layout. Call after tm_take_halo on a new graph version; the folded
// edges' shifts (x[owner] - x[ghost]) are set on every call.
inline void tm_fold_images(const tm_halo_spec* halo, int64_t nlocal, int64_t nghost, int64_t E, const int32_t* sender,
                           const int32_t* receiver, const int32_t* species, TmLammpsCpu& s) {
  const int64_t N = nlocal + nghost;
  std::vector<int32_t> owner(size_t(N), -1), crow(size_t(N), -1);
  for (int64_t i = 0; i < nlocal; ++i) owner[size_t(i)] = crow[size_t(i)] = int32_t(i);
  const int64_t ns = s.send_off[size_t(s.n_self)];  // image peers: send and ghost rows pair up in order
  for (int64_t k = 0; k < ns; ++k) {
    const int32_t own = halo->send_rows[k], g = halo->recv_rows[k];
    if (own < 0 || own >= nlocal || g < nlocal || g >= N)
      throw std::runtime_error("halo rows out of range (image peers send owned rows to ghost rows)");
    owner[size_t(g)] = own;
  }
  const int64_t r0 = s.recv_off[size_t(s.n_self)], r1 = s.recv_off.back();
  for (int64_t k = r0; k < r1; ++k) {  // the other ranks' ghosts: marked, numbered below in LAMMPS order
    const int32_t g = halo->recv_rows[k];
    if (g < nlocal || g >= N) throw std::runtime_error("halo rows out of range (MPI peers fill ghost rows)");
    if (owner[size_t(g)] >= 0) throw std::runtime_error("a ghost row is both an image of an own row and another rank's");
    crow[size_t(g)] = -2;
  }
  s.c_row.assign(size_t(nlocal), 0);
  for (int64_t i = 0; i < nlocal; ++i) s.c_row[size_t(i)] = int32_t(i);
  for (int64_t g = nlocal; g < N; ++g)
    if (crow[size_t(g)] == -2) {
      crow[size_t(g)] = int32_t(s.c_row.size());
      s.c_row.push_back(int32_t(g));
    }
  s.n_crow = int64_t(s.c_row.size());
  s.c_send_off.clear();
  s.c_recv_off.clear();
  for (int64_t p = s.n_self; p <= s.n_peers; ++p) {  // n_peers + 1 offsets (tm_take_halo)
    s.c_send_off.push_back(s.send_off[size_t(p)] - s.send_off[size_t(s.n_self)]);
    s.c_recv_off.push_back(s.recv_off[size_t(p)] - r0);
  }
  s.c_send_rows.assign(halo && ns < s.send_off.back() ? halo->send_rows + ns : nullptr,
                       halo && ns < s.send_off.back() ? halo->send_rows + s.send_off.back() : nullptr);
  s.c_recv_rows.resize(size_t(r1 - r0));
  for (int64_t k = r0; k < r1; ++k) s.c_recv_rows[size_t(k - r0)] = crow[size_t(halo->recv_rows[k])];
  // Blocks of edges on all threads: first the number of folded edges in each block, then the edges.
  s.c_sender.resize(size_t(E));
  s.shifts.resize(size_t(std::max<int64_t>(E, 1)) * 3);
  const int64_t width = 8192, blocks = (E + width - 1) / width;
  std::vector<int64_t> images(size_t(blocks) + 1, 0), bad(size_t(blocks), -1);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (blocks > 4)
#endif
  for (int64_t b = 0; b < blocks; ++b)
    for (int64_t k = b * width; k < std::min(E, (b + 1) * width); ++k) {
      const int32_t snd = sender[k], rcv = receiver[k];
      if (snd < 0 || snd >= N || rcv < 0 || rcv >= nlocal || (crow[size_t(snd)] < 0 && owner[size_t(snd)] < 0)) {
        bad[size_t(b)] = k;
        break;
      }
      s.c_sender[size_t(k)] = crow[size_t(snd)] >= 0 ? crow[size_t(snd)] : owner[size_t(snd)];
      images[size_t(b) + 1] += crow[size_t(snd)] < 0;
      for (int c = 0; c < 3; ++c) s.shifts[size_t(3 * k + c)] = 0.0;
    }
  for (const int64_t k : bad)
    if (k >= 0) {
      if (sender[k] < 0 || sender[k] >= N || receiver[k] < 0 || receiver[k] >= nlocal)
        throw std::runtime_error("edge rows out of range (senders are rows, receivers owned rows)");
      throw std::runtime_error("ghost row " + std::to_string(sender[k]) + " is a neighbour but not in the halo");
    }
  for (int64_t b = 0; b < blocks; ++b) images[size_t(b) + 1] += images[size_t(b)];
  s.img_edge.resize(size_t(images.back()));
  s.img_ghost.resize(size_t(images.back()));
  s.img_owner.resize(size_t(images.back()));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (blocks > 4)
#endif
  for (int64_t b = 0; b < blocks; ++b)
    for (int64_t k = b * width, at = images[size_t(b)]; k < std::min(E, (b + 1) * width); ++k) {
      const int32_t snd = sender[k];
      if (crow[size_t(snd)] >= 0) continue;
      s.img_edge[size_t(at)] = k;
      s.img_ghost[size_t(at)] = snd;
      s.img_owner[size_t(at++)] = owner[size_t(snd)];
    }
  s.c_species.resize(size_t(s.n_crow));
  for (int64_t r = 0; r < s.n_crow; ++r) s.c_species[size_t(r)] = species[s.c_row[size_t(r)]];
  s.system.assign(size_t(std::max<int64_t>(s.n_crow, 1)), 0);
}

inline void tm_fold_shifts(const std::vector<int32_t>& fold_sender, int64_t E, const double* x, const int32_t* sender,
                           std::vector<double>& shifts) {
  for (int64_t k = 0; k < E; ++k) {
    const int64_t g = sender[k], own = fold_sender[size_t(k)];
    for (int c = 0; c < 3; ++c) shifts[size_t(3 * k + c)] = g == own ? 0.0 : x[3 * own + c] - x[3 * g + c];
  }
}

#define TM_LAMMPS_CPU_DECL(sfx)                                                                                  \
  void* tm_cpu_build_##sfx(const turbomace::tmace::Lowered& L, double tol, int64_t budget);                      \
  void tm_cpu_destroy_##sfx(void* engine);                                                                       \
  int64_t tm_cpu_halo_width_##sfx(void* engine);                                                                 \
  int tm_cpu_tables_##sfx(void* engine, const void** p, size_t* n, int cap);                                     \
  int tm_cpu_adopt_##sfx(void* engine, const void* const* p, const size_t* n, int count);                        \
  void tm_cpu_report_##sfx(void* engine, const TmLammpsCpu& s);                                                  \
  void tm_cpu_run_##sfx(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x, \
                        const int32_t* species, const int32_t* sender, const int32_t* receiver,                   \
                        const tm_halo_spec* halo, int64_t version, int64_t chunk, tm_exchange_fn exchange,       \
                        void* user, double* node_energy, double* forces, double* virial, double* atom_virial9,   \
                        const double* field);                                                                    \
  void tm_cpu_run_polar_##sfx(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E,           \
                              const double* x, const int32_t* species, const int32_t* sender,                    \
                              const int32_t* receiver, const tm_halo_spec* halo, int64_t version,                \
                              const double* cell, const double* pbc, double charge, double spin,                 \
                              const double* field, double* node_energy, double* forces, double* virial);
TM_LAMMPS_CPU_DECL(64)
TM_LAMMPS_CPU_DECL(32)

// The CPU engines' entry points as a table. libturbomace_lammps holds the portable build of the CPU engines; on
// x86-64 Linux the same sources are also built for x86-64-v3 and x86-64-v4 into libturbomace_lammps_v3.so and
// libturbomace_lammps_v4.so (beside it), which export turbomace_lammps_cpu_table(). tm_cpu() picks the newest one this
// CPU runs at the first load (TM_ISA=base|v3|v4 forces one, as for the Python package's _core modules) and the C
// table's CPU paths go through it. Separate libraries with hidden symbols, not namespaces: inline functions compiled
// with different -march flags must never be merged. version and state_size guard against a stale variant library.
#define TM_CPU_TABLE_VERSION 2
#define TM_CPU_TABLE_FIELDS(sfx)                                                                                 \
  decltype(&tm_cpu_build_##sfx) build_##sfx;                                                                     \
  decltype(&tm_cpu_destroy_##sfx) destroy_##sfx;                                                                 \
  decltype(&tm_cpu_halo_width_##sfx) halo_width_##sfx;                                                           \
  decltype(&tm_cpu_report_##sfx) report_##sfx;                                                                   \
  decltype(&tm_cpu_run_##sfx) run_##sfx;                                                                         \
  decltype(&tm_cpu_run_polar_##sfx) run_polar_##sfx;                                                             \
  decltype(&tm_cpu_tables_##sfx) tables_##sfx;                                                                   \
  decltype(&tm_cpu_adopt_##sfx) adopt_##sfx;
struct TmCpuTable {
  int version;
  size_t state_size;  // sizeof(TmLammpsCpu)
  TM_CPU_TABLE_FIELDS(64)
  TM_CPU_TABLE_FIELDS(32)
};
#undef TM_CPU_TABLE_FIELDS
#define TM_CPU_TABLE_INIT                                                                                        \
  {TM_CPU_TABLE_VERSION, sizeof(TmLammpsCpu), &tm_cpu_build_64, &tm_cpu_destroy_64, &tm_cpu_halo_width_64,       \
   &tm_cpu_report_64,    &tm_cpu_run_64,      &tm_cpu_run_polar_64, &tm_cpu_tables_64, &tm_cpu_adopt_64,         \
   &tm_cpu_build_32,     &tm_cpu_destroy_32,  &tm_cpu_halo_width_32, &tm_cpu_report_32, &tm_cpu_run_32,           \
   &tm_cpu_run_polar_32, &tm_cpu_tables_32,   &tm_cpu_adopt_32}

// The table in use, chosen once (lammps_cpu_isa.cpp), and the name of its build ("x86-64-v4", "x86-64-v3",
// "x86-64 portable", "-march=<flag>" for a TURBOMACE_LAMMPS_MARCH build, or the target's name off x86-64).
const TmCpuTable& tm_cpu();
const char* tm_cpu_isa_name();

// The CPU engines behind the LAMMPS C table (#40; turbomace/lammps_api.h). lammps_cpu.cpp is compiled twice
// (lammps_cpu_f32.cpp defines TM_CPU_F32 first), like the CPU engine itself: *_64 drive turbomace::Engine,
// *_32 turbomace::f32::Engine.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/lammps_api.h"
#include "turbomace/tmace_reader.hpp"

// Per-state host data of a CPU engine and the halo of its current graph version.
struct TmLammpsCpu {
  int64_t version = -1, n_rows = -1, n_edges = -1;
  std::vector<int64_t> send_off, recv_off;
  int64_t n_self = 0, n_peers = 0;  // peers with peer_rank -1 (images of own rows) first
  std::vector<int32_t> system;
  std::vector<double> shifts, node_e;
  tm_exchange_fn exchange = nullptr;  // this call's
  void* user = nullptr;
  // polar models (#554): one rank, the ghosts folded onto their owners (tm_fold_graph); fold_version moves with the
  // folded shifts, which follow the box
  std::vector<int32_t> fold_owner, fold_sender, fold_system;
  std::vector<double> fold_shifts, fold_shifts_prev;
  int64_t fold_version = 0;
  // TM_LAMMPS_PROFILE=1 (#312): calls, graph builds and glue time since the first call
  int64_t n_calls = 0, n_builds = 0, n_local = 0;
  double setup_ms = 0.0, outside_ms = 0.0;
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
// ordinary periodic structure of the owned atoms (what a model with long-range sums needs, #554; the Metal engine
// does the same, #40). `who` names the engine in the error. Call on a new graph version, then tm_fold_shifts on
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

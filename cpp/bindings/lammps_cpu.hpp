// The CPU engines behind the LAMMPS C table (#40; turbomace/lammps_api.h). lammps_cpu.cpp is compiled twice
// (lammps_cpu_f32.cpp defines TM_CPU_F32 first), like the CPU engine itself: *_64 drive turbomace::Engine,
// *_32 turbomace::f32::Engine.
#pragma once

#include <cstdint>
#include <stdexcept>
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

#define TM_LAMMPS_CPU_DECL(sfx)                                                                                   \
  void* tm_cpu_build_##sfx(const turbomace::tmace::Lowered& L, double tol, int64_t budget);                      \
  void tm_cpu_destroy_##sfx(void* engine);                                                                       \
  int64_t tm_cpu_halo_width_##sfx(void* engine);                                                                 \
  void tm_cpu_report_##sfx(void* engine, const TmLammpsCpu& s);                                                  \
  void tm_cpu_run_##sfx(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x, \
                        const int32_t* species, const int32_t* sender, const int32_t* receiver,                   \
                        const tm_halo_spec* halo, int64_t version, int64_t chunk, tm_exchange_fn exchange,       \
                        void* user, double* node_energy, double* forces, double* virial, double* atom_virial9);
TM_LAMMPS_CPU_DECL(64)
TM_LAMMPS_CPU_DECL(32)

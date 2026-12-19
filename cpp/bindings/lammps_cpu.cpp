// CPU engines for the LAMMPS C table; see lammps_cpu.hpp. Compiled twice (lammps_cpu_f32.cpp).
#include "lammps_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>

#include "../src/halo_schedule.hpp"
#include "turbomace/engine.hpp"
#include "turbomace/env.hpp"

#ifdef TM_CPU_F32
#define TM_SFX(name) name##_32
using TmCpuEngine = turbomace::f32::Engine;
constexpr const char* kPrecision = "fp32";
#else
#define TM_SFX(name) name##_64
using TmCpuEngine = turbomace::Engine;
constexpr const char* kPrecision = "fp64";
#endif

namespace {

// TM_LAMMPS_PROFILE=1: the engine's time record from the second call on (the first builds the spline
// tables), printed per rank to stderr when the pair style is destroyed (tm_cpu_report). Timers only: results
// are unchanged.
bool glue_profile() {
  static const bool on = turbomace::env_flag("TM_LAMMPS_PROFILE");
  return on;
}

}  // namespace

void* TM_SFX(tm_cpu_build)(const turbomace::tmace::Lowered& L, double tol, int64_t budget) {
  auto e = std::make_unique<TmCpuEngine>(L.n_values, L.n_elements, L.sh_lmax, L.r_max);
  turbomace::Options o;
  o.spline = true;
  o.spline_tol = tol;
  o.spline_mem_budget = budget;
  e->set_options(o);
  turbomace::tmace::add_ops(*e, L);
  e->set_spatial_order(false);  // LAMMPS sorts its atoms spatially itself
  if (glue_profile()) e->set_profiling(true);
  return e.release();
}

void TM_SFX(tm_cpu_destroy)(void* engine) { delete static_cast<TmCpuEngine*>(engine); }

int64_t TM_SFX(tm_cpu_halo_width)(void* engine) { return static_cast<TmCpuEngine*>(engine)->halo_width(); }

int TM_SFX(tm_cpu_tables)(void* engine, const void** p, size_t* n, int cap) {
  return static_cast<TmCpuEngine*>(engine)->table_buffers(p, n, cap);
}

int TM_SFX(tm_cpu_adopt)(void* engine, const void* const* p, const size_t* n, int count) {
  return static_cast<TmCpuEngine*>(engine)->adopt_tables(p, n, count);
}

void TM_SFX(tm_cpu_report)(void* engine, const TmLammpsCpu& s) {
  if (!glue_profile() || !engine) return;
  const auto& e = *static_cast<const TmCpuEngine*>(engine);
  const auto& P = e.profile();
  using PR = std::decay_t<decltype(P)>;
  const double n = double(std::max<int64_t>(P.calls, 1));
  const std::vector<std::string> names = e.op_names();
  double fwd = 0, bwd = 0, cf = 0, cb = 0;
  for (size_t i = 0; i < names.size(); ++i) {
    const double f = i < P.fwd_ms.size() ? P.fwd_ms[i] : 0.0, b = i < P.bwd_ms.size() ? P.bwd_ms[i] : 0.0;
    fwd += f;
    bwd += b;
    if (names[i] == "conv") cf += f, cb += b;
  }
  // one write per rank, so the ranks' lines do not interleave
  std::string line(1024, '\0');
  int at = std::snprintf(line.data(), line.size(),
                         "[turbomace lammps profile] %s calls %lld (after the first) builds %lld rows %lld ghosts "
                         "%lld edges %lld%s | ms per call: total %.3f fwd %.3f bwd %.3f conv_fwd %.3f conv_bwd %.3f",
                         kPrecision, (long long)P.calls, (long long)s.n_builds, (long long)s.n_engine_rows,
                         (long long)(s.n_engine_rows - s.n_local), (long long)s.n_edges,
                         s.fold ? " (images folded)" : "", P.total_ms / n, fwd / n, bwd / n,
                         cf / n, cb / n);
  for (int k = 0; k < PR::NStages && at > 0 && size_t(at) < line.size(); ++k)
    at += std::snprintf(line.data() + at, line.size() - size_t(at), " %s %.3f", PR::stage_name(k),
                        P.stage_ms[k] / n);
  if (at > 0 && size_t(at) < line.size())
    at += std::snprintf(line.data() + at, line.size() - size_t(at),
                        " | glue setup %.3f ms per build, %.3f ms in all; glue outside compute (setup included) "
                        "%.3f ms per call\n",
                        s.setup_ms / double(std::max<int64_t>(s.n_builds, 1)), s.setup_ms,
                        s.outside_ms / double(std::max<int64_t>(s.n_calls - 1, 1)));
  line.resize(std::min(line.size() - 1, size_t(std::max(at, 0))));
  if (line.empty() || line.back() != '\n') line += '\n';
  std::fwrite(line.data(), 1, line.size(), stderr);
}

// A polar (long-range) model on one rank: the ghosts are folded onto their owners, so the engine runs an
// ordinary structure of the owned atoms (cell, pbc, charge, spin and field as compute(atoms) takes them) and the
// long-range sums need no halo. Forces on the ghost rows are zero; the virial is the engine's dE/dstrain.
void TM_SFX(tm_cpu_run_polar)(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E,
                              const double* x, const int32_t* species, const int32_t* sender,
                              const int32_t* receiver, const tm_halo_spec* halo, int64_t version,
                              const double* cell, const double* pbc, double charge, double spin,
                              const double* field, double* node_energy, double* forces, double* virial) {
  auto& e = *static_cast<TmCpuEngine*>(engine);
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list or atoms
    s.version = -1;
    tm_fold_graph(halo, s.send_off, s.recv_off, s.n_self, s.n_peers, nlocal, nghost, E, sender, receiver,
                  "CPU engine with a polar model", s.fold_owner, s.fold_sender, s.fold_system, s.fold_shifts);
    s.fold_shifts_prev.clear();
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
    ++s.fold_version;
  }
  tm_fold_shifts(s.fold_sender, E, x, sender, s.fold_shifts);
  if (s.fold_shifts != s.fold_shifts_prev) {  // the box moved the images: the engine takes new shifts
    s.fold_shifts_prev = s.fold_shifts;
    ++s.fold_version;
  }
  std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
  if (nlocal == 0) {
    if (virial) std::fill(virial, virial + 9, 0.0);
    return;
  }
  e.set_system_inputs(1, cell, pbc, &charge, &spin, field);
  double energy = 0.0, vir[9] = {0};
  s.node_e.resize(size_t(nlocal));
  static const int32_t none = 0;
  tm_stage_hook(e, s.timing);
  e.compute(nlocal, E, 1, x, species, s.fold_system.data(), E ? s.fold_sender.data() : &none,
            E ? receiver : &none, s.fold_shifts.data(), s.fold_version, true, virial != nullptr, &energy, forces, vir,
            s.node_e.data());
  s.timing.engine_done();
  std::copy(s.node_e.begin(), s.node_e.begin() + nlocal, node_energy);
  if (virial) std::copy(vir, vir + 9, virial);
}

namespace {

using clk = std::chrono::steady_clock;

// TM_LAMMPS_PROFILE: the first call builds the spline tables and is left out of the record
void profile_call(TmCpuEngine& e, TmLammpsCpu& s, clk::time_point t0, clk::time_point t1, clk::time_point t2) {
  ++s.n_calls;
  if (s.n_calls == 1) {
    e.reset_profile();
    s.setup_ms = 0.0;
    s.n_builds = 0;
  } else {
    s.outside_ms += std::chrono::duration<double, std::milli>((t1 - t0) + (clk::now() - t2)).count();
  }
}

// TM_LAMMPS_FOLD (the default): the images of own rows folded onto their owners (tm_fold_images). On one rank
// the engine runs the periodic structure of the owned atoms with no halo, as the bare engine does: no ghost shell
// in the first layer and the conv sender passes, no image copies, the fused conv. With other ranks the engine keeps
// their ghosts as halo rows (MPI peers only). Forces and per-atom virials go to the owners' rows directly, so the
// folded ghost rows get zeros; the other ranks' ghost rows get theirs, which newton pair sums back.
void run_folded(TmCpuEngine& e, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
                const int32_t* species, const int32_t* sender, const int32_t* receiver, const tm_halo_spec* halo,
                int64_t version, int64_t chunk, double* node_energy, double* forces, double* virial,
                double* atom_virial9, const double* field, bool prof, clk::time_point t0) {
  const int64_t N = nlocal + nghost;
  if (version != s.version || N != s.n_rows || E != s.n_edges) {
    tm_fold_images(halo, nlocal, nghost, E, sender, receiver, species, s);
    if (s.n_self < s.n_peers) {
      TmLammpsCpu* sp = &s;
      static const int32_t none = 0;
      e.set_halo(s.c_send_off, s.c_send_rows.empty() ? &none : s.c_send_rows.data(), s.c_recv_off,
                 s.c_recv_rows.empty() ? &none : s.c_recv_rows.data(), std::max<int64_t>(chunk, 1),
                 [sp](int kind, int64_t w, const auto* sb, auto* rb) {  // MPI peers only, in the caller's layout
                   using T = std::remove_const_t<std::remove_pointer_t<decltype(sb)>>;
                   if (!sp->exchange) throw std::invalid_argument("ghosts owned by other ranks need an exchange");
                   const bool timed = sp->timing.on;  // compute turbomace/timing
                   const clk::time_point c0 = timed ? clk::now() : clk::time_point{};
                   sp->exchange(sp->user, kind, w, int(sizeof(T)), sb, rb);
                   if (timed) sp->timing.comm[kind != 0] += std::chrono::duration<double, std::milli>(clk::now() - c0).count();
                 });
    } else {
      e.clear_halo();
    }
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
    ++s.n_builds;
    if (prof) s.setup_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
  }
  s.n_local = nlocal;
  s.n_engine_rows = s.n_crow;
  const int64_t R = s.n_crow, nimg = int64_t(s.img_edge.size());
  const bool compact = R > nlocal;  // ghosts of other ranks: gather and scatter rows; else the owned rows in place
  const double* cx = x;
  if (compact) {
    s.c_x.resize(size_t(R) * 3);
    std::memcpy(s.c_x.data(), x, size_t(nlocal) * 3 * sizeof(double));
    for (int64_t r = nlocal; r < R; ++r)
      for (int c = 0; c < 3; ++c) s.c_x[size_t(3 * r + c)] = x[3 * int64_t(s.c_row[size_t(r)]) + c];
    cx = s.c_x.data();
  }
  double* sh = s.shifts.data();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (nimg > 4096)
#endif
  for (int64_t j = 0; j < nimg; ++j) {  // the box may change on any step (NPT): the shifts follow the positions
    const int64_t k = s.img_edge[size_t(j)], g = s.img_ghost[size_t(j)], o = s.img_owner[size_t(j)];
    for (int c = 0; c < 3; ++c) sh[3 * k + c] = x[3 * o + c] - x[3 * g + c];
  }
  double* f = forces;
  double* av = atom_virial9;
  if (compact) {
    s.c_forces.resize(size_t(R) * 3);
    f = s.c_forces.data();
    if (atom_virial9) {
      s.c_avir.assign(size_t(R) * 9, 0.0);
      av = s.c_avir.data();
    }
  }
  struct Unset {  // the per-atom virial output only for this call
    TmCpuEngine& e;
    ~Unset() { e.set_atom_virial_output(nullptr); }
  } unset{e};
  e.set_atom_virial_output(av);
  if (field) e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, field);  // a MACEField model's field
  if (s.polar.on) {  // a polar or MACELES model on several ranks: the halo's ghosts take no part in its sums
    e.set_system_inputs(1, s.polar.cell, s.polar.pbc, &s.polar.charge, &s.polar.spin, nullptr);
    e.set_halo_allreduce(s.polar.reduce, s.polar.first);
  }
  double energy = 0.0, vir[9] = {0};
  s.node_e.resize(size_t(std::max<int64_t>(R, 1)));
  static const int32_t none_edge = 0;
  const clk::time_point t1 = prof ? clk::now() : clk::time_point{};
  tm_stage_hook(e, s.timing);
  if (R > 0)
    e.compute(R, E, 1, cx, s.c_species.data(), s.system.data(), E ? s.c_sender.data() : &none_edge,
              E ? receiver : &none_edge, sh, version, true, virial != nullptr, &energy, f, vir, s.node_e.data());
  s.timing.engine_done();
  const clk::time_point t2 = prof ? clk::now() : clk::time_point{};
  std::copy(s.node_e.begin(), s.node_e.begin() + nlocal, node_energy);
  if (compact) {
    std::memcpy(forces, f, size_t(nlocal) * 3 * sizeof(double));
    std::fill(forces + 3 * nlocal, forces + 3 * N, 0.0);
    for (int64_t r = nlocal; r < R; ++r)
      for (int c = 0; c < 3; ++c) forces[3 * int64_t(s.c_row[size_t(r)]) + c] = f[3 * r + c];
    if (atom_virial9) {
      std::memcpy(atom_virial9, av, size_t(nlocal) * 9 * sizeof(double));
      std::fill(atom_virial9 + 9 * nlocal, atom_virial9 + 9 * N, 0.0);
      for (int64_t r = nlocal; r < R; ++r)
        std::memcpy(atom_virial9 + 9 * int64_t(s.c_row[size_t(r)]), av + 9 * r, 9 * sizeof(double));
    }
  } else {
    std::fill(forces + 3 * R, forces + 3 * N, 0.0);
    if (atom_virial9) std::fill(atom_virial9 + 9 * R, atom_virial9 + 9 * N, 0.0);
  }
  if (virial) std::copy(vir, vir + 9, virial);
  if (prof) profile_call(e, s, t0, t1, t2);
}

}  // namespace

// Host arrays throughout; the engine's own halo buffers go to the exchange directly (no staging).
void TM_SFX(tm_cpu_run)(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
                        const int32_t* species, const int32_t* sender, const int32_t* receiver,
                        const tm_halo_spec* halo, int64_t version, int64_t chunk, tm_exchange_fn exchange, void* user,
                        double* node_energy, double* forces, double* virial, double* atom_virial9,
                        const double* field) {
  using clk = std::chrono::steady_clock;
  const bool prof = glue_profile();
  const clk::time_point t0 = prof ? clk::now() : clk::time_point{};
  auto& e = *static_cast<TmCpuEngine*>(engine);
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  s.exchange = exchange;
  s.user = user;
  static const bool fold_on = turbomace::env_on("TM_LAMMPS_FOLD");
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    s.version = -1;  // until the graph below is complete
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    s.fold = fold_on;
  }
  if (s.fold) {
    run_folded(e, s, nlocal, nghost, E, x, species, sender, receiver, halo, version, chunk, node_energy, forces,
               virial, atom_virial9, field, prof, t0);
    return;
  }
  if (version != s.version || N != s.n_rows || E != s.n_edges) {
    s.system.assign(size_t(N), 0);
    s.shifts.assign(size_t(std::max<int64_t>(E, 1)) * 3, 0.0);  // ghosts carry the images
    const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
    static const int32_t none = 0;
    TmLammpsCpu* sp = &s;
    e.set_halo(s.send_off, ns ? halo->send_rows : &none, s.recv_off, nr ? halo->recv_rows : &none,
               std::max<int64_t>(chunk, 1), [sp](int kind, int64_t w, const auto* sb, auto* rb) {
                 using T = std::remove_const_t<std::remove_pointer_t<decltype(sb)>>;
                 const TmLammpsCpu& st = *sp;
                 struct Comm {  // compute turbomace/timing: the whole exchange, image copies included
                   TmStageTiming& t;
                   int k;
                   bool timed = t.on;
                   clk::time_point c0 = timed ? clk::now() : clk::time_point{};
                   ~Comm() {
                     if (timed) t.comm[k] += std::chrono::duration<double, std::milli>(clk::now() - c0).count();
                   }
                 } comm{sp->timing, kind != 0};
                 const std::vector<int64_t>& from = kind == 0 ? st.send_off : st.recv_off;  // layout packed
                 const std::vector<int64_t>& to = kind == 0 ? st.recv_off : st.send_off;    // layout unpacked
                 if (turbomace::detail::halo_par()) {  // TM_HALO_PAR=0: one thread. Images of own rows: a copy, in blocks of rows over the threads
                   const int64_t n0 = from[0], n1 = from[size_t(st.n_self)], blk = 64;
                   const int64_t nb = (n1 - n0 + blk - 1) / blk;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
                   for (int64_t b = 0; b < nb; ++b) {  // image peers: send and receive layouts are the same
                     const int64_t r0 = n0 + b * blk, r1 = std::min(n1, r0 + blk);
                     std::memcpy(rb + r0 * w, sb + r0 * w, size_t((r1 - r0) * w) * sizeof(T));
                   }
                 } else {
                   for (int64_t p = 0; p < st.n_self; ++p)  // images of own rows: a copy
                     std::memcpy(rb + to[size_t(p)] * w, sb + from[size_t(p)] * w,
                                 size_t((from[size_t(p) + 1] - from[size_t(p)]) * w) * sizeof(T));
                 }
                 if (st.n_self < st.n_peers)  // the other ranks' rows, from the first MPI peer on
                   st.exchange(st.user, kind, w, int(sizeof(T)), sb + from[size_t(st.n_self)] * w,
                               rb + to[size_t(st.n_self)] * w);
               });
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
    ++s.n_builds;
    if (prof) s.setup_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
  }
  s.n_local = nlocal;
  s.n_engine_rows = N;
  double energy = 0.0, vir[9] = {0};
  s.node_e.resize(size_t(N));
  const clk::time_point t1 = prof ? clk::now() : clk::time_point{};
  struct Unset {  // the per-atom virial output only for this call
    TmCpuEngine& e;
    ~Unset() { e.set_atom_virial_output(nullptr); }
  } unset{e};
  e.set_atom_virial_output(atom_virial9);
  if (field) e.set_system_inputs(1, nullptr, nullptr, nullptr, nullptr, field);  // a MACEField model's field
  if (s.polar.on) {  // a polar or MACELES model on several ranks: the halo's ghosts take no part in its sums
    e.set_system_inputs(1, s.polar.cell, s.polar.pbc, &s.polar.charge, &s.polar.spin, nullptr);
    e.set_halo_allreduce(s.polar.reduce, s.polar.first);
  }
  tm_stage_hook(e, s.timing);
  e.compute(N, E, 1, x, species, s.system.data(), sender, receiver, s.shifts.data(), version, true,
            virial != nullptr, &energy, forces, vir, s.node_e.data());
  s.timing.engine_done();
  const clk::time_point t2 = prof ? clk::now() : clk::time_point{};
  std::copy(s.node_e.begin(), s.node_e.begin() + nlocal, node_energy);
  if (virial) std::copy(vir, vir + 9, virial);
  if (prof) profile_call(e, s, t0, t1, t2);
}

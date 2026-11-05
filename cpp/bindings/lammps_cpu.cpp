// CPU engines for the LAMMPS C table (#40); see lammps_cpu.hpp. Compiled twice (lammps_cpu_f32.cpp).
#include "lammps_cpu.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <type_traits>

#include "turbomace/engine.hpp"

#ifdef TM_CPU_F32
#define TM_SFX(name) name##_32
using TmCpuEngine = turbomace::f32::Engine;
#else
#define TM_SFX(name) name##_64
using TmCpuEngine = turbomace::Engine;
#endif

void* TM_SFX(tm_cpu_build)(const turbomace::tmace::Lowered& L, double tol, int64_t budget) {
  auto e = std::make_unique<TmCpuEngine>(L.n_values, L.n_elements, L.sh_lmax, L.r_max);
  turbomace::Options o;
  o.spline = true;
  o.spline_tol = tol;
  o.spline_mem_budget = budget;
  e->set_options(o);
  turbomace::tmace::add_ops(*e, L);
  return e.release();
}

void TM_SFX(tm_cpu_destroy)(void* engine) { delete static_cast<TmCpuEngine*>(engine); }

int64_t TM_SFX(tm_cpu_halo_width)(void* engine) { return static_cast<TmCpuEngine*>(engine)->halo_width(); }

// Host arrays throughout; the engine's own halo buffers go to the exchange directly (no staging).
void TM_SFX(tm_cpu_run)(void* engine, TmLammpsCpu& s, int64_t nlocal, int64_t nghost, int64_t E, const double* x,
                        const int32_t* species, const int32_t* sender, const int32_t* receiver,
                        const tm_halo_spec* halo, int64_t version, int64_t chunk, tm_exchange_fn exchange, void* user,
                        double* node_energy, double* forces, double* virial) {
  auto& e = *static_cast<TmCpuEngine*>(engine);
  const int64_t N = nlocal + nghost;
  if (N <= 0) return;
  s.exchange = exchange;
  s.user = user;
  if (version != s.version || N != s.n_rows || E != s.n_edges) {  // a new neighbour list, halo or atoms
    tm_take_halo(halo, s.send_off, s.recv_off, s.n_self, s.n_peers);
    s.system.assign(size_t(N), 0);
    s.shifts.assign(size_t(std::max<int64_t>(E, 1)) * 3, 0.0);  // ghosts carry the images
    const int64_t ns = s.send_off.back(), nr = s.recv_off.back();
    static const int32_t none = 0;
    TmLammpsCpu* sp = &s;
    e.set_halo(s.send_off, ns ? halo->send_rows : &none, s.recv_off, nr ? halo->recv_rows : &none,
               std::max<int64_t>(chunk, 1), [sp](int kind, int64_t w, const auto* sb, auto* rb) {
                 using T = std::remove_const_t<std::remove_pointer_t<decltype(sb)>>;
                 const TmLammpsCpu& st = *sp;
                 const std::vector<int64_t>& from = kind == 0 ? st.send_off : st.recv_off;  // layout packed
                 const std::vector<int64_t>& to = kind == 0 ? st.recv_off : st.send_off;    // layout unpacked
                 for (int64_t p = 0; p < st.n_self; ++p)  // images of own rows: a copy
                   std::memcpy(rb + to[size_t(p)] * w, sb + from[size_t(p)] * w,
                               size_t((from[size_t(p) + 1] - from[size_t(p)]) * w) * sizeof(T));
                 if (st.n_self < st.n_peers)  // the other ranks' rows, from the first MPI peer on
                   st.exchange(st.user, kind, w, int(sizeof(T)), sb + from[size_t(st.n_self)] * w,
                               rb + to[size_t(st.n_self)] * w);
               });
    s.version = version;
    s.n_rows = N;
    s.n_edges = E;
  }
  double energy = 0.0, vir[9] = {0};
  s.node_e.resize(size_t(N));
  e.compute(N, E, 1, x, species, s.system.data(), sender, receiver, s.shifts.data(), version, true,
            virial != nullptr, &energy, forces, vir, s.node_e.data());
  std::copy(s.node_e.begin(), s.node_e.begin() + nlocal, node_energy);
  if (virial) std::copy(vir, vir + 9, virial);
}

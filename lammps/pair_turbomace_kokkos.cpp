/* LAMMPS pair style for TurboMACE, KOKKOS variant; see pair_turbomace_kokkos.h. */
#include "pair_turbomace_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

#include "turbomace/lammps_api.h"

#include <algorithm>
#include <type_traits>

using namespace LAMMPS_NS;

static_assert(std::is_same_v<KK_FLOAT, double> && std::is_same_v<KK_ACC_FLOAT, double>,
              "pair_style turbomace/kk needs a double-precision KOKKOS build (positions are read in place)");

namespace {
void exchange_trampoline_kk(void *user, int reverse, int64_t width, int elem_size, const void *send, void *recv)
{
  static_cast<PairTurboMACE *>(user)->exchange(reverse, width, elem_size, send, recv);
}
}    // namespace

template <class DeviceType>
PairTurboMACEKokkos<DeviceType>::PairTurboMACEKokkos(LAMMPS *lmp) : PairTurboMACE(lmp)
{
  kokkosable = 1;
  kokkos_variant = true;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
}

template <class DeviceType>
PairTurboMACEKokkos<DeviceType>::~PairTurboMACEKokkos()
{
  if (copymode) return;
  memoryKK->destroy_kokkos(k_eatom, eatom);
}

template <class DeviceType>
void PairTurboMACEKokkos<DeviceType>::init_style()
{
  PairTurboMACE::init_style();
#ifdef TM_KOKKOS_HIP
  static_assert(std::is_same_v<typename DeviceType::execution_space, Kokkos::HIP>,
                "HIP LAMMPS requires a Kokkos HIP device instantiation");
  if (!on_hip || kokkos_device() < 0)
    error->all(FLERR, "pair_style turbomace/kk on AMD requires device hip");
  if (lmp->kokkos->gpu_aware_flag)
    error->all(FLERR, "pair_style turbomace/kk on AMD requires -pk kokkos gpu/aware off");
#endif
  if (auto request = neighbor->find_request(this)) {  // none when the engine finds the neighbours
    request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> && !std::is_same_v<DeviceType, LMPDeviceType>);
    request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
  } else {
    d_sender = d_receiver = Kokkos::View<int *, DeviceType>();
  }
  const int n = atom->ntypes;
  d_species_of_type = Kokkos::View<int *, DeviceType>("turbomace:species_of_type", n + 1);
  d_active_of_type = Kokkos::View<int *, DeviceType>("turbomace:active_of_type", n + 1);
  auto h = Kokkos::create_mirror_view(d_species_of_type);
  auto ha = Kokkos::create_mirror_view(d_active_of_type);
  for (int t = 0; t <= n; ++t) {
    const int sp = t < int(species_of_type.size()) ? species_of_type[size_t(t)] : -1;
    h(t) = std::max(sp, 0);  // NULL types (pair_style hybrid) take species 0, have no edges, and no energy
    ha(t) = sp >= 0 ? 1 : 0;
  }
  Kokkos::deep_copy(d_species_of_type, h);
  Kokkos::deep_copy(d_active_of_type, ha);
}

// Compare the species of every row with its type's (the types can change without a neighbour-list rebuild, fix
// sgcmc) and refresh the rows that differ. True if any did.
template <class DeviceType>
bool PairTurboMACEKokkos<DeviceType>::refresh_species(int64_t N)
{
  auto type = atomKK->k_type.template view<DeviceType>();
  auto sp = d_species;
  auto sot = d_species_of_type;
  // A sum counts the refreshed rows: its identity is 0. Kokkos::Max's identity is INT_MIN, which read as "changed"
  // on every step without a rebuild and so rebuilt the engine's graph on every step.
  int64_t changed = 0;
  Kokkos::parallel_reduce(
      "turbomace:species_check", Kokkos::RangePolicy<DeviceType>(0, N),
      KOKKOS_LAMBDA(const int i, int64_t &acc) {
        const int s = sot(type(i));
        if (sp(i) != s) {
          sp(i) = s;
          acc += 1;
        }
      },
      changed);
  return changed > 0;
}

// The species of every row, on the device
template <class DeviceType>
void PairTurboMACEKokkos<DeviceType>::set_species(int64_t N)
{
  if (int64_t(d_species.extent(0)) < N)
    d_species = Kokkos::View<int *, DeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:species"),
                                                size_t(N * 1.1) + 1);
  auto type = atomKK->k_type.template view<DeviceType>();
  auto sp = d_species;
  auto sot = d_species_of_type;
  Kokkos::parallel_for(
      "turbomace:species", Kokkos::RangePolicy<DeviceType>(0, N),
      KOKKOS_LAMBDA(const int i) { sp(i) = sot(type(i)); });
}

// sender/receiver of every neighbour pair (owned receivers, all skin pairs: the engine's cutoff zeroes the rest)
template <class DeviceType>
void PairTurboMACEKokkos<DeviceType>::build_edges()
{
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  auto d_ilist = k_list->d_ilist;
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  const int inum = list->inum;
  Kokkos::View<int64_t *, DeviceType> off("turbomace:offsets", size_t(inum) + 1);
  int64_t total = 0;
  Kokkos::parallel_scan(
      "turbomace:edge_offsets", Kokkos::RangePolicy<DeviceType>(0, inum),
      KOKKOS_LAMBDA(const int ii, int64_t &upd, const bool final) {
        if (final) off(ii) = upd;
        upd += d_numneigh(d_ilist(ii));
      },
      total);
  n_edges = total;
  if (int64_t(d_sender.extent(0)) < std::max<int64_t>(total, 1)) {
    d_sender = Kokkos::View<int *, DeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:sender"),
                                               size_t(std::max<int64_t>(total, 1) * 1.1));
    d_receiver = Kokkos::View<int *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:receiver"), d_sender.extent(0));
  }
  auto snd = d_sender;
  auto rcv = d_receiver;
  Kokkos::parallel_for(
      "turbomace:edges", Kokkos::RangePolicy<DeviceType>(0, inum), KOKKOS_LAMBDA(const int ii) {
        const int i = d_ilist(ii);
        const int64_t b = off(ii);
        const int nn = d_numneigh(i);
        for (int jj = 0; jj < nn; ++jj) {
          snd(b + jj) = d_neighbors(i, jj) & NEIGHMASK;
          rcv(b + jj) = i;
        }
      });
}

template <class DeviceType>
void PairTurboMACEKokkos<DeviceType>::compute(int eflag, int vflag)
{
  // compute turbomace/timing: KOKKOS fences only while it is defined, so the times are the kernels'
  const bool timed = timing.on;
  if (timed) {
    Kokkos::fence();
    timing.t0 = Timing::clk::now();
  }
  ev_init(eflag, vflag, 0);
  if (vflag_atom) error->all(FLERR, "pair_style turbomace/kk does not compute per-atom virials");
  if (on_cpu || on_metal)
    error->all(FLERR, "pair_style turbomace/kk needs a compatible GPU, got device {}", device_kind);
  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
  }
  atomKK->sync(execution_space, X_MASK | F_MASK | TYPE_MASK);
  atomKK->modified(execution_space, F_MASK);
  auto x = atomKK->k_x.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  const int nlocal = atom->nlocal, nghost = atom->nghost;
  const int64_t N = int64_t(nlocal) + nghost;
  const bool rebuild = neighbor->ago == 0 || N != last_rows;
  bool changed = rebuild;
  if (rebuild) {
    if (timed) {
      Kokkos::fence();
      timing.tg = Timing::clk::now();
    }
    if (engine_search) n_edges = -1;
    else build_edges();
    set_species(N);
    take_halo();
    last_rows = N;
    if (timed) {
      Kokkos::fence();
      timing.graph += Timing::ms(timing.tg);
    }
  } else {
    changed = refresh_species(N);
  }
  if (changed) ++version;
  if (int64_t(d_frc.extent(0)) < 3 * N)
    d_frc = Kokkos::View<double *, DeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:forces"),
                                               size_t(3 * N * 1.1) + 3);
  if (int64_t(d_ne.extent(0)) < std::max(nlocal, 1))
    d_ne = Kokkos::View<double *, DeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:energy"),
                                              size_t(std::max(nlocal, 1) * 1.1) + 1);
  const double *positions = x.data();
#ifdef TM_KOKKOS_HIP
  // The legacy layout has three consecutive doubles per atom. The default
  // layout can have separate x/y/z columns and padding between them.
  if (N && (x.stride(0) != 3 || x.stride(1) != 1)) {
    if (int64_t(d_xyz.extent(0)) < 3 * N)
      d_xyz = Kokkos::View<double *, DeviceType>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "turbomace:positions"), size_t(3 * N));
    auto xyz = d_xyz;
    Kokkos::parallel_for(
        "turbomace:pack_positions", Kokkos::RangePolicy<DeviceType>(0, N), KOKKOS_LAMBDA(const int i) {
          for (int d = 0; d < 3; ++d) xyz(3 * int64_t(i) + d) = x(i, d);
        });
    positions = xyz.data();
  }
#endif
  Kokkos::fence();  // the engine runs on its own stream: everything KOKKOS wrote must be done

  int flags = TM_DEVICE_INPUTS | TM_DEVICE_OUTPUTS;
  if (!on_hip && lmp->kokkos->gpu_aware_flag) flags |= TM_DEVICE_EXCHANGE;
  else if (peer_gpus) flags |= TM_PEER_EXCHANGE;
  give_box();
  char err[1024] = {0};
  double vir[9] = {0};
  tm_halo_spec halo{int64_t(peer_rank.size()), peer_rank.data(), send_off.data(), send_rows.data(),
                    recv_off.data(), recv_rows.data()};
  const int rc = api->compute(state, flags, nlocal, nghost, n_edges, positions, d_species.data(), d_sender.data(),
                              d_receiver.data(), &halo, version, chunk_width(), &exchange_trampoline_kk, this,
                              d_ne.data(), d_frc.data(), vflag_global ? vir : nullptr, nullptr, err, sizeof(err));
  if (rc) error->one(FLERR, "pair_style turbomace/kk: {}", err);

  auto frc = d_frc;
  Kokkos::parallel_for(
      "turbomace:add_forces", Kokkos::RangePolicy<DeviceType>(0, N), KOKKOS_LAMBDA(const int i) {
        f(i, 0) += frc(3 * i);  // ghosts too: newton pair sums them back
        f(i, 1) += frc(3 * i + 1);
        f(i, 2) += frc(3 * i + 2);
      });
  auto ne = d_ne;
  auto type = atomKK->k_type.template view<DeviceType>();
  auto act = d_active_of_type;
  if (eflag_global) {
    double e = 0.0;
    Kokkos::parallel_reduce(
        "turbomace:energy", Kokkos::RangePolicy<DeviceType>(0, nlocal),
        KOKKOS_LAMBDA(const int i, double &acc) { acc += act(type(i)) ? ne(i) : 0.0; }, e);
    eng_vdwl += e;
  }
  if (eflag_atom) {
    auto d_eatom = k_eatom.template view<DeviceType>();
    Kokkos::parallel_for(
        "turbomace:eatom", Kokkos::RangePolicy<DeviceType>(0, nlocal),
        KOKKOS_LAMBDA(const int i) { d_eatom(i) += act(type(i)) ? ne(i) : 0.0; });
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (vflag_global) {
    virial[0] -= vir[0];
    virial[1] -= vir[4];
    virial[2] -= vir[8];
    virial[3] -= vir[1];
    virial[4] -= vir[2];
    virial[5] -= vir[5];
  }
  if (timed) {
    Kokkos::fence();
    timing.total += Timing::ms(timing.t0);
    ++timing.calls;
  }
}

namespace LAMMPS_NS {
template class PairTurboMACEKokkos<LMPDeviceType>;
}

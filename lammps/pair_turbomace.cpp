/* LAMMPS pair style for TurboMACE (#40); see pair_turbomace.h. */
#include "pair_turbomace.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include "turbomace/lammps_api.h"

#include <mpi.h>
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>  // OpenMPI: MPIX_Query_cuda_support
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>

using namespace LAMMPS_NS;

// weak: a libturbomace_lammps from before #513 lacks it
extern "C" __attribute__((weak)) const char *turbomace_lammps_cpu_isa(void);

namespace {

const char *kElements[] = {"X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si",
                           "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
                           "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru",
                           "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
                           "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
                           "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac",
                           "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf",
                           "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

int atomic_number(const char *sym)
{
  for (int z = 1; z < int(sizeof(kElements) / sizeof(kElements[0])); ++z)
    if (std::strcmp(sym, kElements[z]) == 0) return z;
  return -1;
}

void exchange_trampoline(void *user, int reverse, int64_t width, int elem_size, const void *send, void *recv)
{
  static_cast<PairTurboMACE *>(user)->exchange(reverse, width, elem_size, send, recv);
}

void allreduce_trampoline(void *user, double *buf, int64_t n, int)
{
  static_cast<PairTurboMACE *>(user)->allreduce(buf, n);
}

// The build of the CPU engines libturbomace_lammps runs on x86-64 (#513: x86-64-v4, x86-64-v3 or portable, chosen
// when the library loads them, or a -march build), for the start-up line; empty elsewhere and with a library from
// before the ISA variants (weak symbol)
std::string cpu_isa_note()
{
  const char *isa = turbomace_lammps_cpu_isa ? turbomace_lammps_cpu_isa() : nullptr;
  const bool x86 = isa && (std::strncmp(isa, "x86-64", 6) == 0 || std::strncmp(isa, "-march=", 7) == 0);
  return x86 ? fmt::format(" ({} engine)", isa) : std::string();
}

}    // namespace

PairTurboMACE::PairTurboMACE(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;  // the engine's virial over the rank's edges is exact (fdotr loses digits)
  centroidstressflag = CENTROID_NOTAVAIL;
}

PairTurboMACE::~PairTurboMACE()
{
  if (halo_comm != MPI_COMM_NULL) MPI_Comm_free(&halo_comm);
  if (api && state) api->destroy(state);
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairTurboMACE::allocate()
{
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 0;
}

void PairTurboMACE::settings(int narg, char **arg)
{
  if (narg < 1)
    error->all(FLERR, "Illegal pair_style turbomace command: pair_style turbomace model.tmace [head NAME] [precision fp32|fp64] "
                      "[chunk N] [device cuda|metal|cpu|auto] [gpu_aware yes|no|auto] [ghbuf yes|no|auto] "
                      "[charge Q] [spin S] [efield EX EY EZ]");
  model_path = arg[0];
  model_head.clear();  // a re-issued pair_style without a head takes the new file's default
  for (int i = 1; i < narg; i += 2) {
    if (i + 1 >= narg) error->all(FLERR, "pair_style turbomace: missing value for {}", arg[i]);
    if (std::strcmp(arg[i], "efield") == 0) {  // a polar model's external electric field (V/Angstrom), #554
      if (i + 3 >= narg) error->all(FLERR, "pair_style turbomace: efield needs three values (EX EY EZ, V/Angstrom)");
      for (int k = 0; k < 3; ++k) efield[k] = utils::numeric(FLERR, arg[i + 1 + k], false, lmp);
      field_given = true;
      i += 2;  // the loop's step takes the third
    } else if (std::strcmp(arg[i], "head") == 0) {
      model_head = arg[i + 1];
    } else if (std::strcmp(arg[i], "precision") == 0) {
      precision = arg[i + 1];
      if (precision != "fp32" && precision != "fp64") error->all(FLERR, "pair_style turbomace: precision must be fp32 or fp64");
    } else if (std::strcmp(arg[i], "device") == 0) {
      device_kind = arg[i + 1];
      if (device_kind != "cuda" && device_kind != "metal" && device_kind != "cpu" && device_kind != "auto")
        error->all(FLERR, "pair_style turbomace: device must be cuda, metal, cpu or auto");
    } else if (std::strcmp(arg[i], "gpu_aware") == 0) {
      gpu_aware_opt = arg[i + 1];
      if (gpu_aware_opt != "yes" && gpu_aware_opt != "no" && gpu_aware_opt != "auto")
        error->all(FLERR, "pair_style turbomace: gpu_aware must be yes, no or auto");
    } else if (std::strcmp(arg[i], "ghbuf") == 0) {
      ghbuf_opt = arg[i + 1];
      if (ghbuf_opt != "yes" && ghbuf_opt != "no" && ghbuf_opt != "auto")
        error->all(FLERR, "pair_style turbomace: ghbuf must be yes, no or auto");
    } else if (std::strcmp(arg[i], "chunk") == 0) {
      chunk = utils::inumeric(FLERR, arg[i + 1], false, lmp);
      if (chunk < 1) error->all(FLERR, "pair_style turbomace: chunk must be positive");
    } else if (std::strcmp(arg[i], "charge") == 0) {  // a polar model's total charge (e), default 0 (#429)
      total_charge = utils::numeric(FLERR, arg[i + 1], false, lmp);
      charge_given = true;
    } else if (std::strcmp(arg[i], "spin") == 0) {  // its spin multiplicity, default 1 (#429)
      total_spin = utils::numeric(FLERR, arg[i + 1], false, lmp);
      if (total_spin < 1.0) error->all(FLERR, "pair_style turbomace: spin is a multiplicity, at least 1");
      charge_given = true;
    } else {
      error->all(FLERR, "pair_style turbomace: unknown keyword {}", arg[i]);
    }
  }
  load_model();
  remap_species();
}

// A re-issued pair_style keeps the pair_coeff but loads a model whose element order may differ: the species of each
// type follow its element (#553).
void PairTurboMACE::remap_species()
{
  last_rows = -1;  // the new model has seen no graph
  for (size_t t = 1; t < z_of_type.size(); ++t) {
    if (z_of_type[t] < 0) continue;  // NULL type
    int sp = -1;
    for (size_t k = 0; k < model_z.size(); ++k)
      if (model_z[k] == z_of_type[t]) sp = int(k);
    if (sp < 0)
      error->all(FLERR, "pair_style turbomace: element {} (type {}) of the earlier pair_coeff is not in model {}; "
                        "issue pair_coeff again", kElements[z_of_type[t]], t, model_path);
    species_of_type[t] = sp;
  }
}

// Read the model natively on this rank's GPU (local rank modulo the visible GPUs; TM_LAMMPS_DEVICE overrides), on
// the Metal GPU (device metal on any number of ranks, or auto without CUDA on a Mac: one rank, fp32) or on the CPU
// (device cpu, or auto without a GPU; OpenMP threads per rank: OMP_NUM_THREADS).
void PairTurboMACE::load_model()
{
  api = turbomace_lammps_api();
  if (!api || api->version != TM_LAMMPS_API_VERSION)
    error->all(FLERR, "pair_style turbomace: libturbomace_lammps has C table version {}, this plugin needs {}",
               api ? api->version : -1, TM_LAMMPS_API_VERSION);
  MPI_Comm local;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, comm->me, MPI_INFO_NULL, &local);
  int local_rank = 0;
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_free(&local);
  const int ngpu = device_kind == "cuda" || device_kind == "auto" ? api->cuda_devices() : 0;
  // Failures every rank reports alike end the run with error->all; error->one would abort the MPI job (fatal to a
  // library caller such as Python, and the other ranks would wait). A failure that may be rank-local (a device that
  // is missing on one node, a file one rank cannot read) is agreed on first, so every rank reaches error->all (#553).
  auto agree = [&](bool failed, const std::string &msg) {
    int bad = failed ? 1 : 0, any = 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, world);
    if (any)
      error->all(FLERR, "{}", failed ? msg : std::string("pair_style turbomace: the model could not be set up on "
                                                           "another rank"));
  };
  agree(device_kind == "cuda" && ngpu == 0, "pair_style turbomace: no CUDA device (device cuda)");
  // Metal: fp32 (Apple GPUs have no float64). Several ranks exchange the layer features through host memory
  // (#513); they share the one GPU of a Mac, so auto takes Metal only on one rank and otherwise runs on the CPU.
  const int nmetal = ngpu == 0 && (device_kind == "metal" || device_kind == "auto") ? api->metal_devices() : 0;
  if (device_kind == "metal") {
    agree(nmetal == 0, "pair_style turbomace: no Metal device (device metal needs macOS and a TurboMACE build "
                       "with the Metal backend)");
    if (precision != "fp32")
      error->all(FLERR, "pair_style turbomace: device metal computes in float32 (Apple GPUs have no float64): use "
                        "precision fp32");
  }
  on_metal = nmetal > 0 && (device_kind == "metal" || (comm->nprocs == 1 && precision == "fp32"));
  on_cpu = ngpu == 0 && !on_metal;
  device = on_metal ? TM_LOAD_METAL : on_cpu ? -1 : local_rank % ngpu;
  if (const char *d = std::getenv("TM_LAMMPS_DEVICE"); d && !on_cpu && !on_metal) device = std::atoi(d);
  // The exchange with other ranks straight from device buffers needs a CUDA-aware MPI *transport*: OpenMPI built
  // with CUDA reports support (MPIX_Query_cuda_support) but its default single-node path (pml ob1) segfaults on
  // device pointers; pml ucx works. So it is opt-in: gpu_aware yes, or auto (trust the MPI's report).
  gpu_aware = false;
  const bool on_cuda = !on_cpu && !on_metal;
  if (on_cuda && gpu_aware_opt == "yes") gpu_aware = true;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  if (on_cuda && gpu_aware_opt == "auto") gpu_aware = MPIX_Query_cuda_support() == 1;
#endif
  if (api && state) api->destroy(state);
  char err[1024] = {0};
  state = api->load_head(model_path.c_str(), model_head.c_str(), precision == "fp32", device, 0.0, 0, err, sizeof(err));
  agree(!state, fmt::format("pair_style turbomace: loading {} failed: {}", model_path, err));
  // per-edge dE/dH rows for the conv sender pass (CUDA): auto uses them when they fit (TM_CONV_GHBUF sets the
  // engine's initial value), no saves their memory (2 KiB per edge in fp32 on MACE-OMAT-0 medium) at about 15%
  // of the speed, yes forces them
  if (ghbuf_opt != "auto") {
    agree(api->set_option(state, "conv_ghbuf", ghbuf_opt == "yes" ? 1 : 0, err, sizeof(err)) != 0,
          fmt::format("pair_style turbomace: ghbuf {}: {}", ghbuf_opt, err));
  }
  tm_model_info info{};
  api->info(state, &info);
  if (info.node_inputs)
    error->all(FLERR, "pair_style turbomace: {} needs per-atom input features, which LAMMPS does not provide; for a "
               "total charge and spin, fix them at export (turbomace-export --total-charge Q --total-spin S, or "
               "turbomace.embedding.fix_features)", model_path);
  long_range = info.long_range != 0;
  if (long_range && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run polar (long-range electrostatic) models; use "
                      "pair_style turbomace");
  field_model = info.field_model != 0;
  if (field_model && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run MACEField models; use pair_style turbomace");
  if ((charge_given || (field_given && !field_model)) && !long_range)
    error->all(FLERR, "pair_style turbomace: charge and spin apply to polar models, efield to polar and MACEField models; "
                      "{} is not one (fix a joint embedding's charge and spin at export: turbomace-export "
                      "--total-charge Q --total-spin S)",
               model_path);
  // A field acts on every atom a rank sees, ghost images included: it runs on one rank, the ghosts folded (#554)
  if (long_range && comm->nprocs > 1 && (efield[0] != 0.0 || efield[1] != 0.0 || efield[2] != 0.0))
    error->all(FLERR, "pair_style turbomace: a polar model with an efield runs on one MPI rank ({} ranks here)",
               comm->nprocs);
  // The CPU and Metal engines run a polar model on one rank, the ghosts folded onto their owners (#554)
  if (long_range && (on_cpu || on_metal) && comm->nprocs > 1)
    error->all(FLERR, "pair_style turbomace: polar models run on one MPI rank with device cpu or metal ({} ranks here): "
                      "their long-range sums have no exchange between ranks. Run one rank, or use device cuda",
               comm->nprocs);
  r_max = info.r_max;
  halo_cols = std::max<int64_t>(info.halo_width, 1);
  model_z.assign(info.atomic_numbers, info.atomic_numbers + info.n_elements);
  if (comm->me == 0) {
    if (on_cpu)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the CPU{}{}\n", model_path, precision,
                     r_max, model_z.size(), cpu_isa_note(),
                     nmetal > 0 && device_kind == "auto"
                         ? (comm->nprocs > 1 ? " (device auto takes the Metal GPU on one rank only; device metal "
                                               "runs it on several)"
                                             : " (the Metal GPU runs fp32 only)")
                         : "");
    else if (on_metal && comm->nprocs == 1)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the Metal GPU (one rank)\n", model_path,
                     precision, r_max, model_z.size());
    else if (on_metal)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the Metal GPU ({} ranks, host-staged MPI "
                          "exchange)\n",
                     model_path, precision, r_max, model_z.size(), comm->nprocs);
    else
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, CUDA device {} on rank 0, {} exchange\n",
                     model_path, precision, r_max, model_z.size(), device,
                     kokkos_variant ? "KOKKOS gpu/aware" : gpu_aware ? "GPU-aware MPI" : "host-staged MPI");
  }
}

int64_t PairTurboMACE::chunk_width() const
{
  return std::min<int64_t>(chunk, halo_cols);
}

void PairTurboMACE::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  const int n = atom->ntypes;
  if (narg != 2 + n) error->all(FLERR, "pair_coeff * * needs one element symbol per atom type ({} types)", n);
  if (std::strcmp(arg[0], "*") != 0 || std::strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_style turbomace takes pair_coeff * * El1 El2 ...");
  z_of_type.assign(n + 1, -1);
  species_of_type.assign(n + 1, -1);
  int mapped = 0;
  for (int t = 1; t <= n; ++t) {
    // NULL: pair_style hybrid gives this type to another style; it has no edges and no energy here (#553)
    if (std::strcmp(arg[1 + t], "NULL") == 0) continue;
    const int z = atomic_number(arg[1 + t]);
    if (z < 0) error->all(FLERR, "pair_coeff: unknown element {}", arg[1 + t]);
    int sp = -1;
    for (size_t k = 0; k < model_z.size(); ++k)
      if (model_z[k] == z) sp = int(k);
    if (sp < 0) error->all(FLERR, "pair_coeff: element {} is not in the TurboMACE model", arg[1 + t]);
    z_of_type[t] = z;
    species_of_type[t] = sp;
    ++mapped;
  }
  if (!mapped) error->all(FLERR, "pair_coeff: every atom type is NULL");
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = species_of_type[i] >= 0 && species_of_type[j] >= 0 ? 1 : 0;
}

void PairTurboMACE::init_style()
{
  if (std::strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "pair_style turbomace needs units metal (energies in eV, forces in eV/A; units {} would label "
                      "them wrongly)", update->unit_style);
  if (force->newton_pair == 0) error->all(FLERR, "pair_style turbomace requires newton pair on");
  if (atom->tag_enable == 0) error->all(FLERR, "pair_style turbomace requires atom IDs");
  neighbor->add_request(this, NeighConst::REQ_FULL);
  // the halo discovery's forward communication: two doubles per atom (owner rank, owner row)
  comm_forward = 2;
  comm_reverse = 0;
}

double PairTurboMACE::init_one(int, int)
{
  return r_max;
}

void PairTurboMACE::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  const int nlocal = atom->nlocal, nghost = atom->nghost;
  const int64_t N = int64_t(nlocal) + nghost;
  double **x = atom->x, **f = atom->f;
  const int *type = atom->type;

  pos.resize(size_t(N) * 3);
  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k) pos[size_t(3 * i + k)] = x[i][k];
  // the graph changes only when LAMMPS rebuilds its lists (or the atom count changes): the skin pairs stay
  // in the graph (zero beyond the cutoff), so positions alone change between rebuilds. The types may change
  // without one (fix sgcmc sets them and forward-communicates them from post_force, #553): they are compared on
  // every call, and a change refreshes the species and the version but not the halo. NULL types (pair_style
  // hybrid) have no edges; they take species 0 and are left out of the energies.
  const bool rebuild = neighbor->ago == 0 || N != last_rows;
  bool changed = rebuild;
  species.resize(size_t(N));
  for (int64_t i = 0; i < N; ++i) {
    const int s = std::max(species_of_type[type[i]], 0);
    if (species[size_t(i)] != s) {
      species[size_t(i)] = s;
      changed = true;
    }
  }
  if (rebuild) {
    sender.clear();
    receiver.clear();
    const int inum = list->inum;
    const int *ilist = list->ilist, *numneigh = list->numneigh;
    int **firstneigh = list->firstneigh;
    for (int ii = 0; ii < inum; ++ii) {
      const int i = ilist[ii];
      if (species_of_type[type[i]] < 0) continue;
      for (int jj = 0; jj < numneigh[i]; ++jj) {
        const int j = firstneigh[i][jj] & NEIGHMASK;
        if (species_of_type[type[j]] < 0) continue;
        sender.push_back(j);
        receiver.push_back(i);
      }
    }
    build_halo();
    last_rows = N;
  }
  if (changed) ++version;
  node_e.resize(size_t(std::max(nlocal, 1)));
  frc.resize(size_t(N) * 3);
  char err[1024] = {0};
  if (long_range) {  // a polar model (#429): this step's box, the charge and spin; the long-range sums over the ranks
    // A box open in some direction (open and slab boxes): the real-space and slab-corrected sums need every atom
    // on the rank, so one rank (#554). The ghosts of a slab are images across its periodic directions.
    const bool periodic3 = domain->xperiodic && domain->yperiodic && domain->zperiodic;
    if (!periodic3 && comm->nprocs > 1)
      error->all(FLERR, "pair_style turbomace: polar models in a box that is not periodic in all three directions "
                        "(open and slab boxes) run on one MPI rank ({} ranks here): their long-range sums need every "
                        "atom on the rank",
                 comm->nprocs);
    const double *h = domain->h;  // xprd yprd zprd yz xz xy: rows a = (xprd 0 0), b = (xy yprd 0), c = (xz yz zprd)
    const double cell[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
    const int pbc[3] = {domain->xperiodic ? 1 : 0, domain->yperiodic ? 1 : 0, domain->zperiodic ? 1 : 0};
    if (api->set_polar(state, cell, pbc, total_charge, total_spin, efield, &allreduce_trampoline, this, comm->me == 0,
                       err, sizeof(err)) != 0)
      error->all(FLERR, "pair_style turbomace: {}", err);
  }
  if (field_model && api->set_field(state, efield, err, sizeof(err)) != 0)  // a MACEField model's field (#545)
    error->all(FLERR, "pair_style turbomace: {}", err);
  double vir[9] = {0};
  if (vflag_atom) avir.resize(size_t(N) * 6);
  tm_halo_spec halo{int64_t(peer_rank.size()), peer_rank.data(), send_off.data(), send_rows.data(),
                    recv_off.data(), recv_rows.data()};
  // A rank with no edges (no owned atoms, or only ghosts) has empty vectors, whose data() may be null: the engine
  // reads a null edge list as "not given", so hand it a valid pointer (#553)
  static const int32_t none_edge = 0;
  const int32_t *snd = sender.empty() ? &none_edge : sender.data(), *rcv = receiver.empty() ? &none_edge : receiver.data();
  const int rc = api->compute(state, gpu_aware ? TM_DEVICE_EXCHANGE : 0, nlocal, nghost, int64_t(sender.size()), pos.data(), species.data(),
                              snd, rcv, &halo, version, chunk_width(),
                              &exchange_trampoline, this,
                              node_e.data(), frc.data(), vflag_global ? vir : nullptr,
                              vflag_atom ? avir.data() : nullptr, err, sizeof(err));
  if (rc) error->one(FLERR, "pair_style turbomace: {}", err);

  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k) f[i][k] += frc[size_t(3 * i + k)];  // ghosts too: newton pair sums them back
  if (eflag_global)
    for (int i = 0; i < nlocal; ++i)
      if (species_of_type[type[i]] >= 0) eng_vdwl += node_e[size_t(i)];
  if (eflag_atom)
    for (int i = 0; i < nlocal; ++i)
      if (species_of_type[type[i]] >= 0) eatom[i] += node_e[size_t(i)];
  if (vflag_atom)  // each edge's half at its sender and its receiver, ghosts too: newton pair sums them back (#429)
    for (int64_t i = 0; i < N; ++i)
      for (int k = 0; k < 6; ++k) vatom[i][k] -= avir[size_t(6 * i + k)];
  if (vflag_global) {  // this rank's edges (LAMMPS sums the ranks): W = -dE/dstrain, xx yy zz xy xz yz
    virial[0] -= vir[0];
    virial[1] -= vir[4];
    virial[2] -= vir[8];
    virial[3] -= vir[1];
    virial[4] -= vir[2];
    virial[5] -= vir[5];
  }
}

// The halo of the current neighbour lists. Each ghost learns its owner (rank, row) from one LAMMPS forward
// communication of two columns (multi-hop ghosts pass on what they received). Ghosts of this rank's own atoms
// (periodic images) become device copies; for the others each rank sends its owners the rows it needs, one
// list per image number (a row appears once per list, as the engine requires per peer), with MPI_Alltoallv.
void PairTurboMACE::build_halo()
{
  const int nlocal = atom->nlocal, nghost = atom->nghost, me = comm->me, nprocs = comm->nprocs;
  const int64_t N = int64_t(nlocal) + nghost;
  if (halo_comm == MPI_COMM_NULL) MPI_Comm_dup(world, &halo_comm);
  feat.resize(size_t(2 * N));
  for (int i = 0; i < nlocal; ++i) {
    feat[size_t(2 * i)] = double(me);
    feat[size_t(2 * i + 1)] = double(i);
  }
  width = 2;
  comm_forward = 2;
  discovering = 2;
  comm->forward_comm(this);
  discovering = 0;

  // per owner rank: per image number, the owner rows wanted and the ghost rows they fill
  std::map<int, std::vector<std::vector<int32_t>>> want_rows, want_ghosts;
  std::unordered_map<int64_t, int> seen;
  for (int k = 0; k < nghost; ++k) {
    const int r = int(feat[size_t(2 * (nlocal + k))]);
    const int32_t row = int32_t(feat[size_t(2 * (nlocal + k) + 1)]);
    const int c = seen[(int64_t(r) << 32) | int64_t(uint32_t(row))]++;
    auto &wr = want_rows[r], &wg = want_ghosts[r];
    if (int(wr.size()) <= c) {
      wr.resize(size_t(c) + 1);
      wg.resize(size_t(c) + 1);
    }
    wr[size_t(c)].push_back(row);
    wg[size_t(c)].push_back(int32_t(nlocal + k));
  }
  // requests to the other owners: [lists, length of each, rows...]
  std::vector<int> scount(size_t(nprocs), 0), rcount(size_t(nprocs), 0), sdispl(size_t(nprocs), 0),
      rdispl(size_t(nprocs), 0), sbuf, rbuf;
  for (int r = 0; r < nprocs; ++r) {
    sdispl[size_t(r)] = int(sbuf.size());
    auto it = want_rows.find(r);
    if (r == me || it == want_rows.end()) continue;
    sbuf.push_back(int(it->second.size()));
    for (const auto &l : it->second) sbuf.push_back(int(l.size()));
    for (const auto &l : it->second) sbuf.insert(sbuf.end(), l.begin(), l.end());
    scount[size_t(r)] = int(sbuf.size()) - sdispl[size_t(r)];
  }
  MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, halo_comm);
  int total = 0;
  for (int r = 0; r < nprocs; ++r) {
    rdispl[size_t(r)] = total;
    total += rcount[size_t(r)];
  }
  rbuf.resize(size_t(std::max(total, 1)));
  MPI_Alltoallv(sbuf.data(), scount.data(), sdispl.data(), MPI_INT, rbuf.data(), rcount.data(), rdispl.data(),
                MPI_INT, halo_comm);
  std::map<int, std::vector<std::vector<int32_t>>> give;  // per requesting rank: per image number, rows to send
  for (int r = 0; r < nprocs; ++r) {
    if (!rcount[size_t(r)]) continue;
    const int *m = rbuf.data() + rdispl[size_t(r)];
    const int nl = m[0];
    auto &g = give[r];
    g.resize(size_t(nl));
    int at = 1 + nl;
    for (int c = 0; c < nl; ++c) {
      g[size_t(c)].assign(m + at, m + at + m[1 + c]);
      at += m[1 + c];
    }
  }
  // the engine peers: images of own rows first, then (rank, image number) in rank order
  peer_rank.clear();
  peer_tag.clear();
  send_rows.clear();
  recv_rows.clear();
  send_off.assign(1, 0);
  recv_off.assign(1, 0);
  auto add = [&](int rank, int tag, const std::vector<int32_t> *snd, const std::vector<int32_t> *rcv) {
    peer_rank.push_back(rank);
    peer_tag.push_back(tag);
    if (snd) send_rows.insert(send_rows.end(), snd->begin(), snd->end());
    if (rcv) recv_rows.insert(recv_rows.end(), rcv->begin(), rcv->end());
    send_off.push_back(int64_t(send_rows.size()));
    recv_off.push_back(int64_t(recv_rows.size()));
  };
  if (want_rows.count(me))
    for (size_t c = 0; c < want_rows[me].size(); ++c) add(-1, 0, &want_rows[me][c], &want_ghosts[me][c]);
  n_self = int64_t(peer_rank.size());
  std::set<int> ranks;
  for (const auto &kv : want_rows)
    if (kv.first != me) ranks.insert(kv.first);
  for (const auto &kv : give) ranks.insert(kv.first);
  for (int r : ranks) {
    const auto *g = give.count(r) ? &give[r] : nullptr;
    const auto *w = want_ghosts.count(r) ? &want_ghosts[r] : nullptr;
    const size_t K = std::max(g ? g->size() : 0, w ? w->size() : 0);
    for (size_t c = 0; c < K; ++c)
      add(r, int(c), g && c < g->size() ? &(*g)[c] : nullptr, w && c < w->size() ? &(*w)[c] : nullptr);
  }
}

// One column chunk of a layer input (reverse 0: send rows -> the ghosts on other ranks) or of the ghosts'
// gradients (reverse 1: back to their owners), with MPI between the ranks of each peer. `send` and `recv` hold
// the MPI peers' rows in the engine's send_off / recv_off layouts (from the first MPI peer).
void PairTurboMACE::exchange(int reverse, int64_t w, int elem_size, const void *send, void *recv)
{
  const MPI_Datatype t = elem_size == 8 ? MPI_DOUBLE : MPI_FLOAT;
  const std::vector<int64_t> &out = reverse ? recv_off : send_off, &in = reverse ? send_off : recv_off;
  const int64_t out0 = out[size_t(n_self)], in0 = in[size_t(n_self)];
  std::vector<MPI_Request> req;
  req.reserve(2 * peer_rank.size());
  for (size_t p = size_t(n_self); p < peer_rank.size(); ++p) {
    const int64_t nin = in[p + 1] - in[p], nout = out[p + 1] - out[p];
    if (nin) {
      req.emplace_back();
      MPI_Irecv(static_cast<char *>(recv) + size_t((in[p] - in0) * w) * size_t(elem_size), int(nin * w), t,
                peer_rank[p], peer_tag[p], halo_comm, &req.back());
    }
    if (nout) {
      req.emplace_back();
      MPI_Isend(static_cast<const char *>(send) + size_t((out[p] - out0) * w) * size_t(elem_size), int(nout * w), t,
                peer_rank[p], peer_tag[p], halo_comm, &req.back());
    }
  }
  MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
}

// A polar model's long-range partial sums (structure factors, Fukui totals and their gradients), summed in place
// over all ranks (#429). The engine passes host memory, or device memory when the exchange is GPU-aware.
void PairTurboMACE::allreduce(double *buf, int64_t n)
{
  MPI_Allreduce(MPI_IN_PLACE, buf, int(n), MPI_DOUBLE, MPI_SUM, world);
}

int PairTurboMACE::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  for (int i = 0; i < n; ++i) std::memcpy(buf + int64_t(i) * width, feat.data() + int64_t(list[i]) * width, size_t(width) * sizeof(double));
  return int(n * width);
}

void PairTurboMACE::unpack_forward_comm(int n, int first, double *buf)
{
  std::memcpy(feat.data() + int64_t(first) * width, buf, size_t(int64_t(n) * width) * sizeof(double));
}

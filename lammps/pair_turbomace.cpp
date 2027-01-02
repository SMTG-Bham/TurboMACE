/* LAMMPS pair style for TurboMACE; see pair_turbomace.h. */
#include "pair_turbomace.h"

#include "atom.h"
#include "comm.h"
#include "compute.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#ifdef TM_LAMMPS_KOKKOS
#include "kokkos.h"
#endif

#include "turbomace/lammps_api.h"

#include <mpi.h>
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>  // OpenMPI: MPIX_Query_cuda_support
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#endif

using namespace LAMMPS_NS;

// Optional extension, separate from the versioned CPU/CUDA/Metal table.
extern "C" __attribute__((weak)) const tm_lammps_hip_api *turbomace_lammps_hip_api(void);
// weak: an older libturbomace_lammps (without the ISA variants) lacks it
extern "C" __attribute__((weak)) const char *turbomace_lammps_cpu_isa(void);
// weak: an older one lacks it (the log then does not name the library's version and commit)
extern "C" __attribute__((weak)) const char *turbomace_lammps_build(void);
// weak: an older one lacks them (compute turbomace/timing then has the pair style's own times only)
extern "C" __attribute__((weak)) int turbomace_lammps_set_timing(void *state, int on);
extern "C" __attribute__((weak)) int turbomace_lammps_read_timing(void *state, double *out, int n);
// weak: an older one lacks them (each rank then keeps its own spline tables)
extern "C" __attribute__((weak)) int turbomace_lammps_table_buffers(void *state, const void **p, size_t *n, int cap);
extern "C" __attribute__((weak)) int turbomace_lammps_adopt_tables(void *state, const void *const *p, const size_t *n,
                                                                    int count);
// weak: an older one lacks it (the CUDA engine then keeps every ghost as a row)
extern "C" __attribute__((weak)) int turbomace_lammps_set_box(void *state, const double *cell);
// weak: an older one lacks it (the graphs then always come from LAMMPS neighbour lists)
extern "C" __attribute__((weak)) int turbomace_lammps_search(void *state, double atoms, double cutoff, const int *periodic);
// weak: an older one lacks them (the halo of several ranks then goes through host memory)
extern "C" __attribute__((weak)) int turbomace_lammps_peer_export(void *state, int64_t bytes, void *handle);
extern "C" __attribute__((weak)) int turbomace_lammps_peer_open(void *state, int n, const void *handles);
extern "C" __attribute__((weak)) int turbomace_lammps_peer_copy(void *state, void *dst, int peer, int64_t offset,
                                                                int64_t bytes);
extern "C" __attribute__((weak)) const char *turbomace_lammps_peer_error(void);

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

// The build of the CPU engines libturbomace_lammps runs on x86-64 (x86-64-v4, x86-64-v3 or portable, chosen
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
  close_peers();
  if (halo_comm != MPI_COMM_NULL) MPI_Comm_free(&halo_comm);
  if (api && fd3) api->fd3_destroy(fd3);
  if (api && state) api->destroy(state);
  state = nullptr;
  free_shared_tables();  // after the engine that reads it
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
    error->all(FLERR, "Illegal pair_style turbomace command: pair_style turbomace model.tmace [head NAME] [precision fp32|fp64|mixed] "
                      "[chunk N] [device cuda|hip|metal|cpu|auto] [gpu_aware yes|no|auto] [ghbuf yes|no|auto] "
                      "[charge Q] [spin S] [efield EX EY EZ]");
  model_path = arg[0];
  model_head.clear();  // a re-issued pair_style without a head takes the new file's default
  fd3_on = false;      // and FourierD3 only when asked again
  const double real_defaults[7] = {0, 0, 0, 0, 6.0, 0.0, 1e-4};
  const int32_t int_defaults[5] = {0, 0, 0, 6, 0};
  std::copy(real_defaults, real_defaults + 7, fd3_real);
  std::copy(int_defaults, int_defaults + 5, fd3_int);
  if (api && fd3) api->fd3_destroy(fd3);
  fd3 = nullptr;
  fd3_tags.clear();
  for (int i = 1; i < narg; i += 2) {
    if (i + 1 >= narg) error->all(FLERR, "pair_style turbomace: missing value for {}", arg[i]);
    if (std::strncmp(arg[i], "fourier_d3", 10) == 0 || std::strncmp(arg[i], "fd3_", 4) == 0) {
      parse_fourier_d3(narg, arg, i);
    } else if (std::strcmp(arg[i], "efield") == 0) {  // a polar model's external electric field (V/Angstrom),
      if (i + 3 >= narg) error->all(FLERR, "pair_style turbomace: efield needs three values (EX EY EZ, V/Angstrom)");
      for (int k = 0; k < 3; ++k) efield[k] = utils::numeric(FLERR, arg[i + 1 + k], false, lmp);
      field_given = true;
      i += 2;  // the loop's step takes the third
    } else if (std::strcmp(arg[i], "head") == 0) {
      model_head = arg[i + 1];
    } else if (std::strcmp(arg[i], "precision") == 0) {
      precision = arg[i + 1];
      if (precision != "fp32" && precision != "fp64" && precision != "mixed")
        error->all(FLERR, "pair_style turbomace: precision must be fp32, fp64 or mixed");
    } else if (std::strcmp(arg[i], "device") == 0) {
      device_kind = arg[i + 1];
      if (device_kind != "cuda" && device_kind != "hip" && device_kind != "metal" &&
          device_kind != "cpu" && device_kind != "auto")
        error->all(FLERR, "pair_style turbomace: device must be cuda, hip, metal, cpu or auto");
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
    } else if (std::strcmp(arg[i], "charge") == 0) {  // a polar model's total charge (e), default 0
      total_charge = utils::numeric(FLERR, arg[i + 1], false, lmp);
      charge_given = true;
    } else if (std::strcmp(arg[i], "spin") == 0) {  // its spin multiplicity, default 1
      total_spin = utils::numeric(FLERR, arg[i + 1], false, lmp);
      if (total_spin < 1.0) error->all(FLERR, "pair_style turbomace: spin is a multiplicity, at least 1");
      charge_given = true;
    } else {
      error->all(FLERR, "pair_style turbomace: unknown keyword {}", arg[i]);
    }
  }
  const bool fd3_options = fd3_real[4] != 6.0 || fd3_real[5] != 0.0 || fd3_int[0] || fd3_int[3] != 6;
  if (fd3_options && !fd3_on) error->all(FLERR, "pair_style turbomace: fd3_* options need the fourier_d3 keyword");
  if (fd3_on && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run FourierD3 (fourier_d3); use pair_style turbomace");
  load_model();
  remap_species();
}

// fourier_d3 S6 S8 A1 A2, fd3_mesh N | N0 N1 N2, fd3_spacing DX, fd3_cn_cutoff R, fd3_order P. On return i
// points at the last value used minus one (the settings loop adds 2).
void PairTurboMACE::parse_fourier_d3(int narg, char **arg, int &i)
{
  const std::string key = arg[i];
  auto value = [&](int k) {
    if (i + k >= narg) error->all(FLERR, "pair_style turbomace: {} needs more values", key);
    return utils::numeric(FLERR, arg[i + k], false, lmp);
  };
  auto is_number = [&](int k) {
    if (i + k >= narg) return false;
    char *end = nullptr;
    std::strtod(arg[i + k], &end);
    return end && *end == '\0';
  };
  int used = 1;
  if (key == "fourier_d3") {
    for (int k = 0; k < 4; ++k) fd3_real[k] = value(1 + k);
    fd3_on = true;
    used = 4;
  } else if (key == "fd3_mesh") {
    const int n0 = int(value(1));
    if (is_number(2) && is_number(3)) {
      fd3_int[0] = n0;
      fd3_int[1] = int(value(2));
      fd3_int[2] = int(value(3));
      used = 3;
    } else {
      fd3_int[0] = fd3_int[1] = fd3_int[2] = n0;
    }
    if (std::min({fd3_int[0], fd3_int[1], fd3_int[2]}) < 4)
      error->all(FLERR, "pair_style turbomace: fd3_mesh needs at least four points per axis");
  } else if (key == "fd3_spacing") {
    fd3_real[5] = value(1);
    if (!(fd3_real[5] > 0)) error->all(FLERR, "pair_style turbomace: fd3_spacing must be positive");
  } else if (key == "fd3_cn_cutoff") {
    fd3_real[4] = value(1);
    if (!(fd3_real[4] > 0)) error->all(FLERR, "pair_style turbomace: fd3_cn_cutoff must be positive");
  } else if (key == "fd3_order") {
    fd3_int[3] = int(value(1));
  } else {
    error->all(FLERR, "pair_style turbomace: unknown keyword {}", key);
  }
  if (fd3_real[5] > 0 && fd3_int[0])
    error->all(FLERR, "pair_style turbomace: fd3_mesh and fd3_spacing are mutually exclusive");
  i += used - 1;
}

// Rank 0 gathers every mapped atom, evaluates FourierD3 for the box and scatters the forces (and per-atom energies)
// back; its energy and virial count once (on rank 0), as LAMMPS sums them over the ranks.
void PairTurboMACE::compute_fourier_d3(int /*eflag*/, int /*vflag*/)
{
  if (!(domain->xperiodic && domain->yperiodic && domain->zperiodic))
    error->all(FLERR, "pair_style turbomace: fourier_d3 needs a box periodic in all three directions (it never falls "
                      "back to real-space D3)");
  if (vflag_atom)
    error->all(FLERR, "pair_style turbomace: per-atom virials are not available with fourier_d3");
  const int nlocal = atom->nlocal;
  const int *type = atom->type;
  const tagint *tag = atom->tag;
  double **x = atom->x, **f = atom->f;
  std::vector<int> local;
  for (int i = 0; i < nlocal; ++i)
    if (species_of_type[type[i]] >= 0) local.push_back(i);
  const int m = int(local.size()), nprocs = comm->nprocs, me = comm->me;
  std::vector<tagint> my_tag(m);
  std::vector<int> my_z(m);
  std::vector<double> my_x(size_t(3) * m);
  for (int k = 0; k < m; ++k) {
    const int i = local[k];
    my_tag[k] = tag[i];
    my_z[k] = z_of_type[type[i]];
    for (int c = 0; c < 3; ++c) my_x[3 * k + c] = x[i][c];
  }
  std::vector<int> counts(nprocs), offs(nprocs + 1, 0), counts3(nprocs), offs3(nprocs, 0);
  MPI_Gather(&m, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, world);
  for (int r = 0; r < nprocs; ++r) {
    offs[r + 1] = offs[r] + counts[r];
    counts3[r] = 3 * counts[r];
    offs3[r] = 3 * offs[r];
  }
  const int total = me == 0 ? offs[nprocs] : 0;
  std::vector<tagint> all_tag(std::max(total, 1));
  std::vector<int> all_z(std::max(total, 1));
  std::vector<double> all_x(std::max(3 * total, 1));
  MPI_Gatherv(my_tag.data(), m, MPI_LMP_TAGINT, all_tag.data(), counts.data(), offs.data(), MPI_LMP_TAGINT, 0, world);
  MPI_Gatherv(my_z.data(), m, MPI_INT, all_z.data(), counts.data(), offs.data(), MPI_INT, 0, world);
  MPI_Gatherv(my_x.data(), 3 * m, MPI_DOUBLE, all_x.data(), counts3.data(), offs3.data(), MPI_DOUBLE, 0, world);
  std::vector<double> all_f(std::max(3 * total, 1)), all_e(std::max(total, 1));
  double energy = 0.0, vir[9] = {0};
  int status = 0;
  char err[1024] = {0};
  if (me == 0) {
    std::vector<int> order(total);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return all_tag[a] < all_tag[b]; });
    std::vector<tagint> tags(total);
    std::vector<int32_t> zs(total);
    std::vector<double> xs(size_t(3) * total), fs(size_t(3) * total), es(total);
    for (int k = 0; k < total; ++k) {
      tags[k] = all_tag[order[k]];
      zs[k] = all_z[order[k]];
      for (int c = 0; c < 3; ++c) xs[3 * k + c] = all_x[3 * order[k] + c];
    }
    if (!fd3 || tags != fd3_tags || zs != fd3_z) {  // a new set of atoms or elements: a new context
      if (fd3) api->fd3_destroy(fd3);
      fd3 = api->fd3_create(zs.data(), total, fd3_real, fd3_int, on_cpu || on_metal ? -1 : device, err, sizeof(err));
      fd3_tags = tags;
      fd3_z = zs;
      if (!fd3) status = 1;
    }
    const double *h = domain->h;  // rows a = (xprd 0 0), b = (xy yprd 0), c = (xz yz zprd)
    const double cell[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
    if (!status && api->fd3_compute(fd3, xs.data(), cell, &energy, fs.data(), vir, eflag_atom ? es.data() : nullptr,
                                    err, sizeof(err)) != 0)
      status = 1;
    for (int k = 0; k < total && !status; ++k) {
      for (int c = 0; c < 3; ++c) all_f[3 * order[k] + c] = fs[3 * k + c];
      all_e[order[k]] = es[k];
    }
  }
  MPI_Bcast(&status, 1, MPI_INT, 0, world);
  if (status) error->all(FLERR, "pair_style turbomace: fourier_d3: {}", me == 0 ? err : "failed on rank 0");
  std::vector<double> my_f(std::max(3 * m, 1)), my_e(std::max(m, 1));
  MPI_Scatterv(all_f.data(), counts3.data(), offs3.data(), MPI_DOUBLE, my_f.data(), 3 * m, MPI_DOUBLE, 0, world);
  if (eflag_atom)
    MPI_Scatterv(all_e.data(), counts.data(), offs.data(), MPI_DOUBLE, my_e.data(), m, MPI_DOUBLE, 0, world);
  for (int k = 0; k < m; ++k) {
    for (int c = 0; c < 3; ++c) f[local[k]][c] += my_f[3 * k + c];
    if (eflag_atom) eatom[local[k]] += my_e[k];
  }
  if (me == 0) {
    if (eflag_global) eng_vdwl += energy;
    if (vflag_global) {  // W = -dE/dstrain: xx yy zz xy xz yz
      virial[0] -= vir[0];
      virial[1] -= vir[4];
      virial[2] -= vir[8];
      virial[3] -= vir[1];
      virial[4] -= vir[2];
      virial[5] -= vir[5];
    }
  }
}

// A re-issued pair_style keeps the pair_coeff but loads a model whose element order may differ: the species of each
// type follow its element.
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

// Read the model natively on this rank's GPU (the one KOKKOS runs on for turbomace/kk, else the local rank modulo the
// visible GPUs; TM_LAMMPS_DEVICE overrides), on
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
  // HIP is explicit. Auto retains the established CUDA, Metal and CPU order.
  on_hip = device_kind == "hip";
  const auto *hip = on_hip && turbomace_lammps_hip_api ? turbomace_lammps_hip_api() : nullptr;
  const bool have_hip = hip && hip->version == TM_LAMMPS_HIP_API_VERSION && hip->devices && hip->load_head;
  const int ngpu = on_hip ? (have_hip ? hip->devices() : 0) :
      (device_kind == "cuda" || device_kind == "auto" ? api->cuda_devices() : 0);
  // Failures every rank reports alike end the run with error->all; error->one would abort the MPI job (fatal to a
  // library caller such as Python, and the other ranks would wait). A failure that may be rank-local (a device that
  // is missing on one node, a file one rank cannot read) is agreed on first, so every rank reaches error->all.
  auto agree = [&](bool failed, const std::string &msg) {
    int bad = failed ? 1 : 0, any = 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, world);
    if (any)
      error->all(FLERR, "{}", failed ? msg : std::string("pair_style turbomace: the model could not be set up on "
                                                           "another rank"));
  };
  if (on_hip) {
    agree(!have_hip, "pair_style turbomace: device hip needs libturbomace_lammps_hip with HIP API v1");
    agree(ngpu == 0, "pair_style turbomace: no HIP device (device hip)");
    if (gpu_aware_opt == "yes")
      error->all(FLERR, "pair_style turbomace: device hip requires host-staged MPI (gpu_aware no)");
    if (precision == "mixed" || fd3_on)
      error->all(FLERR, "pair_style turbomace: device hip requires fp32 or fp64 without fourier_d3");
#ifndef TM_KOKKOS_HIP
    if (kokkos_variant)
      error->all(FLERR, "pair_style turbomace/kk: device hip requires a HIP Kokkos build");
#endif
  }
  agree(device_kind == "cuda" && ngpu == 0, "pair_style turbomace: no CUDA device (device cuda)");
  // Metal: fp32 (Apple GPUs have no float64). Several ranks exchange the layer features through host memory.
  // They share the one GPU of a Mac, so one rank is fastest, but several Metal ranks still beat several CPU ranks,
  // so auto takes Metal on any number of ranks in fp32. Every rank must choose alike: auto uses Metal only when every
  // rank sees a Metal device.
  int nmetal = ngpu == 0 && (device_kind == "metal" || device_kind == "auto") ? api->metal_devices() : 0;
  if (device_kind == "auto" && comm->nprocs > 1) {
    int fewest = nmetal;
    MPI_Allreduce(&nmetal, &fewest, 1, MPI_INT, MPI_MIN, world);
    nmetal = fewest;
  }
  if (device_kind == "metal") {
    agree(nmetal == 0, "pair_style turbomace: no Metal device (device metal needs macOS and a TurboMACE build "
                       "with the Metal backend)");
    if (precision != "fp32")
      error->all(FLERR, "pair_style turbomace: device metal computes in float32 (Apple GPUs have no float64): use "
                        "precision fp32");
  }
  on_metal = nmetal > 0 && (device_kind == "metal" || precision == "fp32");
  on_cpu = ngpu == 0 && !on_metal;
  // mixed: the CUDA float32 engine with its mixed-precision kernels (set_option "mixed" below)
  if (precision == "mixed" && (on_cpu || on_metal))
    error->all(FLERR, "pair_style turbomace: precision mixed runs on CUDA only; use precision fp32 on the {}",
               on_metal ? "Metal GPU" : "CPU");
  device = on_metal ? TM_LOAD_METAL : on_cpu ? -1 : local_rank % ngpu;
  if (const int kk = kokkos_device(); kk >= 0 && !on_cpu && !on_metal) device = kk;
  if (const char *d = std::getenv("TM_LAMMPS_DEVICE"); d && !on_cpu && !on_metal) {
    if (on_hip) {
      char *end = nullptr;
      const long id = std::strtol(d, &end, 10);
      device = *d && !*end && id >= 0 && id < ngpu ? int(id) : -1;
    } else device = std::atoi(d);
  }
  if (on_hip) {
    agree(device < 0 || device >= ngpu, "pair_style turbomace: invalid HIP ordinal in TM_LAMMPS_DEVICE");
    agree(kokkos_device() >= 0 && kokkos_device() != device,
          "pair_style turbomace/kk: HIP ordinal must match the Kokkos device");
  }
  // The exchange with other ranks straight from device buffers needs a CUDA-aware MPI *transport*: OpenMPI built
  // with CUDA reports support (MPIX_Query_cuda_support) but its default single-node path (pml ob1) segfaults on
  // device pointers; pml ucx works. So it is opt-in: gpu_aware yes, or auto (trust the MPI's report).
  gpu_aware = false;
  const bool on_cuda = !on_cpu && !on_metal && !on_hip;
  if (on_cuda && gpu_aware_opt == "yes") gpu_aware = true;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  if (on_cuda && gpu_aware_opt == "auto") gpu_aware = MPIX_Query_cuda_support() == 1;
#endif
  close_peers();
  if (api && state) api->destroy(state);
  state = nullptr;
  free_shared_tables();
  tables_tried = false;
  char err[1024] = {0};
  const auto load = on_hip ? hip->load_head : api->load_head;
  state = load(model_path.c_str(), model_head.c_str(), precision != "fp64", device, 0.0, 0, err, sizeof(err));
  agree(!state, fmt::format("pair_style turbomace: loading {} failed: {}", model_path, err));
  if (on_hip)
    agree(api->set_option(state, "mpi_rank", comm->me, err, sizeof(err)) != 0,
          "pair_style turbomace: cannot identify the HIP rank");
  if (precision == "mixed")
    agree(api->set_option(state, "mixed", 1, err, sizeof(err)) != 0,
          fmt::format("pair_style turbomace: precision mixed: {}", err));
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
  les = info.les != 0;  // a MACELES model: long_range too (set_polar's box every step)
  if (les && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run MACELES (latent Ewald) models; use pair_style turbomace");
  if (long_range && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run polar (long-range electrostatic) models; use "
                      "pair_style turbomace");
  if (les && (charge_given || field_given))
    error->all(FLERR, "pair_style turbomace: {} is a MACELES model, which takes no charge, spin or efield",
               model_path);
  field_model = info.field_model != 0;
  if (field_model && kokkos_variant)
    error->all(FLERR, "pair_style turbomace/kk does not run MACEField models; use pair_style turbomace");
  if ((charge_given || (field_given && !field_model)) && !long_range)
    error->all(FLERR, "pair_style turbomace: charge and spin apply to polar models, efield to polar and MACEField models; "
                      "{} is not one (fix a joint embedding's charge and spin at export: turbomace-export "
                      "--total-charge Q --total-spin S)",
               model_path);
  // A field acts on every atom a rank sees, ghost images included: it runs on one rank, the ghosts folded
  if (long_range && comm->nprocs > 1 && (efield[0] != 0.0 || efield[1] != 0.0 || efield[2] != 0.0))
    error->all(FLERR, "pair_style turbomace: a polar model with an efield runs on one MPI rank ({} ranks here)",
               comm->nprocs);
  // The CPU and Metal engines run a polar or MACELES model on one rank with the ghosts folded onto their owners,
  // and on several in a fully periodic box with each rank's owned atoms in the long-range sums, summed over the ranks
  // (as CUDA's); open and slab boxes and a field stay on one rank (the checks above and in init_style)
  r_max = info.r_max;
  halo_cols = std::max<int64_t>(info.halo_width, 1);
  model_z.assign(info.atomic_numbers, info.atomic_numbers + info.n_elements);
  bool device_exchange = gpu_aware;
#ifdef TM_LAMMPS_KOKKOS
  // turbomace/kk follows the Kokkos package setting instead of the plain pair_style keyword.
  if (kokkos_variant) device_exchange = !on_hip && lmp->kokkos->gpu_aware_flag;
#endif
  find_peers(on_cuda && !device_exchange);
  if (comm->me == 0) {
    // the library's own build: this plugin is compiled separately and may come from another commit
    if (turbomace_lammps_build) utils::logmesg(lmp, "TurboMACE {}\n", turbomace_lammps_build());
    if (on_cpu)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the CPU{}{}\n", model_path, precision,
                     r_max, model_z.size(), cpu_isa_note(),
                     nmetal > 0 && device_kind == "auto" ? " (the Metal GPU runs fp32 only)" : "");
    else if (on_metal && comm->nprocs == 1)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the Metal GPU (one rank)\n", model_path,
                     precision, r_max, model_z.size());
    else if (on_metal)
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, on the Metal GPU ({} ranks, host-staged MPI "
                          "exchange)\n",
                     model_path, precision, r_max, model_z.size(), comm->nprocs);
    else {
      utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, {} device {} on rank 0, {}{} exchange\n",
                     model_path, precision, r_max, model_z.size(), on_hip ? "HIP" : "CUDA", device,
                     kokkos_variant ? "KOKKOS " : "",
                     device_exchange ? "GPU-aware MPI" : peer_gpus ? "GPU to GPU" : "host-staged MPI");
    }
  }
}

// Columns per halo message (the chunk keyword, else the default): on the CPU every layer input in one message (one
// round of the exchange per layer input: chunk 512 against 256 is 0.6-1.6% faster on Grace for MACE-MP-0 and
// MACE-MPA-0, whose layer inputs are 512 columns wide, bit-identical, jobs 5999862), on a GPU at most 256 columns
// (the staging buffers hold rows x chunk)
int64_t PairTurboMACE::chunk_width() const
{
  const int64_t c = chunk > 0 ? chunk : on_cpu ? halo_cols : 256;
  return std::min<int64_t>(c, halo_cols);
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
    // NULL: pair_style hybrid gives this type to another style; it has no edges and no energy here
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
  if (fd3) api->fd3_destroy(fd3);  // each run chooses its default FourierD3 mesh from its first box
  fd3 = nullptr;
  // CUDA: the engine finds the neighbours itself at every rebuild, so LAMMPS builds no list. Its list has the same
  // pairs unless it leaves some out (exclusions, bonded neighbours, NULL types, hybrid).
  engine_search = false;
  if (!on_hip && turbomace_lammps_search && turbomace_lammps_set_box) {
    bool all = force->pair == this && atom->molecular == Atom::ATOMIC && neighbor->nex_type == 0 &&
        neighbor->nex_group == 0 && neighbor->nex_mol == 0;
    for (int t = 1; t <= atom->ntypes; ++t) all = all && species_of_type[size_t(t)] >= 0;
    const double rows = all ? double(atom->natoms) / comm->nprocs : 0.0;
    // KOKKOS builds its list on the GPU: kept while the pairs of a rank fit in one
    const char *e = std::getenv("TM_LAMMPS_SEARCH");
    const bool listed = kokkos_variant && rows < double(1 << 21) && !(e && std::atoi(e) > 0);
    const int periodic[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
    engine_search = turbomace_lammps_search(state, listed ? 0.0 : rows, r_max + neighbor->skin, periodic) == 1;
  }
  last_rows = -1;  // the first step takes a new graph, from the list or the search
  if (const char *e = std::getenv("TM_LAMMPS_SKIN")) near_skin = std::max(0.0, std::atof(e));
  near_only = on_cpu && neighbor->skin > near_skin;
  if (!engine_search) neighbor->add_request(this, NeighConst::REQ_FULL);
  // the halo discovery's forward communication: two doubles per atom (owner rank, owner row)
  comm_forward = 2;
  comm_reverse = 0;
  // compute turbomace/timing: timed while one is defined, looked up at every run (computes are initialised
  // after the pair style, and an uncompute between runs turns the timers off again)
  timing.on = false;
  for (const Compute *c : modify->get_compute_list())
    if (std::strcmp(c->style, "turbomace/timing") == 0) timing.on = true;
  apply_timing();
}

// The record restarts with every run: the pair style's sums and the library's (which also hooks or unhooks the engine)
void PairTurboMACE::apply_timing()
{
  timing.total = timing.graph = 0.0;
  timing.calls = 0;
  if (turbomace_lammps_set_timing && state) turbomace_lammps_set_timing(state, timing.on ? 1 : 0);
}

int64_t PairTurboMACE::take_timing(double *ms)
{
  std::fill(ms, ms + kTimingSlots, 0.0);
  double lib[TM_TIMING_NVALUES] = {0};
  if (turbomace_lammps_read_timing && state && timing.on) turbomace_lammps_read_timing(state, lib, TM_TIMING_NVALUES);
  ms[TmTotal] = timing.total;
  ms[TmGraph] = timing.graph + lib[TM_TIMING_GRAPH];
  ms[TmH2D] = lib[TM_TIMING_H2D];
  ms[TmForward] = lib[TM_TIMING_FORWARD];
  ms[TmBackward] = lib[TM_TIMING_BACKWARD];
  ms[TmD2H] = lib[TM_TIMING_D2H];
  ms[TmCommFwd] = lib[TM_TIMING_COMM_FWD];
  ms[TmCommRev] = lib[TM_TIMING_COMM_REV];
  const int64_t calls = timing.calls;
  timing.total = timing.graph = 0.0;
  timing.calls = 0;
  return calls;
}

double PairTurboMACE::init_one(int, int)
{
  return r_max;
}

// The CUDA engine folds the ghosts onto their owners when all are images of this rank's atoms, and forms the image
// shifts from the box of the step.
void PairTurboMACE::give_box()
{
  if (!turbomace_lammps_set_box) return;
  const double *h = domain->h;  // xprd yprd zprd yz xz xy: rows a = (xprd 0 0), b = (xy yprd 0), c = (xz yz zprd)
  const double cell[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
  turbomace_lammps_set_box(state, cell);
}

void PairTurboMACE::compute(int eflag, int vflag)
{
  const bool timed = timing.on;  // compute turbomace/timing
  if (timed) timing.t0 = Timing::clk::now();
  ev_init(eflag, vflag);
  const int nlocal = atom->nlocal, nghost = atom->nghost;
  const int64_t N = int64_t(nlocal) + nghost;
  double **x = atom->x, **f = atom->f;
  const int *type = atom->type;

  pos.resize(size_t(N) * 3);
  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k) pos[size_t(3 * i + k)] = x[i][k];
  // the graph changes only with its pairs: when LAMMPS rebuilds its lists (or the atom count changes), and on the
  // CPU when an atom has moved far enough that a pair left out could count (take_pairs). The types may change
  // without one (fix sgcmc sets them and forward-communicates them from post_force): they are compared on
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
  int choose = rebuild || pairs_moved();
  if (near_only && comm->nprocs > 1)  // the ranks agree, as the ghosts they exchange follow the pairs
    MPI_Allreduce(MPI_IN_PLACE, &choose, 1, MPI_INT, MPI_MAX, world);
  if (choose) {
    if (timed) timing.tg = Timing::clk::now();
    take_pairs();
    if (rebuild || comm->nprocs > 1) take_halo();
    last_rows = N;
    changed = true;
    if (timed) timing.graph += Timing::ms(timing.tg);
  }
  if (changed) ++version;
  node_e.resize(size_t(std::max(nlocal, 1)));
  frc.resize(size_t(N) * 3);
  char err[1024] = {0};
  if (long_range) {  // a polar model: this step's box, the charge and spin; the long-range sums over the ranks
    // A box open in some direction (open and slab boxes): the real-space and slab-corrected sums need every atom
    // on the rank, so one rank. The ghosts of a slab are images across its periodic directions.
    const bool periodic3 = domain->xperiodic && domain->yperiodic && domain->zperiodic;
    if (!periodic3 && comm->nprocs > 1)
      error->all(FLERR, "pair_style turbomace: {} models in a box that is not periodic in all three directions "
                        "(open and slab boxes) run on one MPI rank ({} ranks here): their long-range sums need every "
                        "atom on the rank",
                 les ? "MACELES" : "polar", comm->nprocs);
    const double *h = domain->h;  // xprd yprd zprd yz xz xy: rows a = (xprd 0 0), b = (xy yprd 0), c = (xz yz zprd)
    const double cell[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
    const int pbc[3] = {domain->xperiodic ? 1 : 0, domain->yperiodic ? 1 : 0, domain->zperiodic ? 1 : 0};
    if (api->set_polar(state, cell, pbc, total_charge, total_spin, efield, &allreduce_trampoline, this, comm->me == 0,
                       err, sizeof(err)) != 0)
      error->all(FLERR, "pair_style turbomace: {}", err);
  }
  if (field_model && api->set_field(state, efield, err, sizeof(err)) != 0)  // a MACEField model's field
    error->all(FLERR, "pair_style turbomace: {}", err);
  give_box();
  double vir[9] = {0};
  if (vflag_atom) avir.resize(size_t(N) * 6);
  tm_halo_spec halo{int64_t(peer_rank.size()), peer_rank.data(), send_off.data(), send_rows.data(),
                    recv_off.data(), recv_rows.data()};
  // A rank with no edges (no owned atoms, or only ghosts) has empty vectors, whose data() may be null: the engine
  // reads a null edge list as "not given", so hand it a valid pointer
  static const int32_t none_edge = 0;
  const int32_t *snd = sender.empty() ? &none_edge : sender.data(), *rcv = receiver.empty() ? &none_edge : receiver.data();
  const int64_t n_edge = engine_search ? -1 : int64_t(sender.size());
  const int flags = gpu_aware ? TM_DEVICE_EXCHANGE : peer_gpus ? TM_PEER_EXCHANGE : 0;
  const int rc = api->compute(state, flags, nlocal, nghost, n_edge, pos.data(), species.data(),
                              snd, rcv, &halo, version, chunk_width(),
                              &exchange_trampoline, this,
                              node_e.data(), frc.data(), vflag_global ? vir : nullptr,
                              vflag_atom ? avir.data() : nullptr, err, sizeof(err));
  if (rc) error->one(FLERR, "pair_style turbomace: {}", err);
  if (!tables_tried) share_tables();  // the first call has built the spline tables

  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k) f[i][k] += frc[size_t(3 * i + k)];  // ghosts too: newton pair sums them back
  if (eflag_global)
    for (int i = 0; i < nlocal; ++i)
      if (species_of_type[type[i]] >= 0) eng_vdwl += node_e[size_t(i)];
  if (eflag_atom)
    for (int i = 0; i < nlocal; ++i)
      if (species_of_type[type[i]] >= 0) eatom[i] += node_e[size_t(i)];
  if (vflag_atom)  // each edge's half at its sender and its receiver, ghosts too: newton pair sums them back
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
  if (fd3_on) compute_fourier_d3(eflag, vflag);
  if (timed) {
    timing.total += Timing::ms(timing.t0);
    ++timing.calls;
  }
}

// The engine's pairs from the LAMMPS list. Pairs beyond the cutoff add nothing, but each costs the CPU engine time and
// memory, and with the default skin of 2 A they are about half of the list. So the CPU gets those within r_max +
// near_skin, and chooses again from the same list once an atom has moved by half of near_skin. GPUs get all pairs: a new
// graph costs them more. The halo follows the pairs: build_halo leaves out the ghosts that are in none.
void PairTurboMACE::take_pairs()
{
  near_pos.clear();
  if (engine_search) {
    sender.clear();
    receiver.clear();
    return;
  }
  if (near_only) near_pos = pos;
  const int *type = atom->type, inum = list->inum;
  const double reach = near_only ? r_max + near_skin : std::numeric_limits<double>::infinity();
  // Each atom writes the neighbours it keeps to its own part of `kept`. They then move together, in the list's order.
  std::vector<int64_t> from(size_t(inum) + 1, 0), to(size_t(inum) + 1, 0);
  for (int ii = 0; ii < inum; ++ii) from[size_t(ii) + 1] = from[size_t(ii)] + list->numneigh[list->ilist[ii]];
  if (int64_t(kept.size()) < from.back()) kept.resize(size_t(from.back()));
  const bool many = from.back() > 100000;  // below that the threads do not pay off
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (many)
#endif
  for (int ii = 0; ii < inum; ++ii) {
    const int i = list->ilist[ii], *neighbours = list->firstneigh[i];
    if (species_of_type[type[i]] < 0) continue;
    const double x = pos[3 * size_t(i)], y = pos[3 * size_t(i) + 1], z = pos[3 * size_t(i) + 2];
    int32_t *out = kept.data() + from[size_t(ii)];
    int64_t n = 0;
    for (int jj = 0; jj < list->numneigh[i]; ++jj) {  // no branch: whether a pair stays cannot be predicted
      const int j = neighbours[jj] & NEIGHMASK;
      const double dx = pos[3 * size_t(j)] - x, dy = pos[3 * size_t(j) + 1] - y, dz = pos[3 * size_t(j) + 2] - z;
      out[n] = j;
      n += int(!(dx * dx + dy * dy + dz * dz > reach * reach)) & int(species_of_type[type[j]] >= 0);
    }
    to[size_t(ii) + 1] = n;
  }
  std::partial_sum(to.begin(), to.end(), to.begin());
  sender.resize(size_t(to.back()));
  receiver.resize(size_t(to.back()));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (many)
#endif
  for (int ii = 0; ii < inum; ++ii) {
    const int64_t n = to[size_t(ii) + 1] - to[size_t(ii)];
    std::copy_n(kept.data() + from[size_t(ii)], n, sender.data() + to[size_t(ii)]);
    std::fill_n(receiver.data() + to[size_t(ii)], n, list->ilist[ii]);
  }
}

// Whether a pair that take_pairs left out could be inside the cutoff by now
bool PairTurboMACE::pairs_moved() const
{
  const double most = 0.25 * near_skin * near_skin;
  for (size_t i = 0; i < near_pos.size(); i += 3) {
    const double dx = pos[i] - near_pos[i], dy = pos[i + 1] - near_pos[i + 1], dz = pos[i + 2] - near_pos[i + 2];
    if (!(dx * dx + dy * dy + dz * dz < most)) return true;
  }
  return false;
}

void PairTurboMACE::take_halo()
{
  if (!engine_search || comm->nprocs > 1) return build_halo();
  peer_rank.clear();  // one rank whose engine searches the periodic box: the ghosts are not used
  send_rows.clear();
  recv_rows.clear();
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
  // CPU ranks exchange only the ghosts that are neighbours: with few atoms per rank, a third of all
  const bool neighbours = on_cpu && nprocs > 1;
  std::vector<char> used(size_t(nghost), !neighbours);
  if (neighbours)
    for (const int32_t j : sender)
      if (j >= nlocal) used[size_t(j - nlocal)] = 1;
  for (int k = 0; k < nghost; ++k) {
    if (!used[size_t(k)]) continue;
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
  if (peer_gpus) open_peers(std::max<int64_t>({send_off.back(), recv_off.back(), 1}) * chunk_width() *
                            (precision == "fp64" ? 8 : 4));
}

// Ranks of one machine whose GPUs can read each other's memory exchange the halo from GPU to GPU (see
// turbomace_lammps_peer_copy), which spares the copies through host memory and MPI. Tried once with a small buffer.
// TM_LAMMPS_PEER=0: off. Every rank calls this, and `able` is this rank's own state.
void PairTurboMACE::find_peers(bool able)
{
  peer_gpus = false;
  if (comm->nprocs == 1) return;
  const char *env = std::getenv("TM_LAMMPS_PEER");
  int ok = able && turbomace_lammps_peer_export && !(env && std::strcmp(env, "0") == 0), every = 0;
  MPI_Allreduce(&ok, &every, 1, MPI_INT, MPI_MIN, world);
  if (!every) return;
  MPI_Comm node;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, comm->me, MPI_INFO_NULL, &node);
  int here = 0, least = 0;
  MPI_Comm_size(node, &here);
  MPI_Comm_free(&node);
  MPI_Allreduce(&here, &least, 1, MPI_INT, MPI_MIN, world);
  if (least < comm->nprocs) return;
  peer_gpus = true;
  open_peers(4096);
}

// The send buffers of this graph's halo, each rank's open to the others. A buffer that must grow moves, so all mappings
// are closed first. If a rank cannot map one, all go back to the exchange through host memory.
void PairTurboMACE::open_peers(int64_t bytes)
{
  const int n = comm->nprocs;
  int moves = turbomace_lammps_peer_export(state, bytes, nullptr), any = 0;
  if (!peers_open) moves = 1;
  MPI_Allreduce(&moves, &any, 1, MPI_INT, MPI_MAX, world);
  if (any) {
    close_peers();
    std::vector<char> own(TM_PEER_HANDLE), all(size_t(n) * TM_PEER_HANDLE);
    int ok = turbomace_lammps_peer_export(state, bytes, own.data()) >= 0, every = 0;
    MPI_Allreduce(&ok, &every, 1, MPI_INT, MPI_MIN, world);
    if (every) {
      MPI_Allgather(own.data(), TM_PEER_HANDLE, MPI_CHAR, all.data(), TM_PEER_HANDLE, MPI_CHAR, world);
      // the other ranks' buffers in rank order, without this rank's (a process cannot map its own)
      all.erase(all.begin() + comm->me * TM_PEER_HANDLE, all.begin() + (comm->me + 1) * TM_PEER_HANDLE);
      ok = turbomace_lammps_peer_open(state, n - 1, all.data()) == 0;
      MPI_Allreduce(&ok, &every, 1, MPI_INT, MPI_MIN, world);
    }
    peers_open = true;
    if (!every) {
      if (!ok)
        utils::logmesg(lmp, "TurboMACE: rank {} cannot read another rank's GPU ({}), so the halo goes through host memory\n",
                       comm->me, turbomace_lammps_peer_error());
      close_peers();
      peer_gpus = false;
      return;
    }
  }
  // where each peer's rows start in its buffer: those it sends, and the ghosts whose gradients it returns
  const size_t np = peer_rank.size();
  far_off.assign(2 * np, 0);
  std::vector<int64_t> mine(2 * np);
  std::vector<MPI_Request> req;
  for (size_t p = size_t(n_self); p < np; ++p) {
    mine[2 * p] = send_off[p];
    mine[2 * p + 1] = recv_off[p];
    req.resize(req.size() + 2);
    MPI_Irecv(&far_off[2 * p], 2, MPI_INT64_T, peer_rank[p], peer_tag[p], halo_comm, &req[req.size() - 2]);
    MPI_Isend(&mine[2 * p], 2, MPI_INT64_T, peer_rank[p], peer_tag[p], halo_comm, &req.back());
  }
  MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
}

void PairTurboMACE::close_peers()
{
  if (!peers_open) return;
  peers_open = false;
  if (state) turbomace_lammps_peer_open(state, 0, nullptr);
  MPI_Barrier(world);  // no rank frees a buffer that another has mapped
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
  if (peer_gpus) {
    // an empty message per peer: its rows are packed, and below: they have been read
    auto tell = [&](const std::vector<int64_t> &from, const std::vector<int64_t> &to) {
      req.clear();
      for (size_t p = size_t(n_self); p < peer_rank.size(); ++p) {
        if (to[p + 1] > to[p])
          MPI_Irecv(nullptr, 0, MPI_CHAR, peer_rank[p], peer_tag[p], halo_comm, &req.emplace_back());
        if (from[p + 1] > from[p])
          MPI_Isend(nullptr, 0, MPI_CHAR, peer_rank[p], peer_tag[p], halo_comm, &req.emplace_back());
      }
      MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
    };
    tell(out, in);
    const int64_t row = w * elem_size;
    bool ok = true;
    for (size_t p = size_t(n_self); p < peer_rank.size(); ++p)
      if (in[p + 1] > in[p])
        ok = ok && turbomace_lammps_peer_copy(state, static_cast<char *>(recv) + (in[p] - in0) * row,
                                              peer_rank[p] - (peer_rank[p] > comm->me), far_off[2 * p + size_t(reverse)] * row,
                                              (in[p + 1] - in[p]) * row) == 0;
    ok = ok && turbomace_lammps_peer_copy(state, nullptr, 0, 0, 0) == 0;
    if (!ok) error->one(FLERR, "pair_style turbomace: {}", turbomace_lammps_peer_error());
    tell(in, out);
    return;
  }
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
// over all ranks. The engine passes host memory, or device memory when the exchange is GPU-aware.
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

namespace {

// The NUMA node of the CPUs this rank may run on (Linux: the nodeK entry of each CPU in its affinity mask), or -1
// when they span several nodes or it cannot be told (another OS, an unbound rank on a multi-node machine)
int rank_numa_node()
{
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) return -1;
  int node = -1;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (!CPU_ISSET(c, &set)) continue;
    const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c);
    DIR *d = opendir(dir.c_str());
    if (!d) return -1;
    int found = -1;
    while (const dirent *e = readdir(d))
      if (std::strncmp(e->d_name, "node", 4) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') {
        found = std::atoi(e->d_name + 4);
        break;
      }
    closedir(d);
    if (found < 0 || (node >= 0 && found != node)) return -1;
    node = found;
  }
  return node;
#else
  return -1;
#endif
}

int64_t bytes_total(int count, const size_t *n)
{
  int64_t t = 0;
  for (int k = 0; k < count; ++k) t += int64_t(n[k]);
  return t;
}

}  // namespace

// One copy of the spline tables per NUMA node, after the first compute has built them. The tables depend on the model,
// the precision and the elements present, not on the atoms, so the ranks of a node build the same rows (checked:
// identical bytes on every rank of 18x8 runs); each rank's private copy then competes for the same last-level cache
// (MACE-MPA-0: 330 MB in fp32 per rank). The ranks of a node (MPI_COMM_TYPE_SHARED), split by the NUMA node they are
// bound to (ranks bound to no single node form one group per machine), allocate an MPI shared-memory window; the
// group's first rank copies its rows in (first touch: on its NUMA node) and every rank of the group hands the window
// to its engine, which takes it only where it holds the same bytes (else it keeps its own rows: results never change)
// and frees its own copy. A group whose ranks report different layouts shares nothing; ranks with no atoms take no
// part. TM_SHARE_TABLES=0: off.
void PairTurboMACE::share_tables()
{
  tables_tried = true;
  if (!turbomace_lammps_table_buffers || !turbomace_lammps_adopt_tables || comm->nprocs == 1) return;
  const char *env = std::getenv("TM_SHARE_TABLES");
  if (env && std::strcmp(env, "0") == 0) return;  // the same on every rank (one job environment)
  constexpr int kCap = 64;
  const void *own[kCap];
  size_t n[kCap];
  int count = turbomace_lammps_table_buffers(state, own, n, kCap);
  if (count > kCap) count = -1;

  MPI_Comm node;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, comm->me, MPI_INFO_NULL, &node);
  // a rank with no atoms, local or ghost (in a slab's vacuum), holds no tables for the elements of the others: it
  // joins no group, so the other ranks of its group still share (with it in the group, nobody shared; job 6001305)
  const bool joins = count > 0 && atom->nlocal + atom->nghost > 0;
  MPI_Comm_split(node, joins ? rank_numa_node() + 1 : MPI_UNDEFINED, comm->me, &table_comm);
  MPI_Comm_free(&node);
  int gsize = 0, grank = 0;
  if (table_comm != MPI_COMM_NULL) {
    MPI_Comm_size(table_comm, &gsize);
    MPI_Comm_rank(table_comm, &grank);
  }

  // the group's layout (its first rank's): every rank must hold tables with the same count and sizes
  std::vector<uint64_t> lay(size_t(kCap) + 1, 0);
  if (grank == 0) {
    lay[0] = count > 0 ? uint64_t(count) : 0;
    for (int k = 0; k < count; ++k) lay[size_t(k) + 1] = n[k];
  }
  int all = 0;
  if (table_comm != MPI_COMM_NULL) {
    MPI_Bcast(lay.data(), kCap + 1, MPI_UINT64_T, 0, table_comm);
    int same = count > 0 && uint64_t(count) == lay[0] ? 1 : 0;
    for (int k = 0; same && k < count; ++k) same = lay[size_t(k) + 1] == n[k];
    MPI_Allreduce(&same, &all, 1, MPI_INT, MPI_MIN, table_comm);
  }
  int64_t taken = 0, bytes = 0;
  if (all && gsize > 1) {
    // segments 4096-byte aligned (the engine's rows need 64)
    std::vector<size_t> off(static_cast<size_t>(count));
    size_t total = 0;
    for (int k = 0; k < count; ++k) {
      off[size_t(k)] = total;
      total += (n[k] + 4095) / 4096 * 4096;
    }
    void *own_base = nullptr;
    MPI_Win_allocate_shared(MPI_Aint(grank == 0 ? total : 0), 1, MPI_INFO_NULL, table_comm, &own_base, &table_win);
    MPI_Aint qsize = 0;
    int qdisp = 1;
    unsigned char *base = nullptr;
    MPI_Win_shared_query(table_win, 0, &qsize, &qdisp, &base);
    MPI_Win_lock_all(MPI_MODE_NOCHECK, table_win);
    if (grank == 0)
      for (int k = 0; k < count; ++k) std::memcpy(base + off[size_t(k)], own[k], n[k]);
    MPI_Win_sync(table_win);
    MPI_Barrier(table_comm);
    MPI_Win_sync(table_win);
    MPI_Win_unlock_all(table_win);
    std::vector<const void *> p(static_cast<size_t>(count));
    for (int k = 0; k < count; ++k) p[size_t(k)] = base + off[size_t(k)];
    taken = turbomace_lammps_adopt_tables(state, p.data(), n, count);
    if (taken < 0) taken = 0;
    for (int k = 0; k < count && taken == count; ++k) bytes += int64_t(n[k]);
  }
  // report: the ranks whose engine reads a shared copy, the copies and the memory saved (private rows freed less
  // the copies)
  const int64_t window = grank == 0 && all && gsize > 1 ? bytes_total(count, n) : 0;
  int64_t mine[3] = {taken == count && count > 0 ? 1 : 0, window ? 1 : 0, bytes - window}, sum[3];
  MPI_Allreduce(mine, sum, 3, MPI_INT64_T, MPI_SUM, world);
  if (comm->me == 0 && sum[0] > 0)
    utils::logmesg(lmp, "TurboMACE: spline tables shared: {} of {} ranks read one copy per NUMA node ({} copies), "
                        "{:.0f} MB less memory\n",
                   sum[0], comm->nprocs, sum[1], double(sum[2]) / 1e6);
}

void PairTurboMACE::free_shared_tables()
{
  if (table_win != MPI_WIN_NULL) MPI_Win_free(&table_win);
  if (table_comm != MPI_COMM_NULL) MPI_Comm_free(&table_comm);
}

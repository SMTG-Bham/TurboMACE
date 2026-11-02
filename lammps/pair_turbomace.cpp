/* LAMMPS pair style for TurboMACE (#40); see pair_turbomace.h. */
#include <Python.h>

#include "pair_turbomace.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include "turbomace/lammps_api.h"

#include <mpi.h>

#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

using namespace LAMMPS_NS;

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

// Python error text (the GIL is held)
std::string py_error()
{
  PyObject *type = nullptr, *value = nullptr, *tb = nullptr;
  PyErr_Fetch(&type, &value, &tb);
  std::string msg = "unknown Python error";
  if (value) {
    PyObject *s = PyObject_Str(value);
    if (s) {
      const char *c = PyUnicode_AsUTF8(s);
      if (c) msg = c;
      Py_DECREF(s);
    }
  }
  Py_XDECREF(type);
  Py_XDECREF(value);
  Py_XDECREF(tb);
  return msg;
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
  if (py_model && Py_IsInitialized()) {
    PyGILState_STATE g = PyGILState_Ensure();
    Py_DECREF(static_cast<PyObject *>(py_model));
    PyGILState_Release(g);
  }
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
  if (narg < 1) error->all(FLERR, "Illegal pair_style turbomace command: pair_style turbomace model.tmace [precision fp32|fp64] [chunk N]");
  model_path = arg[0];
  for (int i = 1; i < narg; i += 2) {
    if (i + 1 >= narg) error->all(FLERR, "pair_style turbomace: missing value for {}", arg[i]);
    if (std::strcmp(arg[i], "precision") == 0) {
      precision = arg[i + 1];
      if (precision != "fp32" && precision != "fp64") error->all(FLERR, "pair_style turbomace: precision must be fp32 or fp64");
    } else if (std::strcmp(arg[i], "chunk") == 0) {
      chunk = utils::inumeric(FLERR, arg[i + 1], false, lmp);
      if (chunk < 1) error->all(FLERR, "pair_style turbomace: chunk must be positive");
    } else {
      error->all(FLERR, "pair_style turbomace: unknown keyword {}", arg[i]);
    }
  }
  load_model();
}

// Load the model with Python on this rank's GPU (local rank modulo the visible GPUs) and fetch the C table.
void PairTurboMACE::load_model()
{
  const bool own_python = !Py_IsInitialized();
  if (own_python) Py_InitializeEx(0);
  PyGILState_STATE g = PyGILState_Ensure();
  MPI_Comm local;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, comm->me, MPI_INFO_NULL, &local);
  int local_rank = 0;
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_free(&local);

  PyObject *globals = PyDict_New();
  PyDict_SetItemString(globals, "__builtins__", PyEval_GetBuiltins());
  PyObject *path = PyUnicode_FromString(model_path.c_str());
  PyObject *prec = PyUnicode_FromString(precision.c_str());
  PyObject *lr = PyLong_FromLong(local_rank);
  PyDict_SetItemString(globals, "path", path);
  PyDict_SetItemString(globals, "precision", prec);
  PyDict_SetItemString(globals, "local_rank", lr);
  Py_DECREF(path);
  Py_DECREF(prec);
  Py_DECREF(lr);
  const char *code =
      "import os, site\n"
      "for d in os.environ.get('TM_PYTHON_SITE', '').split(os.pathsep):\n"  // venvs (their .pth files too)
      "    if d: site.addsitedir(d)\n"
      "import torch, turbomace, turbomace._core as _c\n"
      "ngpu = torch.cuda.device_count()\n"
      "if ngpu == 0: raise RuntimeError('pair_style turbomace needs a CUDA device')\n"
      "dev = int(os.environ.get('TM_LAMMPS_DEVICE', local_rank % ngpu))\n"
      "model = turbomace.load(path, device=f'cuda:{dev}', precision=precision)\n"
      "handle, kind = _c.engine_handle(model.engine)\n"
      "api = _c.lammps_api()\n"
      "r_max = float(model.r_max)\n"
      "zs = [int(z) for z in model.atomic_numbers]\n";
  PyObject *res = PyRun_String(code, Py_file_input, globals, globals);
  if (!res) {
    std::string msg = py_error();
    Py_DECREF(globals);
    PyGILState_Release(g);
    error->one(FLERR, "pair_style turbomace: loading {} failed: {}", model_path, msg);
  }
  Py_DECREF(res);
  PyObject *model = PyDict_GetItemString(globals, "model");
  Py_INCREF(model);
  py_model = model;
  void *engine = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(PyDict_GetItemString(globals, "handle")));
  const int kind = int(PyLong_AsLong(PyDict_GetItemString(globals, "kind")));
  device = int(PyLong_AsLong(PyDict_GetItemString(globals, "dev")));
  api = static_cast<const tm_lammps_api *>(PyCapsule_GetPointer(PyDict_GetItemString(globals, "api"), "turbomace.lammps_api"));
  r_max = PyFloat_AsDouble(PyDict_GetItemString(globals, "r_max"));
  PyObject *zs = PyDict_GetItemString(globals, "zs");
  model_z.clear();
  for (Py_ssize_t k = 0; k < PyList_Size(zs); ++k) model_z.push_back(int(PyLong_AsLong(PyList_GetItem(zs, k))));
  Py_DECREF(globals);
  PyGILState_Release(g);
  // The main thread keeps the GIL (LAMMPS finalizes the interpreter from it at exit); no Python runs per step.
  (void) own_python;
  if (!api || api->version != TM_LAMMPS_API_VERSION)
    error->one(FLERR, "pair_style turbomace: turbomace._core has C table version {}, this plugin needs {}",
               api ? api->version : -1, TM_LAMMPS_API_VERSION);
  char err[512] = {0};
  state = api->create(engine, kind, device, err, sizeof(err));
  if (!state) error->one(FLERR, "pair_style turbomace: {}", err);
  if (comm->me == 0)
    utils::logmesg(lmp, "TurboMACE: {} ({}), cutoff {} A, {} elements, CUDA device {} on rank 0\n", model_path,
                   precision, r_max, model_z.size(), device);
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
  for (int t = 1; t <= n; ++t) {
    const int z = atomic_number(arg[1 + t]);
    if (z < 0) error->all(FLERR, "pair_coeff: unknown element {}", arg[1 + t]);
    int sp = -1;
    for (size_t k = 0; k < model_z.size(); ++k)
      if (model_z[k] == z) sp = int(k);
    if (sp < 0) error->all(FLERR, "pair_coeff: element {} is not in the TurboMACE model", arg[1 + t]);
    z_of_type[t] = z;
    species_of_type[t] = sp;
  }
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 1;
}

void PairTurboMACE::init_style()
{
  if (force->newton_pair == 0) error->all(FLERR, "pair_style turbomace requires newton pair on");
  if (atom->tag_enable == 0) error->all(FLERR, "pair_style turbomace requires atom IDs");
  neighbor->add_request(this, NeighConst::REQ_FULL);
  // per-layer feature messages: up to `chunk` doubles per atom (Comm sizes its buffers from these)
  comm_forward = comm_reverse = int(std::min<int64_t>(chunk, std::max<int64_t>(api->halo_width(state), 1)));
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
  // in the graph (zero beyond the cutoff), so positions alone change between rebuilds
  if (neighbor->ago == 0 || N != last_rows) {
    species.resize(size_t(N));
    for (int64_t i = 0; i < N; ++i) species[size_t(i)] = species_of_type[type[i]];
    sender.clear();
    receiver.clear();
    const int inum = list->inum;
    const int *ilist = list->ilist, *numneigh = list->numneigh;
    int **firstneigh = list->firstneigh;
    for (int ii = 0; ii < inum; ++ii) {
      const int i = ilist[ii];
      for (int jj = 0; jj < numneigh[i]; ++jj) {
        sender.push_back(firstneigh[i][jj] & NEIGHMASK);
        receiver.push_back(i);
      }
    }
    build_halo();
    ++version;
    last_rows = N;
  }
  node_e.resize(size_t(std::max(nlocal, 1)));
  frc.resize(size_t(N) * 3);
  char err[1024] = {0};
  double vir[9] = {0};
  tm_halo_spec halo{int64_t(peer_rank.size()), peer_rank.data(), send_off.data(), send_rows.data(),
                    recv_off.data(), recv_rows.data()};
  const int rc = api->compute(state, nlocal, nghost, int64_t(sender.size()), pos.data(), species.data(),
                              sender.data(), receiver.data(), &halo, version,
                              int(std::min<int64_t>(chunk, std::max<int64_t>(api->halo_width(state), 1))),
                              &exchange_trampoline, this,
                              node_e.data(), frc.data(), vflag_global ? vir : nullptr, err, sizeof(err));
  if (rc) error->one(FLERR, "pair_style turbomace: {}", err);

  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k) f[i][k] += frc[size_t(3 * i + k)];  // ghosts too: newton pair sums them back
  if (eflag_global)
    for (int i = 0; i < nlocal; ++i) eng_vdwl += node_e[size_t(i)];
  if (eflag_atom)
    for (int i = 0; i < nlocal; ++i) eatom[i] += node_e[size_t(i)];
  if (vflag_atom) error->all(FLERR, "pair_style turbomace does not compute per-atom virials");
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

int PairTurboMACE::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  for (int i = 0; i < n; ++i) std::memcpy(buf + int64_t(i) * width, feat.data() + int64_t(list[i]) * width, size_t(width) * sizeof(double));
  return int(n * width);
}

void PairTurboMACE::unpack_forward_comm(int n, int first, double *buf)
{
  std::memcpy(feat.data() + int64_t(first) * width, buf, size_t(int64_t(n) * width) * sizeof(double));
}

int PairTurboMACE::pack_reverse_comm(int n, int first, double *buf)
{
  std::memcpy(buf, feat.data() + int64_t(first) * width, size_t(int64_t(n) * width) * sizeof(double));
  return int(n * width);
}

void PairTurboMACE::unpack_reverse_comm(int n, int *list, double *buf)
{
  for (int i = 0; i < n; ++i) {
    double *row = feat.data() + int64_t(list[i]) * width;
    const double *in = buf + int64_t(i) * width;
    for (int64_t k = 0; k < width; ++k) row[k] += in[k];
  }
}

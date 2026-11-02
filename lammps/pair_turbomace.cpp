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
#include <numeric>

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
    find_border();
    ++version;
    last_rows = N;
  }
  node_e.resize(size_t(std::max(nlocal, 1)));
  frc.resize(size_t(N) * 3);
  char err[1024] = {0};
  double vir[9] = {0};
  const int rc = api->compute(state, nlocal, nghost, int64_t(sender.size()), pos.data(), species.data(),
                              sender.data(), receiver.data(), int64_t(border.size()), border.data(),
                              comm->nprocs == 1 && !ghost_src.empty() ? ghost_src.data() : nullptr, version,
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

// The owned rows LAMMPS sends to other ranks or periodic images: one forward communication of one column
// whose pack records the owned atoms it is asked for (ghost rows in a list are forwarded copies).
void PairTurboMACE::find_border()
{
  const int nlocal = atom->nlocal, nghost = atom->nghost;
  feat.resize(size_t(int64_t(nlocal) + nghost));
  width = 1;
  comm_forward = 1;
  border.clear();
  ghost_src.clear();
  if (comm->nprocs == 1) {  // every ghost is a periodic image of an owned atom: carry the owner row to it
    for (int i = 0; i < nlocal; ++i) feat[size_t(i)] = double(i);
    discovering = 2;
    comm->forward_comm(this);
    discovering = 0;
    ghost_src.resize(size_t(nghost));
    for (int k = 0; k < nghost; ++k) ghost_src[size_t(k)] = int32_t(feat[size_t(nlocal + k)]);
    return;
  }
  is_border.assign(size_t(nlocal), 0);
  discovering = 1;
  comm->forward_comm(this);
  discovering = 0;
  for (int i = 0; i < nlocal; ++i)
    if (is_border[size_t(i)]) border.push_back(i);
}

// One column chunk of a layer input (forward: border rows -> ghost rows) or of the ghost rows' gradients
// (reverse: ghost rows -> their owners, summed), through LAMMPS communication. Only border and ghost rows of
// `feat` are touched.
void PairTurboMACE::exchange(int reverse, int64_t w, int elem_size, const void *send, void *recv)
{
  const int nlocal = atom->nlocal, nghost = atom->nghost;
  const int64_t N = int64_t(nlocal) + nghost, nb = int64_t(border.size());
  width = w;
  if (int64_t(feat.size()) < N * w) feat.resize(size_t(N * w));
  auto load_row = [&](int64_t row, int64_t k) {  // send row k into feat row `row`
    double *dst = feat.data() + row * w;
    if (elem_size == 8)
      std::memcpy(dst, static_cast<const double *>(send) + k * w, size_t(w) * sizeof(double));
    else
      for (int64_t c = 0; c < w; ++c) dst[c] = static_cast<const float *>(send)[k * w + c];
  };
  auto store_row = [&](int64_t row, int64_t k) {  // feat row `row` into recv row k
    const double *src = feat.data() + row * w;
    if (elem_size == 8)
      std::memcpy(static_cast<double *>(recv) + k * w, src, size_t(w) * sizeof(double));
    else
      for (int64_t c = 0; c < w; ++c) static_cast<float *>(recv)[k * w + c] = float(src[c]);
  };
  comm_forward = comm_reverse = int(w);
  if (!reverse) {
    for (int64_t k = 0; k < nb; ++k) load_row(border[size_t(k)], k);
    comm->forward_comm(this);
    for (int64_t k = 0; k < nghost; ++k) store_row(nlocal + k, k);
  } else {
    for (int64_t k = 0; k < nghost; ++k) load_row(nlocal + k, k);
    for (int64_t k = 0; k < nb; ++k) std::memset(feat.data() + int64_t(border[size_t(k)]) * w, 0, size_t(w) * sizeof(double));
    comm->reverse_comm(this);
    for (int64_t k = 0; k < nb; ++k) store_row(border[size_t(k)], k);
  }
}

int PairTurboMACE::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  if (discovering == 2) {
    for (int i = 0; i < n; ++i) buf[i] = feat[size_t(list[i])];
    return n;
  }
  if (discovering) {
    const int nlocal = atom->nlocal;
    for (int i = 0; i < n; ++i) {
      if (list[i] < nlocal) is_border[size_t(list[i])] = 1;
      buf[i] = 0.0;
    }
    return n;
  }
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

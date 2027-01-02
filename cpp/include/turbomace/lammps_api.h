/* C interface between the TurboMACE engines and the LAMMPS pair styles.
 *
 * libturbomace_lammps.so (.dylib on macOS) exports turbomace_lammps_api(), a table of plain C functions. The pair
 * style loads a .tmace file through it (native reader, no Python) onto a CUDA device, the Metal GPU (macOS, one
 * MPI rank) or the CPU and evaluates a rank's atoms each step.
 *
 * One evaluation covers a rank's owned atoms (rows 0 .. nlocal-1) and ghosts (rows nlocal .. nlocal+nghost-1,
 * LAMMPS order). Edges run sender -> receiver with owned receivers only, positions are explicit (ghosts carry
 * the periodic images), so no shifts.
 *
 * The halo (tm_halo_spec) lists engine peers. Peer p sends the owned rows send_rows[send_off[p] ..
 * send_off[p+1]) and receives the ghost rows recv_rows[recv_off[p] .. recv_off[p+1]); a row appears at most
 * once per peer. Peers with peer_rank -1 come first: their ghosts are periodic images of this rank's own rows
 * (same number of send and receive rows, in matching order) and are copied on the device. The other peers
 * exchange with MPI rank peer_rank through `exchange`: before every interaction layer after the first,
 * reverse = 0, `send` holds the remote peers' send rows (in send_off order from the first remote peer) and
 * `recv` receives their ghost rows (recv_off order); after that layer's backward, reverse = 1, `send` holds the
 * ghost rows' gradients (recv_off order) and `recv` receives the gradients for the send rows (send_off order),
 * which the engine adds. Rows are [rows][width] of the engine's element type (elem_size 8: double, 4: float);
 * width is at most chunk_width (wide layers go in column chunks). `send` and `recv` are host memory (pinned on
 * CUDA), or device memory with TM_DEVICE_EXCHANGE (for a GPU-aware MPI).
 */
#ifndef TURBOMACE_LAMMPS_API_H
#define TURBOMACE_LAMMPS_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TM_LAMMPS_API_VERSION 13

/* compute() flags */
#define TM_DEVICE_INPUTS 1   /* x, species, sender, receiver are device pointers (else host) */
#define TM_DEVICE_OUTPUTS 2  /* node_energy and forces are device pointers (else host) */
#define TM_DEVICE_EXCHANGE 4 /* exchange() gets device buffers (GPU-aware MPI) instead of pinned host ones */
#define TM_PEER_EXCHANGE 8   /* so does it here, but not the all-reduce (turbomace_lammps_peer_copy) */

/* load() device for the Metal GPU (v6). The Metal engine computes in float32 (fp32 only; geometry, energy sums,
   forces and the virial are float64 on the host) and has no halo exchange: it runs one MPI rank, whose ghosts are
   all periodic images of its own atoms (halo peers with peer_rank -1 only). It folds each ghost onto its owner
   (the bond keeps its vector as a shift) and returns zero forces on the ghost rows. */
#define TM_LOAD_METAL (-2)

typedef void (*tm_exchange_fn)(void* user, int reverse, int64_t width, int elem_size, const void* send, void* recv);

/* Sums n float64 values in place over the MPI ranks (v8, polar models): buf is host memory, or device memory
   (on_device 1) with TM_DEVICE_EXCHANGE. */
typedef void (*tm_allreduce_fn)(void* user, double* buf, int64_t n, int on_device);

typedef struct tm_halo_spec {
  int64_t n_peers;
  const int32_t* peer_rank; /* [n_peers]: MPI rank, or -1 for images of this rank's own rows (first) */
  const int64_t* send_off;  /* [n_peers + 1] */
  const int32_t* send_rows; /* owned rows */
  const int64_t* recv_off;  /* [n_peers + 1] */
  const int32_t* recv_rows; /* ghost rows */
} tm_halo_spec;

typedef struct tm_model_info {
  double r_max;                /* cutoff (Angstrom) */
  int n_elements;              /* model species */
  const int* atomic_numbers;   /* [n_elements], species order (valid while the state lives) */
  int64_t halo_width;          /* floats per row of the widest exchanged layer input */
  int node_inputs;             /* the model needs per-atom input features (not supported by the pair styles) */
  int on_cpu;                  /* loaded on the CPU: compute takes host arrays only (flags 0) */
  int on_metal;                /* loaded on the Metal GPU (v6): host arrays only (flags 0), one MPI rank */
  int long_range;              /* a polar (long-range electrostatic) model (v8): needs set_polar */
  int field_model;             /* a MACEField model (v11): takes the external field through set_field; CPU only */
  int les;                     /* a MACELES model (v13): long_range is set too, and set_polar takes its box (cell,
                                  pbc); charge, spin and field are not inputs of the model and must be 0, 1, 0 */
} tm_model_info;

typedef struct tm_lammps_api {
  int version; /* TM_LAMMPS_API_VERSION */
  /* Read a .tmace file and build its engine on CUDA device `device`, on the Metal GPU when device is
     TM_LOAD_METAL (fp32 only), or on the CPU for any other device < 0 (OpenMP threads: OMP_NUM_THREADS); fp32:
     float32 features, else float64. spline_tol <= 0 and spline_budget <= 0 take the defaults of turbomace.load
     (1e-7, CPU 4 GiB, CUDA 1/16 of device memory in [512 MiB, 4 GiB], Metal 512 MiB for cubic then
     1/16 of unified memory in [512 MiB, 4 GiB] for quintic). Positive budgets apply to both table types.
     Returns a state, or NULL with a message in err. */
  void* (*load)(const char* path, int fp32, int device, double spline_tol, int64_t spline_budget, char* err,
                int errlen);
  void (*destroy)(void* state);
  void (*info)(void* state, tm_model_info* out);
  /* Energy per owned atom (node_energy[nlocal]), forces on every row (forces[(nlocal+nghost)*3], written, not
     added; ghosts included: the caller sums them back to their owners) and, when virial is not NULL, this
     rank's edges' dE/dstrain (virial[9], host, row-major: the sum over edges of vec (x) dE/dvec, symmetrised;
     the global value is the sum over ranks). When atom_virial is not NULL (v7; host memory, CPU and CUDA
     engines), each row's share of it: atom_virial[(nlocal+nghost)*6], xx yy zz xy xz yz, each edge's symmetrised
     vec (x) dE/dvec split half to its sender and half to its receiver, ghosts included (the caller sums them back
     to their owners); the rows' sum is `virial`. graph_version: change it whenever the edges, the halo or the
     species change (the engine rebuilds its graph only then; positions may change on every call). The halo
     arrays are host memory. Returns 0, or nonzero with a message in err. */
  int (*compute)(void* state, int flags, int64_t nlocal, int64_t nghost, int64_t n_edges, const double* x,
                 const int32_t* species, const int32_t* sender, const int32_t* receiver,
                 const tm_halo_spec* halo, int64_t graph_version, int64_t chunk_width, tm_exchange_fn exchange,
                 void* user, double* node_energy, double* forces, double* virial, double* atom_virial, char* err,
                 int errlen);
  /* CUDA devices visible to this process (0 without CUDA or without a device) */
  int (*cuda_devices)(void);
  /* Set an engine option before the first compute (v5). "conv_ghbuf": -1 automatic (default; TM_CONV_GHBUF sets
     the initial value), 0 off, 1 on: the conv sender pass from per-edge dE/dH rows (CUDA; 2 KiB per edge
     in fp32 on MACE-OMAT-0 medium, 15% faster per call at 40,000 atoms); the CPU engines accept it and ignore it.
     "mixed": 0 or 1, mixed precision (turbomace.load's precision="mixed") on a CUDA engine loaded with fp32; any
     other engine refuses 1. (A library without it reports an unknown option.)
     Returns 0, or nonzero with a message in err (unknown name or value). */
  int (*set_option)(void* state, const char* name, int64_t value, char* err, int errlen);
  /* Metal devices visible to this process (v6; 0 without the Metal backend, which is built on macOS only) */
  int (*metal_devices)(void);
  /* Polar (long-range electrostatic) models (v8, v9: field and partial pbc): the structure's inputs for the next
     compute calls. cell[9]: the box's row vectors (Angstrom); pbc[3]: which axes are periodic (nonzero). Boxes open
     in some direction (open and slab boxes) run on one MPI rank (the pair style refuses more); total charge (e) and
     spin multiplicity of the whole structure; field[3]: the external electric field (V/Angstrom), as compute takes
     it. The CUDA engine all-reduces the long-range ops' per-structure partial sums over the ranks (allreduce;
     first: this rank counts the per-k-vector strain terms, exactly one rank, e.g. rank 0). The CPU and Metal
     engines (v9) run polar models on one rank only, with the ghosts folded onto their owners (no per-atom virials).
     Call it before every compute whose box changed. Returns 0, or nonzero with a message in err. */
  int (*set_polar)(void* state, const double* cell, const int* pbc, double total_charge, double total_spin,
                   const double* field, tm_allreduce_fn allreduce, void* user, int first, char* err, int errlen);
  /* v10: load one named head, or the file's default for NULL or "". The original load slot retains its ABI. */
  void* (*load_head)(const char* path, const char* head, int fp32, int device, double spline_tol,
                     int64_t spline_budget, char* err, int errlen);
  /* MACEField models (v11; field_model in info): the uniform external electric field (V/Angstrom, 3 values) of the
     next compute calls; zero until it is set. The model is node-local (no long-range sums), so any number of ranks
     runs it with the ordinary halo. Returns 0, or nonzero with a message in err. */
  int (*set_field)(void* state, const double* field, char* err, int errlen);
  /* FourierD3 (v12): the opt-in reciprocal-space D3(BJ) of a whole fully periodic structure, independent of the
     model. fd3_create makes a context for the atomic numbers of the n atoms (in the order compute will pass them):
     real_params [7] = s6, s8, a1, a2 (atomic units, a2 in bohr), cn_cutoff (Angstrom), mesh_spacing (Angstrom, 0:
     none), rank_tol; int_params [5] = mesh0, mesh1, mesh2 (all 0: from the spacing or by atom count), order,
     max_rank; device: a CUDA device index, or < 0 for the host (OpenMP). Returns NULL with a message in err (also
     when the library was built without dispersion). fd3_compute: host arrays x[n*3] and cell[9] (rows are the box
     vectors, Angstrom); writes energy[1] (eV), forces[n*3] (eV/Angstrom), virial[9] (dE/dstrain, eV, symmetrised)
     and node_energy[n] (eV; may be NULL). Returns 0, or nonzero with a message in err. A context keeps the default
     mesh of the first cell it computes, so that the energy has no jumps as the box changes: make one per run. */
  void* (*fd3_create)(const int32_t* numbers, int64_t n, const double* real_params, const int32_t* int_params,
                      int device, char* err, int errlen);
  void (*fd3_destroy)(void* fd3);
  int (*fd3_compute)(void* fd3, const double* x, const double* cell, double* energy, double* forces, double* virial,
                     double* node_energy, char* err, int errlen);
} tm_lammps_api;

const tm_lammps_api* turbomace_lammps_api(void);

/* Optional extension outside the original table. Look up this symbol weakly
   for compatibility with older libraries. NULL means no HIP build. A state
   returned by load_head uses the regular info, compute, set_option and
   destroy functions in the same library. Use an explicit HIP ordinal.
   Short-range only. Device flags refer to HIP memory. Exchange is always
   host staged, atom_virial must be NULL and the cell images must be present
   in x as ghost rows. An unchanged nonnegative version promises unchanged
   topology, species, row ownership and halo maps. Set the optional
   "mpi_rank" option for per-rank TM_LAMMPS_PROFILE diagnostics. */
#define TM_LAMMPS_HIP_API_VERSION 1
typedef struct tm_lammps_hip_api {
  int version;
  int (*devices)(void);
  void* (*load_head)(const char* path, const char* head, int fp32, int device, double tol, int64_t budget,
                     char* err, int errlen);
} tm_lammps_hip_api;

const tm_lammps_hip_api* turbomace_lammps_hip_api(void);

/* The build of the CPU engines this library runs (outside the table, so its version is unchanged): "x86-64-v4",
   "x86-64-v3" (ISA variants beside the library, chosen at the first CPU load; TM_ISA=base|v3|v4 forces one),
   "x86-64 portable", "-march=<flag>" (a TURBOMACE_LAMMPS_MARCH build) or the target's name. The pair styles
   declare it weak, so they also run with a library from before it. */
const char* turbomace_lammps_cpu_isa(void);

/* The version and commit this library was built from, for the start-up lines of the pair styles (outside the table
   and declared weak there, like turbomace_lammps_cpu_isa): "0.1.1 (commit a87ada76)", "0.1.1 (commit a87ada76,
   modified)" when tracked files had uncommitted changes at the configure, or "0.1.1 (commit unknown)" for a build
   without git (an sdist). */
const char* turbomace_lammps_build(void);

/* Stage timing for the LAMMPS compute turbomace/timing, outside the table too (the pair styles declare them
   weak). turbomace_lammps_set_timing turns a state's time record on (1) or off (0) and clears it; off is the default,
   and then compute() times nothing and the engines synchronise nothing extra. While on, the engines mark the end of
   the graph and of the forward pass (CUDA: after a stream synchronisation; no CUDA-graph replay) and the halo
   callbacks time the exchange (CUDA: after a device synchronisation). turbomace_lammps_read_timing writes up to n
   values, the sums since the last read in ms (TM_TIMING_* order; the last is the number of compute calls), clears the
   record and returns the number written. Forward and backward exclude the halo exchange they wait for; an engine
   without phase marks (Metal) reports its whole pass as forward. Both return -1 for a NULL state. */
enum {
  TM_TIMING_GRAPH = 0, /* the graph and halo setup, and the engine's graph */
  TM_TIMING_H2D,       /* copies into the engine (CUDA: positions to the device) */
  TM_TIMING_FORWARD,   /* the forward pass (energies) */
  TM_TIMING_BACKWARD,  /* the backward pass (forces, virial) */
  TM_TIMING_D2H,       /* copies out of the engine (CUDA: energies, forces and virials from the device) */
  TM_TIMING_COMM_FWD,  /* the halo exchange of layer inputs */
  TM_TIMING_COMM_REV,  /* the halo exchange of their gradients */
  TM_TIMING_CALLS,
  TM_TIMING_NVALUES
};
int turbomace_lammps_set_timing(void* state, int on);
int turbomace_lammps_read_timing(void* state, double* out, int n);

/* One copy of the CPU engines' spline tables for several ranks, outside the table too (the pair styles declare them
   weak). After the first compute() has built the tables, turbomace_lammps_table_buffers writes up to cap pointers to
   the state's read-only table rows and their sizes in bytes, and returns how many there are (-1: not a CPU engine).
   turbomace_lammps_adopt_tables hands the state copies of them, in the same order, in memory the caller keeps alive
   until the state is destroyed (pair turbomace: an MPI shared-memory window per NUMA node). Each copy is compared
   byte for byte with the state's own rows and taken only if equal, which frees the state's own, so results are
   unchanged; returns the number taken. A state that must rebuild its tables later (a new element) copies the rows
   back first and builds privately. */
int turbomace_lammps_table_buffers(void* state, const void** p, size_t* n, int cap);
int turbomace_lammps_adopt_tables(void* state, const void* const* p, const size_t* n, int count);

/* This step's box, its rows a, b, c, outside the table too (the pair styles declare it weak). With it the CUDA
   engines fold the ghosts onto their owners when all of them are images of the rank's own atoms (halo peers with
   peer_rank -1 only, as on one rank): they then run the periodic structure of the owned atoms without a halo. The
   results are the same up to rounding, but the ghost rows get zero forces and per-atom virials, their owners the
   sums. Call it before every compute(), since the shifts follow the box; NULL forgets the box, and every ghost
   stays a row, as with a library or pair style from before it. TM_LAMMPS_FOLD=0 also keeps the rows. Returns -1 for a
   NULL state. */
int turbomace_lammps_set_box(void* state, const double* cell);

/* The engine's own neighbour search, outside the table too (the pair styles declare it weak): 1 when this state finds
   the neighbours of its graphs itself from now on, 0 when it needs the caller's edges, -1 for a NULL state. After 1,
   compute() takes n_edges -1 and null sender and receiver, and a new graph version searches all pairs within `cutoff`
   (the model's plus the skin) among the positions of that call, on the GPU, and keeps only the cell list: every
   tile's edges come from it, so neither the edges nor a neighbour list of LAMMPS take memory and their number is not
   limited to 2^31. Needs turbomace_lammps_set_box; `periodic` are the box's three flags. For CUDA engines and models
   without long-range sums. `atoms` is the number per rank, the same on every rank; 0 or TM_LAMMPS_SEARCH=0: never. */
int turbomace_lammps_search(void* state, double atoms, double cutoff, const int* periodic);

/* The halo from GPU to GPU between the ranks of one machine, without a GPU-aware MPI, outside the table too (the pair
   styles declare them weak; CUDA engines). Each rank exports its send buffer (CUDA IPC), opens those of the others,
   and in a call with TM_PEER_EXCHANGE exchange() copies the rows it needs from there. The ranks tell each other when a
   buffer is packed and when it has been read.
   turbomace_lammps_peer_export: a send buffer of at least `bytes`, as compute() takes for the same halo and chunk, and
   its handle for the other ranks (TM_PEER_HANDLE bytes). Returns 1 if the buffer moves for it, which needs every
   mapping of the old one closed first, else 0. With a null handle it only tells.
   turbomace_lammps_peer_open: maps the n buffers of the handles in place of the earlier ones and reads from each.
   n 0 closes them.
   turbomace_lammps_peer_copy: queues a copy of `bytes` from `offset` in buffer `peer` to the device address dst, or,
   with dst null, waits for the queued ones.
   All return -1 on failure; the text is in turbomace_lammps_peer_error. */
#define TM_PEER_HANDLE 64
int turbomace_lammps_peer_export(void* state, int64_t bytes, void* handle);
int turbomace_lammps_peer_open(void* state, int n, const void* handles);
int turbomace_lammps_peer_copy(void* state, void* dst, int peer, int64_t offset, int64_t bytes);
const char* turbomace_lammps_peer_error(void);

#ifdef __cplusplus
}
#endif

#endif

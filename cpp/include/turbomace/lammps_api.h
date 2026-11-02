/* C interface between the TurboMACE CUDA engine (in turbomace._core) and the LAMMPS pair style (#40).
 *
 * The pair style loads a model with Python once (turbomace.load) and then calls the engine through this
 * table of plain C functions, so no Python runs during MD steps and the plugin does not link the engine.
 * turbomace._core.lammps_api() returns a PyCapsule named "turbomace.lammps_api" holding a pointer to the
 * table; turbomace._core.engine_handle(model.engine) returns (pointer, kind) for create().
 *
 * One evaluation covers a rank's owned atoms (rows 0 .. nlocal-1) and ghosts (rows nlocal .. nlocal+nghost-1,
 * LAMMPS order). Edges run sender -> receiver with owned receivers only, positions are explicit (ghosts carry
 * the periodic images), so no shifts. send_rows lists the owned rows other ranks (or periodic images) need,
 * the border. Before every interaction layer after the first, the engine moves those rows of the layer input
 * to the ghosts through `exchange` (reverse = 0: send = border rows in send_rows order, recv = ghost rows);
 * after that layer's backward it moves the ghost rows' gradients back (reverse = 1: send = ghost rows,
 * recv = border rows, which the engine adds). Rows are [rows][width] of the engine's element type (elem_size
 * 8: double, 4: float); width is at most chunk_width (the engine sends wide layers in column chunks).
 *
 * When every ghost is a periodic image of an owned atom of the same rank (one rank), ghost_src[k] gives the
 * owned row of ghost row nlocal + k and the exchange stays on the device: no exchange callback, no host copy.
 */
#ifndef TURBOMACE_LAMMPS_API_H
#define TURBOMACE_LAMMPS_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TM_LAMMPS_API_VERSION 1

typedef void (*tm_exchange_fn)(void* user, int reverse, int64_t width, int elem_size, const void* send, void* recv);

typedef struct tm_lammps_api {
  int version; /* TM_LAMMPS_API_VERSION */
  /* engine: from engine_handle(); kind 0 = CudaEngine (float64 features), 1 = CudaEngineF32; device: CUDA
     index. Returns a state, or NULL with a message in err. */
  void* (*create)(void* engine, int kind, int device, char* err, int errlen);
  void (*destroy)(void* state);
  /* Energy per owned atom (node_energy[nlocal]), forces on every row (forces[(nlocal+nghost)*3], ghosts
     included: the caller sums them back to their owners) and, when virial is not NULL, this rank's edges'
     dE/dstrain (virial[9], row-major: the sum over edges of vec (x) dE/dvec, symmetrised; the global value
     is the sum over ranks). graph_version: change it whenever the edges, the border
     rows or the species change (the engine rebuilds its graph only then; positions may change on every call). Returns 0,
     or nonzero with a message in err. */
  int (*compute)(void* state, int64_t nlocal, int64_t nghost, int64_t n_edges, const double* x,
                 const int32_t* species, const int32_t* sender, const int32_t* receiver, int64_t n_send,
                 const int32_t* send_rows, const int32_t* ghost_src, int64_t graph_version,
                 int64_t chunk_width, tm_exchange_fn exchange, void* user, double* node_energy, double* forces,
                 double* virial, char* err, int errlen);
  /* floats per row of the widest exchanged layer input */
  int64_t (*halo_width)(void* state);
} tm_lammps_api;

#ifdef __cplusplus
}
#endif

#endif

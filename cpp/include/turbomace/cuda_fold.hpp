#pragma once
// Device fold of a LAMMPS rank's ghosts onto their owners (plain C++ interface; implementation in
// cpp/src/cuda/cuda_fold.cu), for the CUDA engines behind turbomace/lammps_api.h. When every ghost is a periodic
// image of one of the rank's own atoms, the engine can run the periodic structure of the owned atoms: each edge from a
// ghost becomes an edge from its owner with integer image indices, and no halo is needed.
#include <cstdint>

namespace turbomace {

// All pointers are device pointers; stream is a cudaStream_t. x [n_rows][3] holds the positions, owned atoms first
// (n_local), ghosts after them. Ghost row recv_rows[k] is an image of owned row send_rows[k], k < n_ghost_rows.
// cell: the box rows a, b, c (host). On return sender_out[e] is the owner of sender[e] and images[e][3] the indices n
// with x[owner] - x[sender] = n0 a + n1 b + n2 c, the shift of the engines' bond vector x[receiver] - x[sender] + shift.
// sender_out may be sender. owner [n_rows] and ghost_images [n_rows][3] are scratch, flag one int.
// Synchronises the stream and returns 0, or the bits of the first problems found: 1 a row out of range, 2 a sender
// without an owner, 4 a ghost that is not an image of its owner by a lattice vector of the box.
int cuda_fold_images(int64_t n_rows, int64_t n_local, int64_t n_ghost_rows, int64_t n_edges, const double cell[9],
                     uintptr_t x, uintptr_t send_rows, uintptr_t recv_rows, uintptr_t sender, uintptr_t receiver,
                     uintptr_t owner, uintptr_t ghost_images, uintptr_t flag, uintptr_t sender_out, uintptr_t images,
                     uintptr_t stream);

}  // namespace turbomace

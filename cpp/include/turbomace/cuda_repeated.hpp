#pragma once

#include <cstdint>

namespace turbomace {

// Six exact incoming-neighbour refinements on a receiver-sorted CUDA graph. All arrays
// are contiguous on the current device. The caller checks sizes, CSR offsets and IDs.
// pos[N,3] and shift[E,3] are fp64; all other buffers are int32. Scratch and outputs:
// direction[E], nbr[E], slots[cap], temp[N], label[N], fourth[N], status[7].
// status[0] holds rejection flags, status[1..6] count the classes after each round.
// label and fourth hold representative node IDs only on successful full refinement.
void cuda_repeated_classes(int n, int cap, uintptr_t off, uintptr_t sender, uintptr_t pos, uintptr_t shift,
                           uintptr_t species, uintptr_t direction, uintptr_t nbr, uintptr_t slots, uintptr_t temp,
                           uintptr_t label, uintptr_t fourth, uintptr_t status, uintptr_t stream);

}  // namespace turbomace

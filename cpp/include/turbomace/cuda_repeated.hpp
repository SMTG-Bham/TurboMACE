#pragma once

#include <cstdint>

namespace turbomace {

// On success, ticks and images are integer coordinates in units of pitch[3].
void cuda_repeated_lattice(int n, int e, uintptr_t src, uintptr_t dst, uintptr_t pos, uintptr_t shift,
                           uintptr_t ticks, uintptr_t images, uintptr_t pitch, uintptr_t failed, uintptr_t stream);

// Compare two sets of contiguous inputs. Set the device int changed on any bit difference.
void cuda_repeated_changed(int n, int e, uintptr_t pos, uintptr_t sp, uintptr_t sys, uintptr_t src,
                           uintptr_t dst, uintptr_t shift, uintptr_t x0, uintptr_t s0, uintptr_t y0,
                           uintptr_t a0, uintptr_t b0, uintptr_t h0, uintptr_t changed, uintptr_t stream);

// Gather forces and site energies after an optional fixed-order class reduction.
void cuda_repeated_lift(int n, int groups, uintptr_t group, uintptr_t owner, uintptr_t mass,
                        uintptr_t starts, uintptr_t order, uintptr_t scratch, uintptr_t f, uintptr_t energy,
                        uintptr_t forces, uintptr_t site, uintptr_t stream);

// One row per root. dest contains the exclusive prefix sums of root degrees.
void cuda_repeated_compact(int count, uintptr_t off, uintptr_t roots, uintptr_t inverse, uintptr_t dest,
                           uintptr_t dir, uintptr_t nbr, uintptr_t dict, uintptr_t src, uintptr_t dst, uintptr_t shifts,
                           uintptr_t stream);

// Six exact refinements. Validate atom indices before constructing the CSR.
// order, direction and nbr each hold E ints, off holds N+1 and status holds 10.
// temp, label and fourth each hold N ints and slots holds cap >= 16384 ints.
// dict holds three sets of 512 doubles ordered by absolute component magnitude.
void cuda_repeated_classes(int n, int e, int ns, int cap, uintptr_t system, uintptr_t receiver, uintptr_t order,
                           uintptr_t off, uintptr_t sender, uintptr_t pos, uintptr_t shift,
                           uintptr_t species, uintptr_t direction, uintptr_t nbr, uintptr_t slots, uintptr_t temp,
                           uintptr_t label, uintptr_t fourth, uintptr_t dict, uintptr_t status, uintptr_t stream);

}  // namespace turbomace

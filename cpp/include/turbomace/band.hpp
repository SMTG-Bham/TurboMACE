#pragma once
// One step of a nudged elastic band with improved tangents by FIRE or Anderson mixing (turbomace.neb.NEB.run_fire and
// run_anderson), for bands whose images stay in device memory (turbomace/_band.py, TM_NEB_FUSED). All pointers are addresses of contiguous arrays, in device
// memory for band_step_cuda.
#include <cstdint>

namespace turbomace {

constexpr int64_t kBandMaxPairs = 16;  // the longest history of Anderson mixing

struct BandStepArgs {
  int64_t images = 0, atoms = 0;  // S moving images of n atoms each
  int64_t climb = 0;              // the highest one climbs
  double e_first = 0, e_last = 0;  // the energies of the fixed ends
  // the vectors of the Minkowski-reduced cell, zero where it is open, the reciprocal ones as columns, and the length up to
  // which a displacement is its own minimum image (turbomace.neb._image_window)
  double radius = 0;
  double cell[9] = {0}, reciprocal[9] = {0};
  // ASE's FIRE: dt and a of the start, the limits and the factors
  int64_t n_min = 0;
  double dt = 0, a = 0, maxstep = 0, dtmax = 0, finc = 0, fdec = 0, astart = 0, fa = 0;
  // turbomace.neb.Anderson instead, if pairs > 0 (the length m of its history), with its scale and maxstep
  int64_t pairs = 0;
  double scale = 0;
  uintptr_t first = 0, last = 0;       // the fixed ends, double[n, 3]
  uintptr_t springs = 0;               // double[S + 1]
  uintptr_t fixed = 0;                 // bool[S n]: atoms that stay, or 0 (none)
  uintptr_t x = 0, energy = 0, forces = 0;  // the evaluated images: double[S n, 3], double[S], double[S n, 3]
  uintptr_t x_new = 0;                 // written: the images to evaluate next, double[S n, 3]
  uintptr_t v = 0;                     // the velocities, double[S n, 3], updated, or the steps of the mixing
  uintptr_t f = 0;                     // written: the forces of the band, double[S n, 3]
  uintptr_t anchor = 0;                // where the neighbour list was built, double[S n, 3]
  uintptr_t ds = 0, df = 0;            // mixing: changes of x and f in the last steps, double[m, S n, 3]
  uintptr_t x_last = 0, f_last = 0;    // and the last ones, double[S n, 3]
  uintptr_t state = 0;                 // double[12 + m (m + 1)], zero before the first step
  uintptr_t scratch = 0;               // double[S (6 + 3 m)]
  // written, double[3]: the largest force of the band on an atom of `x`, twice the largest distance of x_new from
  // anchor, and a nonzero count for ambiguous minimum images or a tied climbing maximum (the step is then void)
  uintptr_t status = 0;
  uintptr_t ticket = 0;                // uint32[1], zero between launches
};

void band_step_host(const BandStepArgs& a);
void band_step_cuda(const BandStepArgs& a, uintptr_t stream);

}  // namespace turbomace

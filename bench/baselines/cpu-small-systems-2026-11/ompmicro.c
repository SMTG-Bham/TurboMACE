// Cost of an empty parallel region, a barrier inside one region, and a small parallel-for, per thread count.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
static double now(void) { return omp_get_wtime() * 1e6; }
int main(int argc, char **argv) {
  int reps = 20000; volatile double sink = 0; static double a[4096];
  // idle gap emulates Python between calls: 0 = back-to-back regions, else microseconds of main-thread-only work
  int gap = argc > 1 ? atoi(argv[1]) : 0;
  for (int w = 0; w < 200; w++) {
#pragma omp parallel
    sink += 1;
  }
  double t0 = now(), busy = 0;
  for (int r = 0; r < reps; r++) {
#pragma omp parallel
    { sink += 1; }
    if (gap) { double s = now(); while (now() - s < gap) ; busy += gap; }
  }
  double t_par = (now() - t0 - busy) / reps;
  t0 = now();
#pragma omp parallel
  { for (int r = 0; r < reps; r++) {
#pragma omp barrier
    } }
  double t_bar = (now() - t0) / reps;
  t0 = now(); busy = 0;
  for (int r = 0; r < reps; r++) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < 4096; i++) a[i] += 1.0;
    if (gap) { double s = now(); while (now() - s < gap) ; busy += gap; }
  }
  double t_for = (now() - t0 - busy) / reps;
  printf("threads %d gap_us %d empty_region_us %.3f barrier_us %.3f parallel_for_4096_us %.3f\n",
         omp_get_max_threads(), gap, t_par, t_bar, t_for);
  return 0;
}

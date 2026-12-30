#pragma once
#include <cstdint>

// The per-step arithmetic of a CPU MD run: small serial loops over float64 arrays, used where
// turbomace.md.integrators.on_host allows. One PyTorch operation costs a few microseconds whatever its size, and a step
// takes about thirty of them, which is as long as the model itself for a molecule. Each function gives the bits of the
// PyTorch operations it stands for: md_host.cpp is compiled without contraction (-ffp-contract=off), so every product
// and sum rounds on its own.
namespace turbomace::md_host {
// v += (f * inv_mass) * h, (n, 3) rows
void kick(int64_t n, double* v, const double* f, const double* inv_mass, double h);
// x += v * h
void drift(int64_t n, double* x, const double* v, double h);
// v = v * c1 + xi * sigma, sigma per row
void ou(int64_t n, double* v, double c1, const double* sigma, const double* xi);
// Subtract each system's centre-of-mass velocity, sum(m v) / total_mass (times mask[s] unless mask is null). The sums
// run in atom order. p: work space, 3 * n_systems.
void remove_com(int64_t n, double* v, const double* mass, const int64_t* system, int64_t n_systems,
                const double* total_mass, const double* mask, double* p);
// Largest row norm of a - b (b null: of a); 0 without rows, NaN if any element is NaN.
double max_norm(int64_t n, const double* a, const double* b);
// Whether all n values are finite.
bool all_finite(int64_t n, const double* a);
}  // namespace turbomace::md_host

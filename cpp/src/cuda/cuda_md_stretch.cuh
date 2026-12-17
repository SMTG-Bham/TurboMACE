#pragma once
// Residual displacement after removing per-system translation. One block per packed structure. No atomics or host reads.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace turbomace::md_stretch {
constexpr int NT = 128;

// After subtracting the mean, a and b hold the two largest norms
// squared, from distinct atoms. A self-image has no relative motion.
struct State {
    double a, b, c, scale;
    int count;
    __device__ void insert(double x) {
        b = fmax(b, fmin(a, x));
        a = fmax(a, x);
    }
};

// Jacobi similarity rotations followed by a Gershgorin lower bound. The residual
// off-diagonal magnitude is charged even if four sweeps have not converged.
__device__ double contraction(const double *inv, const double *ref, const double *cell,
                              double radius, bool stretch, double scale) {
    // For a missing edge of length >= radius the affine vector has
    // length >= sigma_min(F) * radius. Bound the additional nonaffine
    // closing distance separately, including inverse roundoff here.
    double F[3][3] = {}, A[3][3] = {};
    double frob = 0., cond = 0., norm = 0., inverse = 0., uncertainty = 0.;
    for (int k = 0; k < 9; k++) {
        norm += ref[k] * ref[k];
        inverse += inv[k] * inv[k];
        if (!isfinite(cell[k])) return INFINITY;
    }
    cond = sqrt(norm * inverse);
    if (!isfinite(cond) || cond > 1.e6) return INFINITY;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double error = -(i == j);
            for (int k = 0; k < 3; k++) {
                F[i][j] += inv[i*3+k] * cell[k*3+j];
                error += inv[i*3+k] * ref[k*3+j];
            }
            double d = F[i][j] - (i == j);
            frob += d*d;
            uncertainty += fabs(error);
        }
    }
    if (!isfinite(frob) || frob > 100 || !(uncertainty < 1.e-8)) return INFINITY;
    const double guard = (uncertainty + 1.e-12 * cond) * (1. + sqrt(frob)) * (radius + scale);
    if (!stretch) return radius * sqrt(frob) + guard;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                A[i][j] += F[k][i]*F[k][j];
    for (int sweep = 0; sweep < 4; sweep++) {
        for (int i = 0; i < 3; i++) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            double off = A[i][j];
            if (fabs(off) < 1.e-15) continue;
            double tau = (A[j][j] - A[i][i]) / (2*off);
            double t = (tau < 0. ? -1. : 1.) / (fabs(tau) + sqrt(1. + tau*tau));
            double c = 1. / sqrt(1. + t*t), s = t*c;
            A[i][i] -= t*off;
            A[j][j] += t*off;
            A[i][j] = A[j][i] = 0.;
            double u = A[i][k], v = A[j][k];
            A[i][k] = A[k][i] = c*u - s*v;
            A[j][k] = A[k][j] = s*u + c*v;
        }
    }
    double low = 1.;
    for (int i = 0; i < 3; ++i)
        low = fmin(low, A[i][i] - fabs(A[i][(i+1)%3]) - fabs(A[i][(i+2)%3]));
    if (!(low > 1.e-8)) return INFINITY;
    return radius * (1. - sqrt(low - 1.e-12)) + guard;
}

__global__ void bound(const double *pos, const double *anchor, const int64_t *system,
                      const double *inv, const double *ref, const double *cell,
                      double *out, int n, double radius, bool stretch) {
    __shared__ State tmp[NT];
    const int s = blockIdx.x, t = threadIdx.x;
    State acc = {};
    for (int i = t; i < n; i += NT) {
        if (system[i] != s) continue;
        int p = i*3;
        acc.a += pos[p] - anchor[p];
        acc.b += pos[p+1] - anchor[p+1];
        acc.c += pos[p+2] - anchor[p+2];
        for (int j = p; j < p+3; ++j)
            acc.scale = fmax(acc.scale, fabs(pos[j]) + fabs(anchor[j]));
        acc.count++;
    }
    tmp[t] = acc;
    __syncthreads();
    for (int i = NT/2; i; i >>= 1) {
        if (t < i) {
            State b = tmp[t+i];
            tmp[t].a += b.a;
            tmp[t].b += b.b;
            tmp[t].c += b.c;
            tmp[t].scale = fmax(tmp[t].scale, b.scale);
            tmp[t].count += b.count;
        }
        __syncthreads();
    }
    State sum = tmp[0];
    __syncthreads();
    if (!isfinite(sum.a + sum.b + sum.c + sum.scale)) {
        if (!t) out[s] = INFINITY;
        return;
    }
    double cnt = sum.count ? sum.count : 1.;
    State top = {};
    for (int i = t; i < n; i += NT) {
        if (system[i] != s) continue;
        int p = i*3;
        double x = pos[p] - anchor[p] - sum.a/cnt;
        double y = pos[p+1] - anchor[p+1] - sum.b/cnt;
        double z = pos[p+2] - anchor[p+2] - sum.c/cnt;
        top.insert(x*x + y*y + z*z);
    }
    tmp[t] = top;
    __syncthreads();
    for (int i = NT/2; i; i >>= 1) {
        if (t < i) {
            tmp[t].insert(tmp[t+i].a);
            tmp[t].insert(tmp[t+i].b);
        }
        __syncthreads();
    }
    if (!t) {
        double extra = inv ? contraction(inv+9*s, ref+9*s, cell+9*s, radius, stretch, sum.scale)
                           : 1.e-9 * (sum.scale + radius);
        out[s] = extra + sqrt(tmp[0].a) + sqrt(tmp[0].b);
    }
}
}  // namespace turbomace::md_stretch

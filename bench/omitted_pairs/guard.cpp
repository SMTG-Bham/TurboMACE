#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace nb = nanobind;
using X = nb::ndarray<const double, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
using Box = nb::ndarray<const double, nb::shape<3, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
using Flags = nb::ndarray<const bool, nb::shape<3>, nb::numpy, nb::device::cpu, nb::c_contig>;

// Benchmark-only check for an unchanged complete graph built at cutoff + skin.
// Each possible new entrant must have at least one endpoint that moved by
// half the padding, up to margin. Test the original distance to its CURRENT
// image. The graph stores integer images relative to the unwrapped inputs.
bool covered(X now, X ref, Box cell, Flags periodic, double cutoff, double skin) {
    constexpr int capacity = 1024, budget = 32;
    constexpr double margin = 1.e-7;
    if (now.shape(0) != ref.shape(0) || !now.shape(0) || now.shape(0) > capacity ||
        !(cutoff >= 1 && cutoff <= 10 && skin >= .01 && skin <= 2)) return false;
    const int n = int(now.shape(0));
    const double *x = now.data(), *x0 = ref.data();
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x0) |
         reinterpret_cast<uintptr_t>(cell.data())) % alignof(double)) return false;
    double inv[3] = {}, length[3] = {};
    for (int u = 0; u < 3; ++u) {
        for (int v = 0; v < 3; ++v) {
            const double a = cell(u, v);
            if (!std::isfinite(a) || (u != v && a != 0)) return false;
            if (u == v && periodic(u)) {
                // A second image cannot lie inside the guarded cutoff.
                if (!(a > 2 * (cutoff + margin) && a < 1.e4)) return false;
                inv[u] = 1. / a;
                length[u] = a;
            }
        }
    }
    const double width = skin - margin;
    const double r2 = (cutoff + margin) * (cutoff + margin);
    const double list2 = (cutoff + width) * (cutoff + width);
    double moved[capacity];
    int indices[budget], count = 0;
    for (int i = 0; i < n; ++i) {
        double d2 = 0.;
        for (int u = 0; u < 3; ++u) {
            const double r = x0[3 * i + u], d = x[3 * i + u] - r;
            if (!(std::abs(r) < 1.e4)) return false;
            d2 += d * d;
        }
        if (!(d2 < .36)) return false;
        moved[i] = std::sqrt(d2);
        if (moved[i] >= .5 * width) {
            if (count == budget) return false;
            indices[count++] = i;
        }
    }
    for (int k = 0; k < count; ++k) {
        const int i = indices[k];
        const double need = width - moved[i];
        for (int j = 0; j < n; ++j) {
            if (moved[j] < need || i == j) continue;
            double d2 = 0., old2 = 0.;
            for (int u = 0; u < 3; ++u) {
                const double t = x[3 * i + u] - x[3 * j + u];
                const double s = std::round(t * inv[u]) * length[u];
                const double d = t - s;
                const double r = x0[3 * i + u] - x0[3 * j + u] - s;
                d2 += d * d;
                old2 += r * r;
            }
            if (d2 <= r2 && old2 >= list2) return false;
        }
    }
    return true;
}

NB_MODULE(_omitted, m) {
    m.def("covered", &covered, nb::arg("now").noconvert(), nb::arg("ref").noconvert(),
          nb::arg("cell").noconvert(), nb::arg("pbc").noconvert(), nb::arg("cutoff"), nb::arg("skin"));
}

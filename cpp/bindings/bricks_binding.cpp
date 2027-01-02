// Python binding of the bricks of one large structure (turbomace/bricks.hpp).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include "turbomace/bricks.hpp"

namespace nb = nanobind;
using turbomace::Bricks;

namespace {
using Positions = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Lattice = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
template <class T> using Row = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Rows3 = nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

// The atoms a Bricks was made for, kept beside it to check every later array.
struct Held {
  int64_t n;
  Bricks bricks;
  void brick(int64_t b) const {
    if (b < 0 || b >= bricks.size()) throw nb::index_error("no such brick");
  }
};
}  // namespace

void bind_bricks(nb::module_& m) {
  nb::class_<Held>(m, "Bricks")
      .def("__init__",
           [](Held* self, Positions positions, Lattice lattice, std::array<bool, 3> periodic, double width,
              double cutoff, int layers) {
             nb::gil_scoped_release release;
             const int64_t n = int64_t(positions.shape(0));
             new (self) Held{n, Bricks(n, positions.data(), lattice.data(), periodic, width, cutoff, layers)};
           },
           nb::arg("positions").noconvert(), nb::arg("lattice"), nb::arg("periodic"), nb::arg("width"),
           nb::arg("cutoff"), nb::arg("layers"))
      .def("cut", [](Held& h, int64_t max_rows) { return h.bricks.cut(max_rows); }, nb::arg("max_rows"),
           nb::call_guard<nb::gil_scoped_release>())
      .def("__len__", [](const Held& h) { return h.bricks.size(); })
      .def("rows", [](const Held& h, int64_t b) { h.brick(b); return h.bricks.rows(b); }, nb::arg("brick"))
      .def_prop_ro("max_rows", [](const Held& h) { return h.bricks.max_rows(); })
      .def_prop_ro("total_rows", [](const Held& h) { return h.bricks.total_rows(); })
      .def_prop_ro("cells", [](const Held& h) { return h.bricks.cells(); })
      .def_prop_ro("bytes", [](const Held& h) { return h.bricks.bytes(); })
      .def("gather",
           [](const Held& h, int64_t b, Positions positions, Row<const int32_t> species, Rows3 out_positions,
              Row<int32_t> out_species, Row<int64_t> out_atoms) {
             h.brick(b);
             const size_t rows = size_t(h.bricks.rows(b).back()), n = size_t(h.n);
             if (positions.shape(0) != n || species.shape(0) != n || out_positions.shape(0) < rows ||
                 out_species.shape(0) < rows || out_atoms.shape(0) < rows)
               throw nb::value_error("gather: arrays do not match the bricks");
             nb::gil_scoped_release release;
             h.bricks.gather(b, positions.data(), species.data(), out_positions.data(), out_species.data(),
                             out_atoms.data());
           },
           nb::arg("brick"), nb::arg("positions").noconvert(), nb::arg("species").noconvert(),
           nb::arg("out_positions").noconvert(), nb::arg("out_species").noconvert(), nb::arg("out_atoms").noconvert())
      .def("scatter",
           [](const Held& h, int64_t b, Row<const int64_t> atoms, Positions rows, Rows3 forces) {
             h.brick(b);
             const size_t m = size_t(h.bricks.rows(b).back());
             if (atoms.shape(0) < m || rows.shape(0) < m || forces.shape(0) != size_t(h.n))
               throw nb::value_error("scatter: arrays do not match the bricks");
             nb::gil_scoped_release release;
             h.bricks.scatter(b, atoms.data(), rows.data(), forces.data());
           },
           nb::arg("brick"), nb::arg("atoms").noconvert(), nb::arg("rows").noconvert(), nb::arg("forces").noconvert());
}

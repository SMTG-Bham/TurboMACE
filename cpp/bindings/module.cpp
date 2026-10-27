#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <initializer_list>
#include <limits>

#include "turbomace/engine.hpp"
#include "turbomace/neighbors.hpp"
#ifdef TURBOMACE_CUDA
#include "turbomace/cuda_engine.hpp"
#endif
#include "turbomace/parallel.hpp"
#include "../src/cpu/ops_common.hpp"

namespace nb = nanobind;
using namespace turbomace;

using F64 = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
using I32 = nb::ndarray<int32_t, nb::c_contig, nb::device::cpu>;
using I64 = nb::ndarray<int64_t, nb::c_contig, nb::device::cpu>;

template <typename Array>
static void require_shape(const Array& array, std::initializer_list<size_t> shape,
                          const char* name, const char* expected) {
  bool matches = array.ndim() == shape.size();
  if (matches) {
    size_t axis = 0;
    for (size_t size : shape) matches = matches && array.shape(axis++) == size;
  }
  if (!matches)
    throw nb::value_error((std::string(name) + " must have shape " + expected).c_str());
}

static Params to_params(std::map<std::string, I64>& ints, std::map<std::string, F64>& reals) {
  Params p;
  for (auto& [k, a] : ints) {
    p.I[k].assign(a.data(), a.data() + a.size());
    std::vector<int64_t> sh;
    for (size_t d = 0; d < a.ndim(); ++d) sh.push_back(int64_t(a.shape(d)));
    p.shape[k] = sh;
  }
  for (auto& [k, a] : reals) {
    p.F[k].assign(a.data(), a.data() + a.size());
    std::vector<int64_t> sh;
    for (size_t d = 0; d < a.ndim(); ++d) sh.push_back(int64_t(a.shape(d)));
    p.shape[k] = sh;
  }
  return p;
}

static Options make_options(bool spline, double tol, int64_t budget) {
  Options o;
  o.spline = spline;
  o.spline_tol = tol;
  o.spline_mem_budget = budget;
  return o;
}

NB_MODULE(_core, m) {
  m.doc() = "TurboMACE engine (CPU backend)";
#ifdef TURBOMACE_CUDA
  m.attr("has_cuda") = true;
#else
  m.attr("has_cuda") = false;
#endif
  m.def("num_threads", &tm_max_threads);
  m.def("neighbor_list", [](F64 pos, F64 cell, std::vector<bool> pbc, double cutoff) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
      throw nb::value_error("neighbour list: positions must have shape [N, 3]");
    if (cell.ndim() != 2 || cell.shape(0) != 3 || cell.shape(1) != 3)
      throw nb::value_error("neighbour list: cell must have shape [3, 3]");
    if (pbc.size() != 3)
      throw nb::value_error("neighbour list: pbc must contain exactly three flags");
    std::vector<int32_t> s, r, sh;
    bool p[3] = {pbc.at(0), pbc.at(1), pbc.at(2)};
    {
      nb::gil_scoped_release release;
      neighbor_list(int64_t(pos.shape(0)), pos.data(), cell.data(), p, cutoff, s, r, sh);
    }
    return std::make_tuple(s, r, sh);
  });

  nb::class_<Engine>(m, "Engine")
      .def(nb::init<int, int, int, double>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"))
      .def(
          "add_op",
          [](Engine& e, const std::string& kind, std::vector<int> in, int out,
             std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
            e.add_op(kind, std::move(in), out, to_params(ints, reals));
          })
      .def("set_options",
           [](Engine& e, bool spline, double tol, int64_t budget) {
             e.set_options(make_options(spline, tol, budget));
           })
      .def("set_present_elements", &Engine::set_present_elements)
      .def("set_input",
           [](Engine& e, int id, F64 a) { e.set_input(id, std::vector<double>(a.data(), a.data() + a.size())); })
      .def("debug_value",
           [](Engine& e, int id) {
             // (data, grad) of a value, node rows in user order (debugging only)
             Value& v = e.val(id);
             const auto& perm = e.internal_to_user_nodes();
             std::vector<double> d(v.data.size()), g(v.grad.size());
             if (v.kind == Kind::Edge || perm.empty()) return std::make_pair(v.data, v.grad);
             const int64_t N = int64_t(perm.size());
             if (v.kind == Kind::NodeScalar) {
               for (int64_t j = 0; j < N; ++j) {
                 d[perm[j]] = v.data[j];
                 if (!g.empty()) g[perm[j]] = v.grad[j];
               }
               return std::make_pair(d, g);
             }
             for (auto& B : v.ir.b) {
               const int64_t w = int64_t(2 * B.l + 1) * B.mul;
               for (int64_t j = 0; j < N; ++j)
                 for (int64_t k = 0; k < w; ++k) {
                   d[N * B.off + perm[j] * w + k] = v.data[N * B.off + j * w + k];
                   if (!g.empty()) g[N * B.off + perm[j] * w + k] = v.grad[N * B.off + j * w + k];
                 }
             }
             return std::make_pair(d, g);
           })
      .def("debug_radial",
           [](Engine& e, int id, std::vector<double> rs, int s, int t, bool spline) {
             std::vector<double> o, d;
             get_radial(e, id)->debug(rs, s, t, spline, o, d);
             return std::make_pair(o, d);
           })
      .def_prop_ro("spline_error", [](Engine& e) { return e.last_spline_error; })
      .def(
          "compute",
          [](Engine& e, F64 pos, I32 species, I32 system, I32 sender, I32 receiver, F64 shifts,
             int64_t n_systems, int64_t nl_version, bool need_forces, bool need_virial,
             F64 energy, nb::object forces, nb::object virial, nb::object node_energy) {
            if (pos.ndim() != 2 || pos.shape(1) != 3)
              throw nb::value_error("positions must have shape [N, 3]");
            if (sender.ndim() != 1)
              throw nb::value_error("sender must have shape [E]");
            const size_t N = pos.shape(0), E = sender.shape(0);
            if (N > size_t(std::numeric_limits<int32_t>::max()))
              throw nb::value_error("atom count exceeds int32 index range");
            if (E > size_t(std::numeric_limits<int64_t>::max() / 3))
              throw nb::value_error("edge count exceeds int64 coordinate range");
            if (n_systems < 0 || n_systems > std::numeric_limits<int32_t>::max())
              throw nb::value_error("n_systems must be a nonnegative int32-sized integer");
            if (N > 0 && n_systems == 0)
              throw nb::value_error("n_systems must be positive for nonempty positions");
            const size_t S = size_t(n_systems);
            require_shape(species, {N}, "species", "[N]");
            require_shape(system, {N}, "system", "[N]");
            require_shape(receiver, {E}, "receiver", "[E]");
            require_shape(shifts, {E, 3}, "shifts", "[E, 3]");
            require_shape(energy, {S}, "energy", "[S]");
            // Keep converted ndarray owners alive until the native call has completed.
            F64 f, v, ne;
            if (!forces.is_none()) {
              f = nb::cast<F64>(forces);
              require_shape(f, {N, 3}, "forces", "[N, 3]");
            }
            if (!virial.is_none()) {
              v = nb::cast<F64>(virial);
              require_shape(v, {S, 3, 3}, "virial", "[S, 3, 3]");
            }
            if (!node_energy.is_none()) {
              ne = nb::cast<F64>(node_energy);
              require_shape(ne, {N}, "node_energy", "[N]");
            }
            nb::gil_scoped_release release;
            e.compute(N, E, n_systems, pos.data(), species.data(), system.data(), sender.data(),
                      receiver.data(), shifts.data(), nl_version, need_forces, need_virial,
                      energy.data(), f.is_valid() ? f.data() : nullptr,
                      v.is_valid() ? v.data() : nullptr, ne.is_valid() ? ne.data() : nullptr);
          },
          nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender"),
          nb::arg("receiver"), nb::arg("shifts"), nb::arg("n_systems"), nb::arg("nl_version"),
          nb::arg("need_forces"), nb::arg("need_virial"), nb::arg("energy"),
          nb::arg("forces").none(), nb::arg("virial").none(), nb::arg("node_energy").none());

#ifdef TURBOMACE_CUDA
  nb::class_<CudaEngine>(m, "CudaEngine")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](CudaEngine& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](CudaEngine& e, bool spline, double tol, int64_t budget) {
             e.set_options(make_options(spline, tol, budget));
           })
      .def("set_present_elements", &CudaEngine::set_present_elements)
      .def_prop_ro("spline_error", &CudaEngine::spline_error)
      .def("set_input_ptr", &CudaEngine::set_input_ptr)
      .def(
          "compute_ptr",
          [](CudaEngine& e, int64_t N, int64_t E, int64_t S, uintptr_t pos, uintptr_t species,
             uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
             int64_t version, bool need_forces, bool need_virial, uintptr_t energy,
             uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t stream) {
            nb::gil_scoped_release release;
            e.compute(N, E, S, pos, species, system, sender, receiver, shifts, version,
                      need_forces, need_virial, energy, forces, virial, node_energy, stream);
          });
  nb::class_<CudaEngineF32>(m, "CudaEngineF32")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](CudaEngineF32& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](CudaEngineF32& e, bool spline, double tol, int64_t budget) {
             e.set_options(make_options(spline, tol, budget));
           })
      .def("set_present_elements", &CudaEngineF32::set_present_elements)
      .def_prop_ro("spline_error", &CudaEngineF32::spline_error)
      .def("set_input_ptr", &CudaEngineF32::set_input_ptr)
      .def(
          "compute_ptr",
          [](CudaEngineF32& e, int64_t N, int64_t E, int64_t S, uintptr_t pos, uintptr_t species,
             uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
             int64_t version, bool need_forces, bool need_virial, uintptr_t energy,
             uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t stream) {
            nb::gil_scoped_release release;
            e.compute(N, E, S, pos, species, system, sender, receiver, shifts, version,
                      need_forces, need_virial, energy, forces, virial, node_energy, stream);
          });
#endif
}

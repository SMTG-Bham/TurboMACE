// Python binding of the Metal engine (turbomace::MetalEngine). Same call signature as the CPU Engine:
// NumPy float64 / int32 arrays in, float64 arrays written in place.
#include "engine_binding.hpp"

#include "turbomace/metal_engine.hpp"

using namespace turbomace;

// (buffer handle, byte offset) from Python, or None for "not wanted"
static MetalBufferRef buffer_ref(nb::handle h) {
  MetalBufferRef r;
  if (h.is_none()) return r;
  auto t = nb::cast<std::pair<uintptr_t, size_t>>(h);
  r.handle = t.first;
  r.offset = t.second;
  return r;
}

void bind_metal_engine(nb::module_& m) {
  m.def("metal_devices", [] { return MetalEngine::list_devices(); });
  nb::class_<MetalEngine>(m, "MetalEngine")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](MetalEngine& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](MetalEngine& e, bool spline, double tol, int64_t budget, double rmin) {
             e.set_options(make_options(spline, tol, budget, rmin));
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &MetalEngine::set_present_elements)
      .def("set_input",
           [](MetalEngine& e, int id, F64 a) {
             e.set_input(id, std::vector<double>(a.data(), a.data() + a.size()));
           })
      .def_prop_ro("spline_error", &MetalEngine::spline_error)
      .def_prop_ro("notices", &MetalEngine::notices)
      .def_prop_ro("device_name", &MetalEngine::device_name)
      // long-range (polar) models, as on the CPU Engine
      .def(
          "set_system_inputs",
          [](MetalEngine& e, int64_t S, F64 cells, F64 pbc, F64 charge, F64 spin, F64 field) {
            auto ptr = [S](const F64& a, int64_t w, const char* what) -> const double* {
              if (a.size() == 0) return nullptr;
              if (int64_t(a.size()) != S * w) throw nb::value_error((std::string(what) + ": wrong size").c_str());
              return a.data();
            };
            e.set_system_inputs(S, ptr(cells, 9, "cells"), ptr(pbc, 3, "pbc"), ptr(charge, 1, "total_charge"),
                                ptr(spin, 1, "total_spin"), ptr(field, 3, "external_field"));
          },
          nb::arg("n_systems"), nb::arg("cells"), nb::arg("pbc"), nb::arg("total_charge"), nb::arg("total_spin"),
          nb::arg("external_field"))
      .def("set_sh_frame", &MetalEngine::set_sh_frame, nb::arg("yzx"))
      .def("add_output", &MetalEngine::add_output, nb::arg("id"))
      .def("value_width", &MetalEngine::value_width, nb::arg("id"))
      .def(
          "node_output",
          [](MetalEngine& e, int id, nb::object out, std::vector<int> cols) {
            // an output (add_output) of the last call, written into out [N, width] (float64, user atom order),
            // or its columns cols into out [N, len(cols)]
            if (!e.outputs_ready()) throw std::runtime_error("node_output: no values (no completed call)");
            const size_t N = size_t(e.n_nodes());
            const size_t w = cols.empty() ? size_t(e.value_width(id)) : cols.size();
            F64 o = require_output(out, {N, w}, "out", "[N, width] or [N, len(cols)]");
            nb::gil_scoped_release release;
            e.node_output(id, o.data(), cols);
          },
          nb::arg("id"), nb::arg("out"), nb::arg("cols") = std::vector<int>())
      .def(
          "compute_device",
          [](MetalEngine& e, int64_t N, int64_t E, int64_t S, nb::object pos, nb::object species, nb::object system,
             nb::object sender, nb::object receiver, nb::object shifts, int64_t nl_version, bool need_forces,
             bool need_virial, nb::object energy, nb::object forces, nb::object virial, nb::object node_energy) {
            if (N < 0 || E < 0 || S < 0) throw nb::value_error("sizes must be nonnegative");
            nb::gil_scoped_release release;
            e.compute_device(N, E, S, buffer_ref(pos), buffer_ref(species), buffer_ref(system), buffer_ref(sender),
                             buffer_ref(receiver), buffer_ref(shifts), nl_version, need_forces, need_virial,
                             buffer_ref(energy), buffer_ref(forces), buffer_ref(virial), buffer_ref(node_energy));
          })
      .def(
          "compute",
          [](MetalEngine& e, F64 pos, I32 species, I32 system, I32 sender, I32 receiver, F64 shifts,
             int64_t n_systems, int64_t nl_version, bool need_forces, bool need_virial, F64 energy,
             nb::object forces, nb::object virial, nb::object node_energy) {
            if (pos.ndim() != 2 || pos.shape(1) != 3)
              throw nb::value_error("positions must have shape [N, 3]");
            if (sender.ndim() != 1) throw nb::value_error("sender must have shape [E]");
            const size_t N = pos.shape(0), E = sender.shape(0);
            if (N > size_t(std::numeric_limits<int32_t>::max()))
              throw nb::value_error("atom count exceeds int32 index range");
            if (E > size_t(std::numeric_limits<int32_t>::max()))
              throw nb::value_error("edge count exceeds int32 index range");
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
            F64 f, v, ne;
            if (!forces.is_none()) f = require_output(forces, {N, 3}, "forces", "[N, 3]");
            if (!virial.is_none()) v = require_output(virial, {S, 3, 3}, "virial", "[S, 3, 3]");
            if (!node_energy.is_none()) ne = require_output(node_energy, {N}, "node_energy", "[N]");
            nb::gil_scoped_release release;
            e.compute(N, E, n_systems, pos.data(), species.data(), system.data(), sender.data(),
                      receiver.data(), shifts.data(), nl_version, need_forces, need_virial, energy.data(),
                      f.is_valid() ? f.data() : nullptr, v.is_valid() ? v.data() : nullptr,
                      ne.is_valid() ? ne.data() : nullptr);
          },
          nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender"),
          nb::arg("receiver"), nb::arg("shifts"), nb::arg("n_systems"), nb::arg("nl_version"),
          nb::arg("need_forces"), nb::arg("need_virial"), nb::arg("energy").noconvert(),
          nb::arg("forces").none(), nb::arg("virial").none(), nb::arg("node_energy").none());
}

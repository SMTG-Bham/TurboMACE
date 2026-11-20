#include "engine_binding.hpp"
#include "../src/hip/hip_host_engine.hpp"

namespace {
template <class Native>
void bind_hip_engine(nb::module_& m, const char* name) {
  using Engine = turbomace::hip_detail::HostEngine<Native>;
  using namespace turbomace;
  nb::class_<Engine>(m, name)
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op", [](Engine& e, const std::string& kind, std::vector<int> in, int out,
                        std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
        auto params = to_params(ints, reals);
        nb::gil_scoped_release release;
        e.add_op(kind, std::move(in), out, params);
      })
      .def("set_options", [](Engine& e, bool spline, double tol, int64_t budget, double rmin) {
        e.set_options(make_options(spline, tol, budget, rmin));
      }, nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &Engine::set_present_elements, nb::call_guard<nb::gil_scoped_release>())
      .def("set_input", [](Engine& e, int id, F64 values, bool per_system) {
        nb::gil_scoped_release release;
        e.set_input(id, values.data(), values.size(), per_system);
      }, nb::arg("id"), nb::arg("values"), nb::arg("per_system") = false)
      .def_prop_ro("spline_error", &Engine::spline_error)
      .def_prop_ro("notices", &Engine::notices)
      .def_prop_rw("checkpointing", &Engine::checkpointing, &Engine::set_checkpointing)
      .def_prop_rw("auto_checkpoint", &Engine::auto_checkpoint, &Engine::set_auto_checkpoint)
      .def_prop_ro("checkpoint_active", &Engine::checkpoint_active)
      .def_prop_rw("tile_rows", &Engine::tile_rows, &Engine::set_tile_rows)
      .def_prop_rw("auto_tile", &Engine::auto_tile, &Engine::set_auto_tile)
      .def_prop_rw("keep_tiles", &Engine::keep_tiles, &Engine::set_keep_tiles)
      .def_prop_rw("lazy_tile_lists", &Engine::lazy_tile_lists, &Engine::set_lazy_tile_lists)
      .def_prop_ro("tile_lists_lazy", &Engine::tile_lists_lazy)
      .def("release_workspace", &Engine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("memory_report", &Engine::memory_report)
      .def("set_input_ptr", &Engine::set_input_ptr, nb::arg("value_id"), nb::arg("ptr"), nb::arg("n"),
           nb::arg("per_system") = false)
      .def("wait_stream", &Engine::wait_stream)
      .def("record_stream", &Engine::record_stream)
      .def("synchronize", &Engine::synchronize, nb::call_guard<nb::gil_scoped_release>())
      .def("check_geometry", &Engine::check_geometry, nb::call_guard<nb::gil_scoped_release>())
      .def("prepare_graph", &Engine::prepare_graph, nb::call_guard<nb::gil_scoped_release>())
      .def("compute_ptr", &Engine::compute_ptr, nb::arg("N"), nb::arg("E"), nb::arg("S"),
           nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender"),
           nb::arg("receiver"), nb::arg("shifts"), nb::arg("version"), nb::arg("need_forces"),
           nb::arg("need_virial"), nb::arg("energy"), nb::arg("forces"), nb::arg("virial"),
           nb::arg("node_energy"), nb::arg("stream"), nb::arg("cells") = 0,
           nb::call_guard<nb::gil_scoped_release>())
      .def("compute", [](Engine& e, F64 pos, I32 species, I32 system, I32 sender, I32 receiver, F64 shifts,
                          int64_t n_systems, int64_t version, bool want_forces, bool want_virial,
                          nb::object energy, nb::object forces, nb::object virial, nb::object node_energy) {
        // HIP: one message for the counts, energy an in-place output, requested derivatives need their outputs
        const ComputeChecks checks{EdgeLimit::Int32, /*joint_count_message=*/true, /*require_requested=*/true};
        auto [n, out] = validate_compute_args(pos, species, system, sender, receiver, shifts, n_systems, energy,
                                              forces, virial, node_energy, want_forces, want_virial, checks);
        nb::gil_scoped_release release;
        e.compute(int64_t(n.N), int64_t(n.E), n_systems, pos.data(), species.data(), system.data(), sender.data(),
                  receiver.data(), shifts.data(), version, want_forces, want_virial, out.energy.data(),
                  data_or_null(out.forces), data_or_null(out.virial), data_or_null(out.node_energy));
      }, nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender"), nb::arg("receiver"),
         nb::arg("shifts"), nb::arg("n_systems"), nb::arg("nl_version"), nb::arg("need_forces"),
         nb::arg("need_virial"), nb::arg("energy"), nb::arg("forces").none(), nb::arg("virial").none(),
         nb::arg("node_energy").none());
}
}  // namespace

void bind_hip_engines(nb::module_& m) {
  bind_hip_engine<turbomace::HipNativeEngine>(m, "HipEngine");
  bind_hip_engine<turbomace::HipNativeEngineF32>(m, "HipEngineF32");
}

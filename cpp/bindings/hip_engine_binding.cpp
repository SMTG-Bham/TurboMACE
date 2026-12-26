#include "engine_binding.hpp"
#include "../src/hip/hip_host_engine.hpp"

namespace {
template <class Native, class Feature = double>
void bind_hip_engine(nb::module_& m, const char* name) {
  using Engine = turbomace::hip_detail::HostEngine<Native, Feature>;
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
      .def("set_system_inputs", [](Engine& e, int64_t S, F64 cells, F64 pbc, F64 charge, F64 spin, F64 field) {
        if (S < 0 || S > std::numeric_limits<int32_t>::max())
          throw nb::value_error("HIP set_system_inputs needs a nonnegative int32 system count");
        auto ptr = [S](const F64& a, size_t w, const char* name) -> const double* {
          if (!a.size()) return nullptr;
          if (a.size() != size_t(S) * w) throw nb::value_error((std::string(name) + ": wrong size").c_str());
          return a.data();
        };
        const double *c = ptr(cells, 9, "cells"), *p = ptr(pbc, 3, "pbc"), *q = ptr(charge, 1, "total_charge"),
                     *s = ptr(spin, 1, "total_spin"), *f = ptr(field, 3, "external_field");
        nb::gil_scoped_release release;
        e.set_system_inputs(S, c, p, q, s, f);
      }, nb::arg("n_systems"), nb::arg("cells"), nb::arg("pbc"), nb::arg("total_charge"),
         nb::arg("total_spin"), nb::arg("external_field"))
      .def("add_output", &Engine::add_output, nb::arg("id"), nb::call_guard<nb::gil_scoped_release>())
      .def("value_width", &Engine::value_width, nb::arg("id"))
      .def("node_output", [](Engine& e, int id, nb::object out, std::vector<int> cols) {
        auto [n, w] = e.output_shape(id, cols);
        F64 o = require_output(out, {n, w}, "out", "[N, width] or [N, len(cols)]");
        nb::gil_scoped_release release;
        e.node_output(id, o.data(), n, w, cols);
      }, nb::arg("id"), nb::arg("out"), nb::arg("cols") = std::vector<int>())
      .def("node_output_ptr", &Engine::node_output_ptr, nb::arg("id"), nb::arg("out"), nb::arg("stream"),
           nb::arg("cols") = std::vector<int>(), nb::call_guard<nb::gil_scoped_release>())
      .def("system_sums_ptr", &Engine::system_sums_ptr, nb::arg("x"), nb::arg("w"), nb::arg("out"),
           nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>())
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
      .def_prop_rw("tile_geometry", &Engine::tile_geometry, &Engine::set_tile_geometry)
      .def_prop_ro("geometry_tiled", &Engine::geometry_tiled)
      .def_prop_rw("node_virial", &Engine::node_virial, &Engine::set_node_virial)
      .def_prop_rw("keep_narrow", &Engine::keep_narrow, &Engine::set_keep_narrow)
      .def_prop_rw("recompute_inputs", &Engine::recompute_inputs, &Engine::set_recompute_inputs)
      .def_prop_rw("static_io", &Engine::static_io, &Engine::set_static_io)
      .def_prop_rw("sender_chunk_rows", &Engine::sender_chunk_rows, &Engine::set_sender_chunk_rows)
      .def_prop_rw("tile_rows", &Engine::tile_rows, &Engine::set_tile_rows)
      .def_prop_rw("auto_tile", &Engine::auto_tile, &Engine::set_auto_tile)
      .def_prop_rw("regrow_tiles", &Engine::regrow_tiles, &Engine::set_regrow_tiles)
      .def_prop_rw("reserve_external", &Engine::reserve_external, &Engine::set_reserve_external)
      .def_prop_rw("tile_host_keep", &Engine::tile_host_keep, &Engine::set_tile_host_keep)
      .def_prop_rw("host_offload", &Engine::host_offload, &Engine::set_host_offload)
      .def_prop_ro("host_offload_active", &Engine::host_offload_active)
      .def_prop_rw("keep_tiles", &Engine::keep_tiles, &Engine::set_keep_tiles)
      .def_prop_rw("lazy_tile_lists", &Engine::lazy_tile_lists, &Engine::set_lazy_tile_lists)
      .def_prop_ro("tile_lists_lazy", &Engine::tile_lists_lazy)
      .def("release_workspace", &Engine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("memory_report", &Engine::memory_report)
      .def("set_owned_rows", &Engine::set_owned_rows, nb::arg("n_owned"), nb::arg("n_total"))
      .def_prop_ro("halo_width", &Engine::halo_width)
      .def("set_halo", [](Engine& e, const std::vector<int64_t>& send_off, uintptr_t send_idx,
                          const std::vector<int64_t>& recv_off, uintptr_t recv_idx, uintptr_t sendbuf,
                          uintptr_t recvbuf, int64_t capacity, nb::callable callback, uintptr_t stream) {
        // compute_ptr runs without the GIL. Installation and removal of the callback hold it.
        e.set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, capacity,
                   [cb = std::move(callback)](int kind, int64_t cols) {
                     nb::gil_scoped_acquire gil;
                     cb(kind, cols);
                   }, stream);
      }, nb::arg("send_off"), nb::arg("send_idx"), nb::arg("recv_off"), nb::arg("recv_idx"),
         nb::arg("sendbuf"), nb::arg("recvbuf"), nb::arg("capacity"), nb::arg("callback"), nb::arg("stream") = 0)
      .def("clear_halo", &Engine::clear_halo)
      .def("set_input_ptr", &Engine::set_input_ptr, nb::arg("value_id"), nb::arg("ptr"), nb::arg("n"),
           nb::arg("per_system") = false)
      .def("wait_stream", &Engine::wait_stream)
      .def("record_stream", &Engine::record_stream)
      .def("synchronize", &Engine::synchronize, nb::call_guard<nb::gil_scoped_release>())
      .def("check_geometry", &Engine::check_geometry, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_rw("regen_edges", &Engine::regen_edges, &Engine::set_regen_edges)
      .def("_prepare_cells", &Engine::prepare_cells, nb::call_guard<nb::gil_scoped_release>())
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
  bind_hip_engine<turbomace::HipNativeEngineF32, float>(m, "HipEngineF32");
}

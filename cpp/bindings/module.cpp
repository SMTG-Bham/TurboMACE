#include "engine_binding.hpp"

#include "turbomace/neighbors.hpp"
#ifdef TURBOMACE_CUDA
#include "turbomace/cuda_engine.hpp"
#include "turbomace/cuda_neighbors.hpp"
#endif
#include "turbomace/tmace_reader.hpp"
#ifdef TURBOMACE_HOST_DISPERSION
#include "dispersion_binding.hpp"
#endif

using namespace turbomace;

void bind_engine_f32(nb::module_& m);  // engine_f32_binding.cpp
#ifdef TURBOMACE_METAL
void bind_metal_engine(nb::module_& m);  // metal_binding.cpp
#endif

// A 1-D (or [n, 3]) int32 NumPy array that takes ownership of ``v``. The first entry of ``shape``
// is replaced by the number of rows.
static nb::ndarray<nb::numpy, int32_t> own_array(std::vector<int32_t>&& v,
                                                std::initializer_list<size_t> shape) {
  auto* owner_vec = new std::vector<int32_t>(std::move(v));
  if (owner_vec->capacity() == 0) owner_vec->reserve(1);  // a non-null data pointer for empty arrays
  nb::capsule owner(owner_vec, [](void* p) noexcept { delete static_cast<std::vector<int32_t>*>(p); });
  const size_t cols = shape.size() > 1 ? *(shape.begin() + 1) : 1;
  const size_t rows = owner_vec->size() / cols;
  if (shape.size() > 1) return nb::ndarray<nb::numpy, int32_t>(owner_vec->data(), {rows, cols}, owner);
  return nb::ndarray<nb::numpy, int32_t>(owner_vec->data(), {rows}, owner);
}

// Each ISA variant is its own extension module (see CMakeLists.txt): the module name is a macro.
#ifndef TM_MODULE_NAME
#define TM_MODULE_NAME _core
#endif
#define TM_NB_MODULE(name, var) NB_MODULE(name, var)
TM_NB_MODULE(TM_MODULE_NAME, m) {
  m.doc() = "TurboMACE engine (CPU backend)";
  // The native .tmace reader (#40, used by the LAMMPS library): its lowering, for tests against
  // turbomace.model.lower. Returns (meta, ops), ops = [(kind, inputs, output, ints, reals)] with
  // {name: (values, shape)}.
  m.def("_read_tmace", [](const std::string& path) {
    const tmace::Lowered L = tmace::read(path);
    nb::dict meta;
    meta["n_values"] = L.n_values;
    meta["n_elements"] = L.n_elements;
    meta["sh_lmax"] = L.sh_lmax;
    meta["r_max"] = L.r_max;
    nb::list zs;
    for (int z : L.atomic_numbers) zs.append(z);
    meta["atomic_numbers"] = zs;
    meta["node_inputs"] = L.node_inputs;
    nb::list ops;
    for (const auto& op : L.ops) {
      nb::list in;
      for (int v : op.in) in.append(v);
      nb::dict ints, reals;
      auto shape = [&](const std::string& k) {
        nb::list sh;
        for (int64_t d : op.params.shape.at(k)) sh.append(d);
        return sh;
      };
      for (const auto& [k, v] : op.params.I) {
        nb::list vals;
        for (int64_t x : v) vals.append(x);
        ints[k.c_str()] = nb::make_tuple(vals, shape(k));
      }
      for (const auto& [k, v] : op.params.F) {
        nb::list vals;
        for (double x : v) vals.append(x);
        reals[k.c_str()] = nb::make_tuple(vals, shape(k));
      }
      ops.append(nb::make_tuple(op.kind, in, op.out, ints, reals));
    }
    return nb::make_tuple(meta, ops);
  });
#ifdef TURBOMACE_HOST_DISPERSION
  m.attr("has_host_dispersion") = true;
  bind_host_dispersion(m);
#else
  m.attr("has_host_dispersion") = false;
#endif
#ifdef TURBOMACE_DISPERSION
  m.attr("has_dispersion") = true;
  bind_dispersion(m);
#else
  m.attr("has_dispersion") = false;
#endif
#ifdef TURBOMACE_CUDA
  m.attr("has_cuda") = true;
#else
  m.attr("has_cuda") = false;
#endif
#ifdef TURBOMACE_METAL
  m.attr("has_metal") = true;
#else
  m.attr("has_metal") = false;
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
    // NumPy arrays that own the vectors (no per-element Python objects: converting 100k+ ints to a
    // list and back cost more than the search itself)
    return std::make_tuple(own_array(std::move(s), {size_t(0)}), own_array(std::move(r), {size_t(0)}),
                           own_array(std::move(sh), {size_t(0), size_t(3)}));
  });

  bind_engine(m, "Engine");
  bind_engine_f32(m);
#ifdef TURBOMACE_METAL
  bind_metal_engine(m);
#endif

#ifdef TURBOMACE_CUDA
  // batched CUDA cell list; driven by turbomace.neighbors.cuda_neighbor_list (device pointers)
  m.def("nl_assign",
        [](int64_t n, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id, uintptr_t wrap,
           uintptr_t xw, uintptr_t err, uintptr_t stream) {
          nb::gil_scoped_release release;
          cuda_nl_assign(n, pos, system, tab, bin_id, wrap, xw, err, stream);
        });
  m.def("nl_pairs",
        [](bool fill, int64_t n, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
           uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, double cutoff,
           bool self_interaction, uintptr_t counts_or_offsets, uintptr_t snd, uintptr_t rcv,
           uintptr_t shift, uintptr_t err, uintptr_t bad_pair, uintptr_t stream, int64_t receiver_limit) {
          nb::gil_scoped_release release;
          cuda_nl_pairs(fill, n, pos, system, tab, bin_id, wrap, xw, order, bin_start, cutoff,
                        self_interaction, counts_or_offsets, snd, rcv, shift, err, bad_pair, stream,
                        receiver_limit);
        }, nb::arg("fill"), nb::arg("n"), nb::arg("pos"), nb::arg("system"), nb::arg("tab"), nb::arg("bin_id"),
        nb::arg("wrap"), nb::arg("xw"), nb::arg("order"), nb::arg("bin_start"), nb::arg("cutoff"),
        nb::arg("self_interaction"), nb::arg("counts_or_offsets"), nb::arg("snd"), nb::arg("rcv"), nb::arg("shift"),
        nb::arg("err"), nb::arg("bad_pair"), nb::arg("stream"), nb::arg("receiver_limit") = -1);

  auto cuda64 = nb::class_<CudaEngine>(m, "CudaEngine")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](CudaEngine& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](CudaEngine& e, bool spline, double tol, int64_t budget, double rmin) {
             e.set_options(make_options(spline, tol, budget, rmin));
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &CudaEngine::set_present_elements)
      .def_prop_ro("spline_error", &CudaEngine::spline_error)
      .def_prop_ro("notices", &CudaEngine::notices)
      .def("memory_report", &CudaEngine::memory_report)
      .def_prop_rw("checkpointing", &CudaEngine::checkpointing, &CudaEngine::set_checkpointing)
      .def_prop_rw("tile_rows", &CudaEngine::tile_rows, &CudaEngine::set_tile_rows)
      .def_prop_rw("auto_tile", &CudaEngine::auto_tile, &CudaEngine::set_auto_tile)
      .def_prop_rw("keep_tiles", &CudaEngine::keep_tiles, &CudaEngine::set_keep_tiles)
      .def_prop_rw("tile_geometry", &CudaEngine::tile_geometry, &CudaEngine::set_tile_geometry)
      .def_prop_ro("geometry_tiled", &CudaEngine::geometry_tiled)
      .def_prop_rw("tf32", &CudaEngine::tf32, &CudaEngine::set_tf32)
      .def_prop_rw("lazy_tile_lists", &CudaEngine::lazy_tile_lists, &CudaEngine::set_lazy_tile_lists)
      .def_prop_ro("tile_lists_lazy", &CudaEngine::tile_lists_lazy)
      .def_prop_rw("keep_narrow", &CudaEngine::keep_narrow, &CudaEngine::set_keep_narrow)
      .def_prop_rw("recompute_inputs", &CudaEngine::recompute_inputs, &CudaEngine::set_recompute_inputs)
      .def_prop_rw("regrow_tiles", &CudaEngine::regrow_tiles, &CudaEngine::set_regrow_tiles)
      .def_prop_rw("sender_chunk_rows", &CudaEngine::sender_chunk_rows, &CudaEngine::set_sender_chunk_rows)
      .def_prop_rw("node_virial", &CudaEngine::node_virial, &CudaEngine::set_node_virial)
      .def_prop_rw("regen_edges", &CudaEngine::regen_edges, &CudaEngine::set_regen_edges)
      .def("set_owned_rows", &CudaEngine::set_owned_rows, nb::arg("n_owned"), nb::arg("n_total"))
      .def(
          "set_halo",
          [](CudaEngine& e, const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
             uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
             nb::callable callback) {
            // the engine calls back with the GIL released (compute_ptr): take it for the Python call
            nb::object cb = callback;
            e.set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, capacity,
                       [cb](int kind, int64_t width) {
                         nb::gil_scoped_acquire gil;
                         cb(kind, width);
                       });
          })
      .def("clear_halo", &CudaEngine::clear_halo)
      .def_prop_ro("halo_width", &CudaEngine::halo_width)
      .def("set_cell_list", &CudaEngine::set_cell_list, nb::call_guard<nb::gil_scoped_release>())
      .def("set_image_cells", &CudaEngine::set_image_cells)
      .def("prepare_graph", &CudaEngine::prepare_graph, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("graph_owned", &CudaEngine::graph_owned)
      .def("release_workspace", &CudaEngine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("set_input_ptr", &CudaEngine::set_input_ptr, nb::arg("value_id"), nb::arg("ptr"), nb::arg("n"),
           nb::arg("per_system") = false)
      .def("check_geometry", &CudaEngine::check_geometry, nb::call_guard<nb::gil_scoped_release>())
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
  auto cuda32 = nb::class_<CudaEngineF32>(m, "CudaEngineF32")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](CudaEngineF32& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](CudaEngineF32& e, bool spline, double tol, int64_t budget, double rmin) {
             e.set_options(make_options(spline, tol, budget, rmin));
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &CudaEngineF32::set_present_elements)
      .def_prop_ro("spline_error", &CudaEngineF32::spline_error)
      .def_prop_ro("notices", &CudaEngineF32::notices)
      .def("memory_report", &CudaEngineF32::memory_report)
      .def_prop_rw("checkpointing", &CudaEngineF32::checkpointing, &CudaEngineF32::set_checkpointing)
      .def_prop_rw("tile_rows", &CudaEngineF32::tile_rows, &CudaEngineF32::set_tile_rows)
      .def_prop_rw("auto_tile", &CudaEngineF32::auto_tile, &CudaEngineF32::set_auto_tile)
      .def_prop_rw("keep_tiles", &CudaEngineF32::keep_tiles, &CudaEngineF32::set_keep_tiles)
      .def_prop_rw("tile_geometry", &CudaEngineF32::tile_geometry, &CudaEngineF32::set_tile_geometry)
      .def_prop_ro("geometry_tiled", &CudaEngineF32::geometry_tiled)
      .def_prop_rw("tf32", &CudaEngineF32::tf32, &CudaEngineF32::set_tf32)
      .def_prop_rw("lazy_tile_lists", &CudaEngineF32::lazy_tile_lists, &CudaEngineF32::set_lazy_tile_lists)
      .def_prop_ro("tile_lists_lazy", &CudaEngineF32::tile_lists_lazy)
      .def_prop_rw("keep_narrow", &CudaEngineF32::keep_narrow, &CudaEngineF32::set_keep_narrow)
      .def_prop_rw("recompute_inputs", &CudaEngineF32::recompute_inputs, &CudaEngineF32::set_recompute_inputs)
      .def_prop_rw("regrow_tiles", &CudaEngineF32::regrow_tiles, &CudaEngineF32::set_regrow_tiles)
      .def_prop_rw("sender_chunk_rows", &CudaEngineF32::sender_chunk_rows, &CudaEngineF32::set_sender_chunk_rows)
      .def_prop_rw("node_virial", &CudaEngineF32::node_virial, &CudaEngineF32::set_node_virial)
      .def_prop_rw("regen_edges", &CudaEngineF32::regen_edges, &CudaEngineF32::set_regen_edges)
      .def("set_owned_rows", &CudaEngineF32::set_owned_rows, nb::arg("n_owned"), nb::arg("n_total"))
      .def(
          "set_halo",
          [](CudaEngineF32& e, const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
             uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
             nb::callable callback) {
            // the engine calls back with the GIL released (compute_ptr): take it for the Python call
            nb::object cb = callback;
            e.set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, capacity,
                       [cb](int kind, int64_t width) {
                         nb::gil_scoped_acquire gil;
                         cb(kind, width);
                       });
          })
      .def("clear_halo", &CudaEngineF32::clear_halo)
      .def_prop_ro("halo_width", &CudaEngineF32::halo_width)
      .def("set_cell_list", &CudaEngineF32::set_cell_list, nb::call_guard<nb::gil_scoped_release>())
      .def("set_image_cells", &CudaEngineF32::set_image_cells)
      .def("prepare_graph", &CudaEngineF32::prepare_graph, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("graph_owned", &CudaEngineF32::graph_owned)
      .def("release_workspace", &CudaEngineF32::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("set_input_ptr", &CudaEngineF32::set_input_ptr, nb::arg("value_id"), nb::arg("ptr"), nb::arg("n"),
           nb::arg("per_system") = false)
      .def("check_geometry", &CudaEngineF32::check_geometry, nb::call_guard<nb::gil_scoped_release>())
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
#ifdef TURBOMACE_DISPERSION
  bind_dispersion_compute(cuda64);
  bind_dispersion_compute(cuda32);
#endif
#endif
}

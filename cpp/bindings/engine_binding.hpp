#pragma once
// Python binding of the CPU engine, instantiated once per feature precision (see precision.hpp):
// module.cpp binds the float64 engine, engine_f32_binding.cpp the float32 one.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "turbomace/engine.hpp"
#include "turbomace/parallel.hpp"
#include "../src/cpu/ops_common.hpp"

namespace nb = nanobind;

using F64 = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
using I32 = nb::ndarray<int32_t, nb::c_contig, nb::device::cpu>;
using I64 = nb::ndarray<int64_t, nb::c_contig, nb::device::cpu>;

namespace turbomace {

template <typename Array>
inline void require_shape(const Array& array, std::initializer_list<size_t> shape,
                          const char* name, const char* expected) {
  bool matches = array.ndim() == shape.size();
  if (matches) {
    size_t axis = 0;
    for (size_t size : shape) matches = matches && array.shape(axis++) == size;
  }
  if (!matches)
    throw nb::value_error((std::string(name) + " must have shape " + expected).c_str());
}

// One structure on a neighbour list that Python keeps (SkinGraphBuilder): what a further call is compared with, and the
// graph that the engine is given. A call with the same atoms, cell and periodic directions, in which no atom has moved
// by half the skin, goes through Engine::compute_kept without any array of Python's but its results.
struct KeptList {
  using Flags = nb::ndarray<const bool, nb::c_contig, nb::device::cpu>;
  std::vector<int64_t> numbers;
  double cell[9];
  bool pbc[3];
  std::vector<double> reference;  // the positions that the list was searched at
  double limit;                   // for twice the displacement of any atom
  I32 species, system, sender, receiver;
  F64 shifts;
  int64_t version;
  double volume;  // that the virial is divided by, or 0

  KeptList(I64 z, F64 c, Flags p, F64 pos, double most, I32 spec, I32 sys, I32 send, I32 recv, F64 sh, int64_t ver,
           double vol)
      : numbers(z.data(), z.data() + z.size()), reference(pos.data(), pos.data() + pos.size()), limit(most),
        species(spec), system(sys), sender(send), receiver(recv), shifts(sh), version(ver), volume(vol) {
    const size_t n = z.size(), e = send.size();
    require_shape(z, {n}, "numbers", "[N]");
    require_shape(c, {3, 3}, "cell", "[3, 3]");
    require_shape(p, {3}, "pbc", "[3]");
    require_shape(pos, {n, 3}, "positions", "[N, 3]");
    require_shape(spec, {n}, "species", "[N]");
    require_shape(sys, {n}, "system", "[N]");
    require_shape(send, {e}, "sender", "[E]");
    require_shape(recv, {e}, "receiver", "[E]");
    require_shape(sh, {e, 3}, "shifts", "[E, 3]");
    std::copy_n(c.data(), 9, cell);
    std::copy_n(p.data(), 3, pbc);
  }
  // Whether the list holds for these atoms, by the first bound of SkinGraphBuilder.reusable
  bool holds(const int64_t* z, const double* c, const bool* p, const double* pos) const {
    if (!(limit > 0 && limit < 1e150) || std::memcmp(c, cell, sizeof(cell)) || !std::equal(pbc, pbc + 3, p) ||
        !std::equal(numbers.begin(), numbers.end(), z))
      return false;
    const double most = (0.25 - 1e-12) * limit * limit, *ref = reference.data();
    int ok = 1;
    for (size_t i = 0; i < reference.size(); i += 3) {
      const double x = pos[i] - ref[i], y = pos[i + 1] - ref[i + 1], w = pos[i + 2] - ref[i + 2];
      ok &= x * x + y * y + w * w < most;
    }
    return ok != 0;
  }
};

template <class IntArray, class FloatArray>
inline Params to_params(std::map<std::string, IntArray>& ints, std::map<std::string, FloatArray>& reals) {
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

inline Options make_options(bool spline, double tol, int64_t budget, double rmin = 0.4) {
  Options o;
  o.spline = spline;
  o.spline_tol = tol;
  o.spline_mem_budget = budget;
  o.spline_rmin = rmin;
  return o;
}

// An output array that is written in place. It must be exactly a writable, C-contiguous float64 array
// of the given shape; anything else (which nanobind would silently copy) is rejected.
inline F64 require_output(nb::handle obj, std::initializer_list<size_t> shape, const char* name,
                          const char* expected) {
  const std::string what(name);
  if (nb::hasattr(obj, "flags") && !nb::cast<bool>(obj.attr("flags").attr("writeable")))
    throw nb::value_error((what + " must be writable").c_str());
  F64 a;
  if (!nb::try_cast(obj, a, /*convert=*/false))
    throw nb::value_error(
        (what + " must be a C-contiguous float64 array (it is written in place)").c_str());
  require_shape(a, shape, name, expected);
  return a;
}

// ---- argument validation of the host-array compute() bindings (CPU, Metal, HIP). The checks run in one order on
// every backend; what the backends do not share is a parameter: the edge-count limit, HIP's single message for the
// counts, the energy array (a shape check of the converted F64 argument, or an output written in place when the
// binding takes it as an object, as HIP does) and HIP's rule that need_forces / need_virial need their output.

// Largest edge count: the CPU engine addresses the [E, 3] shifts with int64; Metal and HIP use int32 edge ids.
enum class EdgeLimit { Int64Coords, Int32 };

struct ComputeChecks {
  EdgeLimit edges = EdgeLimit::Int64Coords;
  bool joint_count_message = false;  // one message for the atom, edge and system counts (HIP)
  bool require_requested = false;    // need_forces / need_virial require the forces / virial output (HIP)
};

struct ComputeSizes {
  size_t N = 0, E = 0, S = 0;
};

struct ComputeOutputs {
  F64 energy, forces, virial, node_energy;
};

inline void require_positions(const F64& pos) {
  if (pos.ndim() != 2 || pos.shape(1) != 3) throw nb::value_error("positions must have shape [N, 3]");
}

// The atom, edge and system counts, then species [N] and system [N].
inline ComputeSizes check_compute_sizes(size_t N, size_t E, int64_t n_systems, const I32& species, const I32& system,
                                        const ComputeChecks& checks) {
  const size_t i32 = size_t(std::numeric_limits<int32_t>::max());
  if (checks.joint_count_message) {
    if (N > i32 || E > i32 || n_systems < 0 || uint64_t(n_systems) > i32)
      throw nb::value_error("atom, edge and system counts must be nonnegative and fit int32");
  } else {
    if (N > i32) throw nb::value_error("atom count exceeds int32 index range");
    if (checks.edges == EdgeLimit::Int64Coords) {
      if (E > size_t(std::numeric_limits<int64_t>::max() / 3))
        throw nb::value_error("edge count exceeds int64 coordinate range");
    } else if (E > i32) {
      throw nb::value_error("edge count exceeds int32 index range");
    }
    if (n_systems < 0 || n_systems > std::numeric_limits<int32_t>::max())
      throw nb::value_error("n_systems must be a nonnegative int32-sized integer");
  }
  if (N > 0 && n_systems == 0) throw nb::value_error("n_systems must be positive for nonempty positions");
  require_shape(species, {N}, "species", "[N]");
  require_shape(system, {N}, "system", "[N]");
  return {N, E, size_t(n_systems)};
}

// energy [S] (converted argument: its shape; object: an output written in place)
inline F64 compute_energy(const F64& energy, size_t S) {
  require_shape(energy, {S}, "energy", "[S]");
  return energy;
}
inline F64 compute_energy(nb::handle energy, size_t S) { return require_output(energy, {S}, "energy", "[S]"); }

// energy, then the optional outputs forces [N, 3], virial [S, 3, 3] and node_energy [N], written in place: a
// converted copy (other dtype, non-contiguous) would receive the results and the caller would see nothing.
template <class Energy>
inline ComputeOutputs check_compute_outputs(const ComputeSizes& n, const Energy& energy, nb::handle forces,
                                            nb::handle virial, nb::handle node_energy, bool need_forces,
                                            bool need_virial, const ComputeChecks& checks) {
  ComputeOutputs out;
  out.energy = compute_energy(energy, n.S);
  if (checks.require_requested) {
    if (need_forces && forces.is_none()) throw nb::value_error("need_forces requires a forces output");
    if (need_virial && virial.is_none()) throw nb::value_error("need_virial requires a virial output");
  }
  if (!forces.is_none()) out.forces = require_output(forces, {n.N, 3}, "forces", "[N, 3]");
  if (!virial.is_none()) out.virial = require_output(virial, {n.S, 3, 3}, "virial", "[S, 3, 3]");
  if (!node_energy.is_none()) out.node_energy = require_output(node_energy, {n.N}, "node_energy", "[N]");
  return out;
}

// Every check of a compute() binding that takes explicit sender, receiver and Cartesian shifts (Metal, HIP).
template <class Energy>
inline std::pair<ComputeSizes, ComputeOutputs> validate_compute_args(
    const F64& pos, const I32& species, const I32& system, const I32& sender, const I32& receiver, const F64& shifts,
    int64_t n_systems, const Energy& energy, nb::handle forces, nb::handle virial, nb::handle node_energy,
    bool need_forces, bool need_virial, const ComputeChecks& checks) {
  require_positions(pos);
  if (sender.ndim() != 1) throw nb::value_error("sender must have shape [E]");
  const ComputeSizes n = check_compute_sizes(pos.shape(0), sender.shape(0), n_systems, species, system, checks);
  require_shape(receiver, {n.E}, "receiver", "[E]");
  require_shape(shifts, {n.E, 3}, "shifts", "[E, 3]");
  return {n, check_compute_outputs(n, energy, forces, virial, node_energy, need_forces, need_virial, checks)};
}

inline const double* data_or_null(const F64& a) { return a.is_valid() ? a.data() : nullptr; }
inline double* data_or_null(F64& a) { return a.is_valid() ? a.data() : nullptr; }

TM_PREC_BEGIN
inline void bind_engine(nb::module_& m, const char* name) {
  nb::class_<Engine>(m, name)
      .def(nb::init<int, int, int, double>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"))
      .def(
          "add_op",
          [](Engine& e, const std::string& kind, std::vector<int> in, int out,
             std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
            e.add_op(kind, std::move(in), out, to_params(ints, reals));
          })
      .def("set_options",
           [](Engine& e, bool spline, double tol, int64_t budget, double rmin) {
             e.set_options(make_options(spline, tol, budget, rmin));
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &Engine::set_present_elements)
      .def(
          "set_system_inputs",
          [](Engine& e, int64_t S, F64 cells, F64 pbc, F64 charge, F64 spin, F64 field) {
            // polar models: per-system cells [S,3,3], pbc [S,3] (0/1), total charge [S], multiplicity [S],
            // external field [S,3]; an empty array leaves the default (open, neutral, singlet, no field)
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
      .def("set_sh_frame", &Engine::set_sh_frame, nb::arg("yzx"))
      .def_prop_ro("long_range", &Engine::long_range)
      .def("set_input",
           [](Engine& e, int id, F64 a, bool per_system) {
             e.set_input(id, std::vector<double>(a.data(), a.data() + a.size()), per_system);
           },
           nb::arg("id"), nb::arg("values"), nb::arg("per_system") = false)
      .def(
          "set_alchemical_weights",
          [](Engine& e, F64 node_w, F64 edge_w) {
            // alchemical weights: node_w [N] and edge_w [E] in the caller's order; two empty arrays clear them
            if (node_w.ndim() != 1 || edge_w.ndim() != 1)
              throw nb::value_error("node_w and edge_w must be one-dimensional");
            e.set_alchemical_weights(std::vector<double>(node_w.data(), node_w.data() + node_w.size()),
                                     std::vector<double>(edge_w.data(), edge_w.data() + edge_w.size()));
          },
          nb::arg("node_w"), nb::arg("edge_w"))
      .def_prop_ro("alchemical", &Engine::alchemical)
      .def(
          "alchemical_edge_grad",
          [](Engine& e, nb::object out) {
            // dE/dedge_w of the last call with a backward pass, into out [E] (float64, the caller's edge order)
            F64 o = require_output(out, {size_t(e.graph_edges())}, "out", "[E]");
            nb::gil_scoped_release release;
            e.alchemical_edge_grad(o.data());
          },
          nb::arg("out"))
      .def("add_output", &Engine::add_output, nb::arg("id"))
      .def("add_grad_output", &Engine::add_grad_output, nb::arg("id"))
      .def(
          "grad_system_sums",
          [](Engine& e, int id, int64_t S, nb::object out) {
            // sums over each system's atoms of the gradient (kept by add_grad_output) of a node value, into out
            // [S, width] (float64)
            if (S < 0) throw nb::value_error("grad_system_sums: negative system count");
            F64 o = require_output(out, {size_t(S), size_t(e.val(id).width())}, "out", "[S, width]");
            nb::gil_scoped_release release;
            e.grad_system_sums(id, S, o.data());
          },
          nb::arg("id"), nb::arg("n_systems"), nb::arg("out"))
      .def("value_width", [](Engine& e, int id) { return e.val(id).width(); }, nb::arg("id"))
      .def(
          "node_output",
          [](Engine& e, int id, nb::object out, std::vector<int> cols) {
            // an output (add_output) of the last call, written into out [N, width] (float64, user atom order),
            // or its columns cols into out [N, len(cols)]
            const size_t N = e.internal_to_user_nodes().size();
            const size_t w = cols.empty() ? size_t(e.val(id).width()) : cols.size();
            F64 o = require_output(out, {N, w}, "out", "[N, width] or [N, len(cols)]");
            nb::gil_scoped_release release;
            e.node_output(id, o.data(), cols);
          },
          nb::arg("id"), nb::arg("out"), nb::arg("cols") = std::vector<int>())
      // Rows of the caller's arrays in place of whole inputs and outputs, in the feature type (Engine::set_input_rows,
      // node_output_rows): what an engine that updates part of a structure reads and writes
      .def(
          "set_input_rows",
          [](Engine& e, int id, nb::object values, nb::object rows) {
            // node j of the next calls takes row rows[j] of values [m, width], or zeros where rows[j] < 0; the arrays
            // are read during the calls (kept alive here, not copied). None: back to set_input
            if (values.is_none()) return e.set_input_rows(id, nullptr, 0, nullptr, 0);
            using Rows = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
            using Reals = nb::ndarray<const real, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
            auto keep = std::make_shared<std::pair<Reals, Rows>>();
            if (!nb::try_cast(values, keep->first, false) || !nb::try_cast(rows, keep->second, false))
              throw nb::value_error("set_input_rows needs C-contiguous arrays: values [m, width] in the engine's "
                                    "feature type and rows [N] int64");
            const auto& [v, r] = *keep;
            if (int64_t(v.shape(1)) != e.val(id).width()) throw nb::value_error("set_input_rows: wrong width");
            e.set_input_rows(id, v.data(), int64_t(v.shape(0)), r.data(), int64_t(r.size()), keep);
          },
          nb::arg("id"), nb::arg("values").none(), nb::arg("rows").none())
      .def(
          "node_output_rows",
          [](Engine& e, int id, nb::object out, nb::object rows) {
            // an output (add_output) of the last call: node j's row into row rows[j] of out [m, width], skipped where
            // rows[j] < 0
            nb::ndarray<real, nb::ndim<2>, nb::c_contig, nb::device::cpu> o;
            nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> r;
            if (!nb::cast<bool>(out.attr("flags").attr("writeable")) || !nb::try_cast(out, o, false) ||
                !nb::try_cast(rows, r, false))
              throw nb::value_error("node_output_rows needs C-contiguous arrays: a writable out [m, width] in the "
                                    "engine's feature type and rows [N] int64");
            if (int64_t(o.shape(1)) != e.val(id).width() || r.size() != e.internal_to_user_nodes().size())
              throw nb::value_error("node_output_rows: wrong width or number of rows");
            nb::gil_scoped_release release;
            e.node_output_rows(id, o.data(), int64_t(o.shape(0)), r.data());
          },
          nb::arg("id"), nb::arg("out"), nb::arg("rows"))
      .def("set_owned_rows", &Engine::set_owned_rows, nb::arg("n"))
      .def("share_radial", &Engine::share_radial, nb::arg("id"), nb::arg("source"), nb::arg("source_id"),
           nb::keep_alive<1, 3>())
      .def("debug_value",
           [](Engine& e, int id) {
             // (data, grad) of a value, node rows in user order (debugging only)
             Value& v = e.val(id);
             const auto& perm = e.internal_to_user_nodes();
             std::vector<double> d(v.data.size()), g(v.grad.size());
             if (v.kind == Kind::Edge || perm.empty())
               return std::make_pair(std::vector<double>(v.data.begin(), v.data.end()),
                                     std::vector<double>(v.grad.begin(), v.grad.end()));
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
      .def_static(
          "debug_act",
          [](int fn, F64 x, bool vector) {
            // (f(x), f'(x)) of activation fn (ActFn) on x rounded to the feature type, with the vector
            // functions of the activation ops (vector) or the C library's act_f / act_df (testing only).
            // fn = -1: (exp(x), exp(x)) from simd::vexp, or std::exp.
            std::vector<real> xs(x.data(), x.data() + x.size()), f(xs.size()), d(xs.size());
            if (fn == -1) {
              constexpr size_t W = size_t(simd::Vec<real>::W);
              for (size_t i = 0; i < xs.size(); i += W) {
                real t[W] = {}, y[W];
                for (size_t k = 0; k < W && i + k < xs.size(); ++k) t[k] = xs[i + k];
                simd::store(y, simd::vexp<real>(simd::load(t)));
                for (size_t k = 0; k < W && i + k < xs.size(); ++k)
                  f[i + k] = d[i + k] = vector ? y[k] : std::exp(t[k]);
              }
            } else if (vector) act_eval_simd(fn, real(1), xs.data(), f.data(), d.data(), int64_t(xs.size()));
            else act_eval_scalar(fn, real(1), xs.data(), f.data(), d.data(), int64_t(xs.size()));
            return std::make_pair(std::vector<double>(f.begin(), f.end()), std::vector<double>(d.begin(), d.end()));
          },
          nb::arg("fn"), nb::arg("x"), nb::arg("vector") = true)
      .def("debug_radial",
           [](Engine& e, int id, std::vector<double> rs, int s, int t, bool spline) {
             std::vector<double> o, d;
             get_radial(e, id)->debug(rs, s, t, spline, o, d);
             return std::make_pair(o, d);
           })
      .def(
          "set_halo",
          [](Engine& e, const std::vector<int64_t>& send_off, I32 send_rows, const std::vector<int64_t>& recv_off,
             I32 recv_rows, int64_t max_cols, nb::callable callback) {
            // the domain-decomposition halo (Engine::set_halo): callback(reverse, cols, send, recv) gets
            // NumPy views of the engine's buffers ([rows * cols] of the feature type) and fills recv
            if (send_off.empty() || recv_off.size() != send_off.size())
              throw nb::value_error("send_off and recv_off need one prefix offset per peer plus one");
            if (int64_t(send_rows.size()) != send_off.back() || int64_t(recv_rows.size()) != recv_off.back())
              throw nb::value_error("send_rows / recv_rows must have send_off[-1] / recv_off[-1] entries");
            const int64_t ns = send_off.back(), nr = recv_off.back();
            nb::object cb = callback;
            e.set_halo(send_off, send_rows.data(), recv_off, recv_rows.data(), max_cols,
                       [cb, ns, nr](int reverse, int64_t cols, const real* send, real* recv) {
                         nb::gil_scoped_acquire gil;
                         const size_t n_out = size_t((reverse ? nr : ns) * cols);
                         const size_t n_in = size_t((reverse ? ns : nr) * cols);
                         // views of the engine's buffers (an owner with a no-op deleter: without one nanobind
                         // would hand Python a copy, and writes to recv would be lost)
                         nb::capsule keep(recv, [](void*) noexcept {});
                         nb::ndarray<nb::numpy, real, nb::ndim<1>> so(const_cast<real*>(send), {n_out}, keep);
                         nb::ndarray<nb::numpy, real, nb::ndim<1>> ri(recv, {n_in}, keep);
                         cb(reverse, cols, so, ri);
                       });
          },
          nb::arg("send_off"), nb::arg("send_rows"), nb::arg("recv_off"), nb::arg("recv_rows"),
          nb::arg("max_cols"), nb::arg("callback"))
      .def(
          "set_halo_allreduce",
          [](Engine& e, nb::callable callback, bool first) {
            // long-range ops over the domain halo (Engine::set_halo_allreduce): callback(ptr, n) sums n float64
            // values at host address ptr over the ranks in place; the per-k-vector terms count where first is set
            nb::object cb = callback;
            e.set_halo_allreduce(
                [cb](double* p, int64_t n) {
                  nb::gil_scoped_acquire gil;
                  cb(uintptr_t(p), n);
                },
                first);
          },
          nb::arg("callback"), nb::arg("first"))
      .def("clear_halo", &Engine::clear_halo)
      .def_prop_ro("halo_width", &Engine::halo_width)
      .def_prop_ro("owned_rows", &Engine::skipped_ghosts_after)
      .def_prop_ro("spline_error", [](Engine& e) { return e.last_spline_error; })
      .def_prop_ro("notices", [](Engine& e) { return e.notices; })
      .def("release_workspace", &Engine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("memory_report", &Engine::memory_report)
      // shared spline tables (Engine::table_buffers / adopt_tables), for tests: the byte sizes of the read-only table
      // rows, and adopting another engine's rows in place of this engine's own (the other engine must stay alive and
      // must not prepare again while this one reads them; Python keeps it alive)
      .def("_table_bytes",
           [](const Engine& e) {
             const void* p[64];
             size_t n[64];
             const int k = std::min(e.table_buffers(p, n, 64), 64);
             return std::vector<size_t>(n, n + k);
           })
      .def(
          "_adopt_tables_of",
          [](Engine& e, const Engine& src) {
            const void* p[64];
            size_t n[64];
            const int k = std::min(src.table_buffers(p, n, 64), 64);
            return e.adopt_tables(p, n, k);
          },
          nb::arg("src"), nb::keep_alive<1, 2>())
      // per-call time record: set_profiling(True) starts accumulating, profile() returns the sums since
      // the last reset_profile(); TM_PROFILE=1 turns it on as well
      // OpenMP threads of this engine's calls: 0 = at most OMP_NUM_THREADS (the calling thread's count), fewer where
      // the first calls on a graph find that faster (auto_threads)
      .def_prop_rw("num_threads", &Engine::num_threads, &Engine::set_num_threads)
      .def_prop_rw("auto_threads", &Engine::auto_threads, &Engine::set_auto_threads)
      .def_prop_ro("host_threads", &Engine::host_threads)
      .def("add_call_ms", &Engine::add_call_ms, nb::arg("ms"))
      .def("set_profiling", &Engine::set_profiling, nb::arg("on"))
      .def_prop_ro("profiling", &Engine::profiling)
      .def("reset_profile", &Engine::reset_profile)
      // per-atom virials: [N][9] float64 at host address ptr (0: off), written by the calls while set
      .def(
          "set_atom_virial_output",
          [](Engine& e, uintptr_t ptr) { e.set_atom_virial_output(reinterpret_cast<double*>(ptr)); }, nb::arg("ptr"))
      .def("profile",
           [](const Engine& e) {
             const ProfileRecord& P = e.profile();
             nb::dict d, stages;
             d["calls"] = P.calls;
             d["total_ms"] = P.total_ms;
             for (int s = 0; s < ProfileRecord::NStages; ++s) stages[ProfileRecord::stage_name(s)] = P.stage_ms[s];
             d["stages"] = stages;
             const std::vector<std::string> names = e.op_names();
             nb::list ops;
             for (size_t i = 0; i < names.size(); ++i) {
               nb::dict o;
               o["index"] = int64_t(i);
               o["name"] = names[i];
               o["forward_ms"] = i < P.fwd_ms.size() ? P.fwd_ms[i] : 0.0;
               o["backward_ms"] = i < P.bwd_ms.size() ? P.bwd_ms[i] : 0.0;
               ops.append(o);
             }
             d["ops"] = ops;
             nb::list parts;
             for (const auto& [key, ms] : P.part_ms) {
               nb::dict p;
               p["op"] = key.first;
               p["part"] = key.second;
               p["ms"] = ms;
               parts.append(p);
             }
             d["parts"] = parts;
             return d;
           })
      .def_prop_ro("owned_version", &Engine::owned_version)
      .def(
          "prepare_graph",
          [](Engine& e, I32 species, I32 system, I32 sender, I32 receiver, I32 image_shifts, int64_t n_systems,
             int64_t nl_version, nb::object positions) {
            // the engine-owned graph (Engine::prepare_graph): compute may then omit sender/receiver/shifts
            if (species.ndim() != 1 || sender.ndim() != 1)
              throw nb::value_error("species must have shape [N] and sender shape [E]");
            const size_t N = species.shape(0), E = sender.shape(0);
            if (N > size_t(std::numeric_limits<int32_t>::max()) || E > size_t(std::numeric_limits<int32_t>::max()))
              throw nb::value_error("atom and edge counts must fit int32 indices");
            if (n_systems < 0 || n_systems > std::numeric_limits<int32_t>::max())
              throw nb::value_error("n_systems must be a nonnegative int32-sized integer");
            require_shape(system, {N}, "system", "[N]");
            require_shape(receiver, {E}, "receiver", "[E]");
            require_shape(image_shifts, {E, 3}, "image_shifts", "[E, 3]");
            // positions [N, 3] (optional): the spatial node order of this graph (Engine::set_order_positions)
            F64 pos;
            if (!positions.is_none()) {
              pos = nb::cast<F64>(positions);
              require_shape(pos, {N, 3}, "positions", "[N, 3]");
            }
            nb::gil_scoped_release release;
            e.set_order_positions(positions.is_none() ? nullptr : pos.data());
            e.prepare_graph(int64_t(N), int64_t(E), n_systems, species.data(), system.data(), sender.data(),
                            receiver.data(), image_shifts.data(), nl_version);
          },
          nb::arg("species"), nb::arg("system"), nb::arg("sender"), nb::arg("receiver"), nb::arg("image_shifts"),
          nb::arg("n_systems"), nb::arg("nl_version"), nb::arg("positions").none() = nb::none())
      .def("keep_list",
           [](Engine&, I64 numbers, F64 cell, KeptList::Flags pbc, F64 reference, double limit, I32 species,
              I32 system, I32 sender, I32 receiver, F64 shifts, int64_t version, double volume) {
             return KeptList(numbers, cell, pbc, reference, limit, species, system, sender, receiver, shifts, version,
                             volume);
           },
           nb::arg("numbers"), nb::arg("cell"), nb::arg("pbc"), nb::arg("reference"), nb::arg("limit"),
           nb::arg("species"), nb::arg("system"), nb::arg("sender"), nb::arg("receiver"), nb::arg("shifts"),
           nb::arg("version"), nb::arg("volume"))
      .def(
          "compute_kept",
          [](Engine& e, const KeptList& k, nb::handle numbers, nb::handle cell, nb::handle pbc, nb::handle positions,
             F64 forces, nb::object stress) -> nb::object {
            // The energy, with the forces and the stress in their arrays, or None where the list may not hold.
            I64 z;
            F64 c, pos, w;
            KeptList::Flags p;
            const size_t n = k.numbers.size();
            if (!nb::try_cast(numbers, z, false) || !nb::try_cast(cell, c, false) || !nb::try_cast(pbc, p, false) ||
                !nb::try_cast(positions, pos, false) || z.ndim() != 1 || z.size() != n || c.size() != 9 ||
                p.size() != 3 || pos.ndim() != 2 || pos.size() != 3 * n || pos.shape(0) != n ||
                (reinterpret_cast<uintptr_t>(z.data()) | reinterpret_cast<uintptr_t>(c.data()) |
                 reinterpret_cast<uintptr_t>(pos.data())) % alignof(double) ||
                !k.holds(z.data(), c.data(), p.data(), pos.data()))
              return nb::none();
            require_shape(forces, {n, 3}, "forces", "[N, 3]");
            if (!stress.is_none()) {
              w = nb::cast<F64>(stress, false);
              require_shape(w, {3, 3}, "stress", "[3, 3]");
            }
            double energy = 0, virial[9] = {};
            {
              nb::gil_scoped_release release;
              e.set_image_cells(nullptr);
              e.compute(int64_t(n), int64_t(k.sender.size()), 1, pos.data(), k.species.data(), k.system.data(),
                        k.sender.data(), k.receiver.data(), k.shifts.data(), k.version, true, w.is_valid(), &energy,
                        forces.data(), w.is_valid() ? virial : nullptr, nullptr);
            }
            for (int i = 0; w.is_valid() && i < 9; ++i) w.data()[i] = k.volume ? virial[i] / k.volume : 0.;
            return nb::float_(energy);
          },
          nb::arg("list"), nb::arg("numbers"), nb::arg("cell"), nb::arg("pbc"), nb::arg("positions"),
          nb::arg("forces").noconvert(), nb::arg("stress").none())
      .def(
          "compute",
          [](Engine& e, F64 pos, I32 species, I32 system, nb::object sender_o, nb::object receiver_o,
             nb::object shifts_o, int64_t n_systems, int64_t nl_version, bool need_forces, bool need_virial,
             F64 energy, nb::object forces, nb::object virial, nb::object node_energy, nb::object cells_o) {
            require_positions(pos);
            // sender = receiver = shifts = None: the graph prepare_graph built (cells form the shifts);
            // shifts float64 [E,3] Cartesian, or int32 [E,3] image indices with cells
            const bool owned = sender_o.is_none() && receiver_o.is_none() && shifts_o.is_none();
            if (!owned && (sender_o.is_none() || receiver_o.is_none() || shifts_o.is_none()))
              throw nb::value_error("pass sender, receiver and shifts, or none of them (after prepare_graph)");
            I32 sender, receiver, ishifts;
            F64 shifts, cells;
            if (!owned) {
              sender = nb::cast<I32>(sender_o);
              receiver = nb::cast<I32>(receiver_o);
              // cells given: the shifts are image indices (any integer dtype or layout is converted to
              // contiguous int32); no cells: Cartesian float64 (other float dtypes converted). An integer
              // array is never read as Cartesian shifts, nor a float array as image indices.
              bool is_int = false;
              if (!nb::try_cast(shifts_o, shifts, /*convert=*/false)) {
                if (nb::try_cast(shifts_o, ishifts, false)) {
                  is_int = true;
                } else {
                  nb::ndarray<> any;
                  if (nb::try_cast(shifts_o, any, false)) {
                    const auto code = any.dtype().code;
                    is_int = code == uint8_t(nb::dlpack::dtype_code::Int) ||
                             code == uint8_t(nb::dlpack::dtype_code::UInt) ||
                             code == uint8_t(nb::dlpack::dtype_code::Bool);
                  }
                  if (is_int) ishifts = nb::cast<I32>(shifts_o);
                  else shifts = nb::cast<F64>(shifts_o);
                }
              }
              if (is_int && cells_o.is_none())
                throw nb::value_error("integer image shifts need cells [S, 3, 3]");
              if (!is_int && !cells_o.is_none())
                throw nb::value_error("cells= is given with float shifts: pass integer image indices with cells, "
                                      "or Cartesian float64 shifts without cells");
              if (sender.ndim() != 1) throw nb::value_error("sender must have shape [E]");
            }
            const ComputeChecks checks{EdgeLimit::Int64Coords};
            const ComputeSizes n = check_compute_sizes(pos.shape(0), owned ? size_t(e.graph_edges()) : sender.shape(0),
                                                       n_systems, species, system, checks);
            const size_t N = n.N, E = n.E, S = n.S;
            if (!owned) {
              require_shape(receiver, {E}, "receiver", "[E]");
              if (shifts.is_valid()) require_shape(shifts, {E, 3}, "shifts", "[E, 3]");
              else require_shape(ishifts, {E, 3}, "shifts", "[E, 3]");
            }
            const bool need_cells = owned || ishifts.is_valid();
            if (need_cells) {
              if (cells_o.is_none()) throw nb::value_error("integer image shifts need cells [S, 3, 3]");
              cells = nb::cast<F64>(cells_o);
              require_shape(cells, {S, 3, 3}, "cells", "[S, 3, 3]");
            }
            ComputeOutputs out =
                check_compute_outputs(n, energy, forces, virial, node_energy, need_forces, need_virial, checks);
            nb::gil_scoped_release release;
            struct CellsGuard {  // the cells are valid for this call only
              Engine& e;
              ~CellsGuard() { e.set_image_cells(nullptr); }
            } guard{e};
            e.set_image_cells(need_cells ? cells.data() : nullptr);
            double* fo = data_or_null(out.forces);
            double* vo = data_or_null(out.virial);
            double* no = data_or_null(out.node_energy);
            if (owned)
              e.compute(int64_t(N), int64_t(E), n_systems, pos.data(), species.data(), system.data(), nullptr,
                        nullptr, nullptr, nl_version, need_forces, need_virial, energy.data(), fo, vo, no);
            else if (ishifts.is_valid())
              e.compute_images(int64_t(N), int64_t(E), n_systems, pos.data(), species.data(), system.data(),
                               sender.data(), receiver.data(), ishifts.data(), nl_version, need_forces,
                               need_virial, energy.data(), fo, vo, no);
            else
              e.compute(int64_t(N), int64_t(E), n_systems, pos.data(), species.data(), system.data(),
                        sender.data(), receiver.data(), shifts.data(), nl_version, need_forces, need_virial,
                        energy.data(), fo, vo, no);
          },
          nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender").none(),
          nb::arg("receiver").none(), nb::arg("shifts").none(), nb::arg("n_systems"), nb::arg("nl_version"),
          nb::arg("need_forces"), nb::arg("need_virial"), nb::arg("energy").noconvert(),
          nb::arg("forces").none(), nb::arg("virial").none(), nb::arg("node_energy").none(),
          nb::arg("cells").none() = nb::none());
}
TM_PREC_END

}  // namespace turbomace

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "turbomace/hip_runtime.hpp"
#include "turbomace/hip_native_md.hpp"
#include "md_args_binding.hpp"
#include "turbomace_build_info.h"
#include "../src/hip/hip_errors.hpp"
#include "../src/hip/hip_memory.hpp"
#include "../src/hip/hip_neighbors.hpp"

// Read by turbomace version even when the host cannot load the ROCm libraries.
extern "C" __attribute__((visibility("default"), used)) const char tm_hip_build_info_marker[] =
    "TURBOMACE_BUILD_INFO_BEGIN" TM_BUILD_INFO_JSON "TURBOMACE_BUILD_INFO_END";

namespace nb = nanobind;
namespace hip = turbomace::hip_backend;
void bind_hip_engines(nb::module_& m);
#ifdef TURBOMACE_HIP_DISPERSION
void bind_dispersion(nb::module_& m);
static constexpr bool has_dispersion = true;
#else
static constexpr bool has_dispersion = false;
#endif

NB_MODULE(_hip, m) {
  m.doc() = "Experimental AMD HIP generic inference; qualified targets are listed in docs/accuracy.md.";
  m.attr("has_inference") = true;
  m.attr("has_receiver_tiling") = true;
  m.attr("has_tile_keep_replay") = true;
  m.attr("has_lazy_tile_lists") = true;
  m.attr("resident_api_version") = 1;
  m.attr("has_resident") = true;
  m.attr("has_prepared_graph") = true;
  m.attr("has_experimental_regen") = true;
  m.attr("has_caller_streams") = true;
  nb::exception<turbomace::hip_detail::OutOfMemory>(m, "OutOfMemoryError", PyExc_RuntimeError);
  bind_hip_engines(m);
#ifdef TURBOMACE_HIP_DISPERSION
  bind_dispersion(m);
#endif
  m.attr("has_experimental_dispersion") = has_dispersion;
  m.attr("has_experimental_md") = true;
  turbomace::bind_md_pre_args<turbomace::HipMdPreArgs>(m);
  m.def("md_pre", &turbomace::hip_md_pre);
  m.def("md_pre_split", &turbomace::hip_md_pre_split);
  m.def("md_post", &turbomace::hip_md_post);
  m.def("md_begin", &turbomace::hip_md_begin);
  m.def("md_com", &turbomace::hip_md_com);
  m.def("md_com_split", &turbomace::hip_md_com_split);
  m.def("md_flags", &turbomace::hip_md_flags);
  m.def("md_status", &turbomace::hip_md_status);
  m.def("md_twice_ke", &turbomace::hip_md_twice_ke);
  m.def("md_sum", &turbomace::hip_md_sum);
  m.def("md_log", &turbomace::hip_md_log);
  m.def("_md_stretch", &turbomace::hip_md_stretch);
  m.def("_hip_cv_images", &turbomace::hip_cv_images);
  m.def("_hip_cv_rotation", &turbomace::hip_cv_rotation);
  m.attr("has_experimental_halo") = true;
  m.attr("has_experimental_neighbors") = true;
  m.def("_nl_assign", &turbomace::hip_detail::neighbor_assign, nb::call_guard<nb::gil_scoped_release>());
  m.def("_nl_pairs", &turbomace::hip_detail::neighbor_pairs<false>, nb::call_guard<nb::gil_scoped_release>());
  m.def("_nl_receiver_counts", &turbomace::hip_detail::neighbor_pairs<true>, nb::call_guard<nb::gil_scoped_release>());
  m.def("build_info", [] {
    nb::dict info;
    info["backend"] = "hip";
    info["has_inference"] = true;
    info["has_receiver_tiling"] = true;
    info["has_tile_keep_replay"] = true;
    info["has_lazy_tile_lists"] = true;
    info["resident_api_version"] = 1;
    info["has_resident"] = true;
    info["has_prepared_graph"] = true;
    info["has_experimental_regen"] = true;
    info["has_experimental_dispersion"] = has_dispersion;
    info["has_experimental_neighbors"] = true;
    info["has_caller_streams"] = true;
    info["compiled_hip_version"] = hip::compiled_hip_version();
    info["architectures"] = TM_HIP_TARGETS;
    info["fp64_feature_bytes"] = hip::fp64_feature_bytes();
    info["fp32_feature_bytes"] = hip::fp32_feature_bytes();
    info["memory_accounting"] = turbomace::hip_detail::memory_scope;
    info["memory_exclusions"] = turbomace::hip_detail::memory_exclusions;
    return info;
  });
  m.def("device_count", &hip::device_count, nb::call_guard<nb::gil_scoped_release>());
  m.def("check_device", &hip::check_device, nb::arg("index"), nb::call_guard<nb::gil_scoped_release>());
  m.def("runtime_version", &hip::runtime_version, nb::call_guard<nb::gil_scoped_release>());
  m.def("mem_get_info", [](int index) {
    hip::MemoryInfo info;
    {
      nb::gil_scoped_release release;
      info = hip::mem_get_info(index);
    }
    return nb::make_tuple(info.free, info.total);
  }, nb::arg("index") = 0);
  m.def("memory_stats", [](int device) {
    const auto stats = turbomace::hip_detail::memory_stats(device);
    nb::dict result;
    result["current_bytes"] = stats.current_bytes;
    result["peak_bytes"] = stats.peak_bytes;
    result["scope"] = turbomace::hip_detail::memory_scope;
    result["exclusions"] = turbomace::hip_detail::memory_exclusions;
    result["failed_frees"] = "remain counted until process exit";
    return result;
  }, nb::arg("device") = 0);
  m.def("reset_peak_memory_stats", &turbomace::hip_detail::reset_peak_memory_stats, nb::arg("device") = 0);
  m.def("pci_bus_id", &hip::pci_bus_id, nb::arg("index") = 0, nb::call_guard<nb::gil_scoped_release>());
  m.def("device_info", [](int index) {
    hip::DeviceInfo device;
    {
      nb::gil_scoped_release release;
      device = hip::device_info(index);
    }
    nb::dict info;
    info["index"] = device.index;
    info["name"] = device.name;
    info["architecture"] = device.architecture;
    info["wave_size"] = device.wave_size;
    info["total_memory"] = device.total_memory;
    return info;
  }, nb::arg("index") = 0);
}

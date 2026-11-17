#pragma once
// Metal backend (Apple GPUs; implementation in cpp/src/metal/). Apple GPUs have no float64, so node
// features, activations and gradients are float32 on the GPU. Geometry, spline-row location, energy sums,
// forces and the virial stay float64 on the host (unified memory: no copies). The interface is the one of
// the CPU Engine: host pointers in, host pointers out.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"

namespace turbomace {

struct MetalEngineImpl;

// A region of an existing MTLBuffer (for example the storage of a torch MPS tensor): the buffer handle
// as an integer and a byte offset. Nothing is retained beyond the call.
struct MetalBufferRef {
  uintptr_t handle = 0;
  size_t offset = 0;
};

class MetalEngine {
 public:
  MetalEngine(int n_values, int n_elements, int sh_lmax, double r_max, int device);
  ~MetalEngine();
  MetalEngine(const MetalEngine&) = delete;
  MetalEngine& operator=(const MetalEngine&) = delete;

  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p);
  void set_options(const Options& o);
  void set_present_elements(const std::vector<int32_t>& els);
  double spline_error() const;
  std::vector<std::string> notices() const;  // fallbacks taken (see TurboMACEWarning)
  // per-atom inputs (user order) for node_input ops, keyed by value id
  void set_input(int value_id, const std::vector<double>& v);
  std::string device_name() const;

  // Long-range (polar) models, as on the CPU Engine: per-system inputs for the next calls (cells [S,3,3],
  // pbc [S,3] as 0/1, total charge [S], spin multiplicity [S], external field [S,3]; null takes the default),
  // the harmonics frame (y, z, x) of mace's PolarMACE, and node values read back after a call (add_output,
  // node_output: out [N, width] or [N, cols.size()], float64, user atom order).
  void set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                         const double* spin, const double* field);
  void set_sh_frame(bool yzx);
  void add_output(int value_id);
  int64_t value_width(int value_id) const;
  void node_output(int value_id, double* out, const std::vector<int>& cols = {}) const;
  int64_t n_nodes() const;  // atoms of the last call
  bool outputs_ready() const;  // the last call completed (node_output can read it)

  // positions [N,3], shifts [E,3] float64; outputs energy [S], forces [N,3], virial [S,3,3]
  // (sym sum vec (x) dE/dvec), node_energy [N] (nullable), all float64 in user atom order.
  void compute(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
               const int32_t* system, const int32_t* sender, const int32_t* receiver,
               const double* shifts, int64_t nl_version, bool need_forces, bool need_virial,
               double* energy, double* forces, double* virial, double* node_energy);

  // Zero-copy entry point: every array is float32 / int32 and lives in a Metal buffer of the engine's
  // device (torch MPS tensors). Geometry, forces and the virial are computed on the GPU in float32 (energy
  // sums are compensated). The caller must have synchronised the producers of the inputs first.
  // positions [N,3], shifts [E,3] f32; species/system [N], sender/receiver [E] i32;
  // energy [S], forces [N,3], virial [S,3,3], node_energy [N] f32 (unset handle = not wanted).
  void compute_device(int64_t N, int64_t E, int64_t S, MetalBufferRef positions, MetalBufferRef species,
                      MetalBufferRef system, MetalBufferRef sender, MetalBufferRef receiver,
                      MetalBufferRef shifts, int64_t nl_version, bool need_forces, bool need_virial,
                      MetalBufferRef energy, MetalBufferRef forces, MetalBufferRef virial,
                      MetalBufferRef node_energy);

  static std::vector<std::string> list_devices();

 private:
  std::unique_ptr<MetalEngineImpl> impl;
};

}  // namespace turbomace

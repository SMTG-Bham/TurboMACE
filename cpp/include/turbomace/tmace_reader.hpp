// Native reader of .tmace files: the safetensors container written by turbomace.Program.save and the
// canonical lowering of its ops to engine add_op calls. Both Python and C++ hosts use this lowering; the
// LAMMPS pair style reads files without Python.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "turbomace/engine.hpp"

namespace turbomace::tmace {

// Contiguous host arrays. Exactly one of f/i is populated (empty arrays may have null data).
// File decoding and Python dtype conversion supply the same two types.
struct TensorView {
  const double* f = nullptr;
  const int64_t* i = nullptr;
  size_t size = 0;
  std::vector<int64_t> shape;
  bool is_int = false;
};

struct OpCall {
  std::string kind;
  std::vector<int> in;
  int out = -1;
  Params params;
  // The borrowed entry point defers tensor copies until engine construction reaches this op. Attribute
  // Params are always owned, including every field inspected or rewritten by fusion.
  struct Weight { TensorView view; bool integer; std::string source; };
  std::map<std::string, Weight> weights;
};

// A lowered program: construct an engine with (n_values, n_elements, sh_lmax, r_max), then add_op each call.
struct Lowered {
  int n_values = 0;
  int n_elements = 0;
  int sh_lmax = 0;
  double r_max = 0.0;
  std::vector<int> atomic_numbers;  // per model species
  bool node_inputs = false;         // the model reads per-atom input features (node_input ops)
  bool multi_head = false;          // the model has several heads (meta program_heads or heads: fold_linears skips it)
  bool long_range = false;          // polar model: long-range ops that need cells, pbc, charge, spin, field
  bool field_model = false;         // MACEField model: a field_input op reads the external field
  bool les = false;                 // MACELES: an lr_les op reads the cells and pbc (not long_range: no charge)
  bool sh_yzx = false;              // edge harmonics of (y, z, x) (meta sh_frame "yzx", PolarMACE); add_ops sets it
  std::vector<std::pair<std::string, int>> value_ids;  // names in first-appearance order, including aliases
  std::vector<OpCall> ops;
};

// The regular entry points return owned Params; their input views need only survive lower().
Lowered lower(const std::string& program_json, const std::map<std::string, TensorView>& tensors, bool fuse);
// A lazy source can normalize a referenced tensor to its requested type only when the canonical builder
// needs it. The view must stay alive for the duration of lower(); true requests integer parameters.
using TensorLookup = std::function<TensorView(const std::string&, bool)>;
Lowered lower(const std::string& program_json, const TensorLookup& tensor, bool fuse);

// The Python capsule retains normalized arrays by source name/type and passes those same objects to
// add_op. Other callers must keep tensor views alive until materialize() copies them into owned Params.
Lowered lower_borrowed(const std::string& program_json, const TensorLookup& tensor, bool fuse);
void materialize(OpCall& op);
void materialize(Lowered& lowered);

// Rewrite calls and ordered value ids in place. The caller decides policy: explicit Python fuse=True must
// override TM_NL_FUSE, while read() uses the environment default.
void fuse_nl_gate(Lowered& lowered);

// Compose chains of linear maps (#771): a species embedding's linear into the table, a linear through a following
// node_div into the next linear, a plain linear into the linears that read it, and a narrowing linear through a
// residual add into both arms. Results change at rounding level only. The CPU hosts call it; the CUDA engine
// makes the same compositions itself (TM_LIN_EMBED, TM_LIN_COMPOSE[_DIV], TM_FUSE) and is given the ops as
// exported. Programs with polar, field, MACELES or node-input ops are left as they are.
void fold_linears(Lowered& lowered);
// TM_LIN_FOLD=0 disables it; on otherwise.
bool default_lin_fold();

// For CPU (before fold_linears) and CUDA engines: leave out the angular components of a last layer whose weights all
// round to zero in float32, as in MACE-MP-0 small and medium, and with flush, for fp64, set all other such weights to
// zero (a CPU computes slowly with the subnormal products that they give). The Python loader does the same
// (turbomace._zero_projection, which has the conditions and the reasons). Energies, forces and virials change by far
// less than the rounding (docs/guide/compute.md links the proof). An fp64 model with factors so large that they could
// undo such a weight stays as it is. TM_ZERO_PROJECTION=0: nothing changes, TM_FLUSH_SUBNORMAL=0: the weights that stay
// are kept as stored.
void drop_dead_weights(Lowered& lowered, bool fp64, bool flush = true);

// Read and lower a .tmace file. Throws std::runtime_error on a malformed file, a newer format version or an
// op kind this reader does not know. A non-null head selects one set of readouts before lowering;
// an empty string selects the file's default. With nullptr the complete program is preserved.
Lowered read(const std::string& path);
Lowered read(const std::string& path, const char* head);

template <class Engine>
void add_ops(Engine& e, const Lowered& L) {
  if (L.sh_yzx) e.set_sh_frame(true);  // before the ops: PolarMACE's harmonics frame
  for (const auto& op : L.ops) e.add_op(op.kind, op.in, op.out, op.params);
}

}  // namespace turbomace::tmace

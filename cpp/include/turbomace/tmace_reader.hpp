// Native reader of .tmace files (#40): the safetensors container written by turbomace.Program.save and the
// lowering of its ops to engine add_op calls, the same as turbomace.model.lower in Python. It lets a C++ host
// (the LAMMPS pair style) build an engine without Python.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"

namespace turbomace::tmace {

struct OpCall {
  std::string kind;
  std::vector<int> in;
  int out = -1;
  Params params;
};

// A lowered program: construct an engine with (n_values, n_elements, sh_lmax, r_max), then add_op each call.
struct Lowered {
  int n_values = 0;
  int n_elements = 0;
  int sh_lmax = 0;
  double r_max = 0.0;
  std::vector<int> atomic_numbers;  // per model species
  bool node_inputs = false;         // the model reads per-atom input features (node_input ops)
  std::vector<OpCall> ops;
};

// Read and lower a .tmace file. Throws std::runtime_error on a malformed file, a newer format version or an
// op kind this reader does not know.
Lowered read(const std::string& path);

template <class Engine>
void add_ops(Engine& e, const Lowered& L) {
  for (const auto& op : L.ops) e.add_op(op.kind, op.in, op.out, op.params);
}

}  // namespace turbomace::tmace

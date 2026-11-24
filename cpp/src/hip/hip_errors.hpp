#pragma once

#include <stdexcept>

namespace turbomace::hip_detail {

struct RuntimeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct OutOfMemory : RuntimeError {
  using RuntimeError::RuntimeError;
};

// A sticky error that lost the process's GPU context (the CUDA engine's cuda_detail::ContextLost, which the generated
// engine names hip_detail::ContextLost, #490).
struct ContextLost : RuntimeError {
  using RuntimeError::RuntimeError;
};

}  // namespace turbomace::hip_detail

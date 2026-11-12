#pragma once

#include <stdexcept>

namespace turbomace::hip_detail {

struct RuntimeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct OutOfMemory : RuntimeError {
  using RuntimeError::RuntimeError;
};

}  // namespace turbomace::hip_detail

// Environment switches of the host dispersion paths (one parsing rule per kind of variable).
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vanderfast::env {

// On when the variable is set, non-empty and not exactly "0" (the engines' TM_PROFILE rule).
inline bool flag(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// A whole non-negative decimal number from the environment; false when the variable is unset or empty.
// Any other text throws std::invalid_argument("<name> must be <what>").
inline bool count(const char* name, unsigned long long& value, const char* what = "a nonnegative integer") {
  const char* text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') return false;
  char* end = nullptr;
  value = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || text[0] == '-') {
    throw std::invalid_argument(std::string(name) + " must be " + what);
  }
  return true;
}

}  // namespace vanderfast::env

#pragma once
// Boolean environment switches (TM_PROFILE, TM_DEBUG): on when the variable is set, non-empty and
// not "0". One definition for the CPU and CUDA backends so both behave identically.
#include <cstdlib>
#include <string>

namespace turbomace {

inline bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::string(v) != "0";
}

}  // namespace turbomace

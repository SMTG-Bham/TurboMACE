#pragma once
// Boolean environment switches (TM_PROFILE, TM_DEBUG): on when the variable is set, non-empty and
// not "0". One definition for the CPU and CUDA backends so both behave identically.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace turbomace {

inline bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::string(v) != "0";
}

// TM_PROFILE: one "mark <CLOCK_MONOTONIC seconds> <what>" line on standard error (the clock of Python's
// time.monotonic(), so a script can place the C++ phases of a first call on its own timeline).
inline void prof_mark(const std::string& what) {
  if (!env_flag("TM_PROFILE")) return;
  fprintf(stderr, "mark %.3f %s\n",
          std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), what.c_str());
}

}  // namespace turbomace

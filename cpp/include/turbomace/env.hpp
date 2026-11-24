#pragma once
// Environment switches, one definition for every backend so that each kind of switch parses the same way.
// Every helper reads the variable on each call; a switch read once per process caches the result at the call
// site (static const bool on = env_on("TM_X");), and one that tests or A/B runs change at run time calls the
// helper each time.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace turbomace {

// Default-off switch (TM_PROFILE, TM_DEBUG): on when the variable is set, non-empty and not "0".
inline bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::string(v) != "0";
}

// Default-on switch: off only when the variable is exactly "0" (unset, empty or any other value: on).
inline bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return !(v && std::string(v) == "0");
}

// Default-on switch with prefix semantics: off when the value starts with '0' ("0", "00", "0x": off; empty: on).
// Kept apart from env_on because the two differ for values such as "00".
inline bool env_on_prefix(const char* name) {
  const char* v = std::getenv(name);
  return !(v && v[0] == '0');
}

// Integer setting: dflt when unset or empty, else std::atoll of the value (no validation; "x" reads as 0).
inline long long env_int(const char* name, long long dflt) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoll(v) : dflt;
}

// TM_PROFILE: one "mark <CLOCK_MONOTONIC seconds> <what>" line on standard error (the clock of Python's
// time.monotonic(), so a script can place the C++ phases of a first call on its own timeline).
inline void prof_mark(const std::string& what) {
  if (!env_flag("TM_PROFILE")) return;
  fprintf(stderr, "mark %.3f %s\n",
          std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), what.c_str());
}

}  // namespace turbomace

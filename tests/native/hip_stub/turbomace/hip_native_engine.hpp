// Host boundary test stand-in. No GPU engine is declared or implemented here.
#pragma once

#ifdef TM_TEST_HIP_LAMMPS
#include "turbomace/engine.hpp"
#else
namespace turbomace {
struct Params {};
struct Options {};
}  // namespace turbomace
#endif

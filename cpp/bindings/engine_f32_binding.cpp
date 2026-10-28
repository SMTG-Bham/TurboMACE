// Binding of the float32-feature CPU engine (turbomace::f32::Engine).
#define TM_CPU_F32
#include "engine_binding.hpp"

void bind_engine_f32(nb::module_& m) { turbomace::f32::bind_engine(m, "EngineF32"); }

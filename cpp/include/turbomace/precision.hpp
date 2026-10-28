#pragma once
// Feature precision of the CPU engine. Every CPU translation unit is compiled twice: once as is
// (float64 features, namespace turbomace) and once through a *_f32.cpp twin that defines
// TM_CPU_F32 first (float32 features, namespace turbomace::f32). Types that do not depend on the
// feature type (Irreps, Params, Options, Graph, ...) stay in turbomace and are shared. Geometry,
// outputs, spline-table construction and weight preparation are float64 in both builds.
#ifdef TM_CPU_F32
#define TM_PREC_BEGIN namespace f32 {
#define TM_PREC_END }
#else
#define TM_PREC_BEGIN
#define TM_PREC_END
#endif

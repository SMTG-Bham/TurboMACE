#pragma once
// W numbers of type T as one value, for the generated functions of sph_harm_gen.hpp on W edges at a time. The compiler
// maps the operations to the vectors of the build. Every edge takes the same operations in any lane, so its numbers do
// not depend on the edges next to it.
#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define TM_LANES 1
namespace turbomace {
template <class T, int W>
struct Lanes {
  typedef T vec __attribute__((vector_size(W * sizeof(T))));
  typedef T mem __attribute__((vector_size(W * sizeof(T)), aligned(sizeof(T)), may_alias));
  vec v;
  Lanes() = default;
  explicit __attribute__((always_inline)) Lanes(double c) : v(vec{} + T(c)) {}
  static __attribute__((always_inline)) inline Lanes load(const T* p) {
    Lanes r;
    r.v = *reinterpret_cast<const mem*>(p);
    return r;
  }
  __attribute__((always_inline)) inline void store(T* p) const { *reinterpret_cast<mem*>(p) = v; }
  __attribute__((always_inline)) inline Lanes& operator+=(const Lanes& b) { return v += b.v, *this; }
#define TM_LANES_OP(op)                                                                               \
  friend __attribute__((always_inline)) inline Lanes operator op(const Lanes& a, const Lanes& b) {    \
    Lanes r;                                                                                          \
    r.v = a.v op b.v;                                                                                 \
    return r;                                                                                         \
  }
  TM_LANES_OP(+) TM_LANES_OP(-) TM_LANES_OP(*) TM_LANES_OP(/)
#undef TM_LANES_OP
};
}  // namespace turbomace
#endif

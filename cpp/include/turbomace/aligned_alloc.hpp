#pragma once
// Allocator for the CPU engine's large buffers (#297): 64-byte aligned (cache-line and vector-load aligned), and
// optionally non-initialising (resize leaves the values uninitialised).
//   TM_ALIGN=0      plain operator new (16-byte aligned with glibc), the previous behaviour (A/B)
// Only addresses change, never values. (madvise(MADV_HUGEPAGE) on 2 MiB aligned blocks was measured and not kept:
// see TODO.md.)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <utility>

namespace turbomace {

namespace detail {
inline bool env_on(const char* name, bool dflt) {
  const char* v = std::getenv(name);
  if (!v || !*v) return dflt;
  return !(v[0] == '0' && v[1] == 0);
}
inline bool align_enabled() {
  static const bool on = env_on("TM_ALIGN", true);
  return on;
}
constexpr size_t kAlign = 64;
inline void* alloc_bytes(size_t bytes) {
  return align_enabled() ? ::operator new(bytes, std::align_val_t(kAlign)) : ::operator new(bytes);
}
// allocate and deallocate must agree on the form; TM_ALIGN is read once per process
inline void free_bytes(void* p) noexcept {
  if (align_enabled())
    ::operator delete(p, std::align_val_t(kAlign));
  else
    ::operator delete(p);
}
}  // namespace detail

template <class T, bool NoInit = false>
struct AlignedAlloc {
  using value_type = T;
  template <class U>
  struct rebind {
    using other = AlignedAlloc<U, NoInit>;
  };
  AlignedAlloc() = default;
  template <class U>
  AlignedAlloc(const AlignedAlloc<U, NoInit>&) noexcept {}
  T* allocate(size_t n) { return static_cast<T*>(detail::alloc_bytes(n * sizeof(T))); }
  void deallocate(T* p, size_t) noexcept { detail::free_bytes(p); }
  template <class U>
  void construct(U* p) noexcept(noexcept(U())) {
    if constexpr (NoInit)
      ::new (static_cast<void*>(p)) U;
    else
      ::new (static_cast<void*>(p)) U();
  }
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
  }
  template <class U>
  bool operator==(const AlignedAlloc<U, NoInit>&) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const AlignedAlloc<U, NoInit>&) const noexcept {
    return false;
  }
};
}  // namespace turbomace

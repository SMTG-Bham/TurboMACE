// The CPU engines of libturbomace_lammps by instruction set (#513): the portable build linked here, or an ISA variant
// beside this library (libturbomace_lammps_v4.so, libturbomace_lammps_v3.so), chosen once at the first CPU load as
// turbomace/_isa.py chooses the Python package's _core modules: the newest this CPU supports, or TM_ISA=base|v3|v4.
// A variant that is not there, not supported by the CPU or not loadable falls back (with a warning on stderr when
// TM_ISA asked for it, or when a present library fails to load).
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#include "lammps_cpu.hpp"

#if defined(TM_LAMMPS_ISA_VARIANTS) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_WIN32)
#define TM_HAVE_VARIANTS 1
#include <cpuid.h>
#include <dlfcn.h>
#include <sys/stat.h>
#endif

namespace {

const TmCpuTable kBase = TM_CPU_TABLE_INIT;
const TmCpuTable* g_table = nullptr;
std::string g_name;

const char* base_name() {
#if defined(TM_LAMMPS_MARCH_NAME)
  return "-march=" TM_LAMMPS_MARCH_NAME;
#elif defined(__x86_64__) || defined(_M_X64)
  return "x86-64 portable";
#elif defined(__aarch64__) || defined(__arm64__)
  return "arm64";
#else
  return "";
#endif
}

#ifdef TM_HAVE_VARIANTS
// x86-64-v3 / -v4 as the psABI levels define them (the flags turbomace/_isa.py checks), with the OS saving the
// AVX (and AVX-512) state
bool cpu_supports(const std::string& isa) {
  unsigned a, b, c, d;
  if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
  const bool fma = c & (1u << 12), movbe = c & (1u << 22), osxsave = c & (1u << 27), avx = c & (1u << 28),
             f16c = c & (1u << 29);
  if (!(fma && movbe && osxsave && avx && f16c)) return false;
  unsigned xlo, xhi;
  __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
  if ((xlo & 0x6u) != 0x6u) return false;  // SSE and AVX state
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
  const bool bmi1 = b & (1u << 3), avx2 = b & (1u << 5), bmi2 = b & (1u << 8);
  unsigned e1a, e1b, e1c, e1d;
  const bool lzcnt = __get_cpuid(0x80000001u, &e1a, &e1b, &e1c, &e1d) && (e1c & (1u << 5));
  if (!(bmi1 && avx2 && bmi2 && lzcnt)) return false;
  if (isa == "v3") return true;
  const bool f = b & (1u << 16), dq = b & (1u << 17), cd = b & (1u << 28), bw = b & (1u << 30), vl = b & (1u << 31);
  return f && dq && cd && bw && vl && (xlo & 0xe0u) == 0xe0u;  // opmask, ZMM upper halves, ZMM16-31 state
}

std::string own_dir() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&tm_cpu_isa_name), &info) || !info.dli_fname) return "";
  std::string p = info.dli_fname;
  const size_t k = p.rfind('/');
  return k == std::string::npos ? std::string(".") : p.substr(0, k);
}

const TmCpuTable* load_variant(const std::string& isa, bool forced) {
  const std::string path = own_dir() + "/libturbomace_lammps_" + isa + ".so";
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) {
    if (forced) std::fprintf(stderr, "TurboMACE: TM_ISA=%s: %s is not there (the library was built without it)\n",
                             isa.c_str(), path.c_str());
    return nullptr;
  }
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::fprintf(stderr, "TurboMACE: %s did not load (%s); using the next CPU engine build\n", path.c_str(),
                 dlerror());
    return nullptr;
  }
  using Fn = const TmCpuTable* (*)();
  auto fn = reinterpret_cast<Fn>(dlsym(h, "turbomace_lammps_cpu_table"));
  const TmCpuTable* t = fn ? fn() : nullptr;
  if (!t || t->version != TM_CPU_TABLE_VERSION || t->state_size != sizeof(TmLammpsCpu)) {
    std::fprintf(stderr, "TurboMACE: %s is from another build of libturbomace_lammps; using the next CPU engine "
                 "build\n", path.c_str());
    return nullptr;
  }
  return t;
}
#endif

void choose() {
  g_table = &kBase;
  g_name = base_name();
#ifdef TM_HAVE_VARIANTS
  std::string choice = "auto";
  if (const char* v = std::getenv("TM_ISA"); v && *v) {
    choice = v;
    for (char& ch : choice) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (choice != "auto" && choice != "base" && choice != "v3" && choice != "v4") {
    std::fprintf(stderr, "TurboMACE: TM_ISA must be one of auto, base, v3, v4 (not %s); using auto\n", choice.c_str());
    choice = "auto";
  }
  const bool forced = choice != "auto";
  const char* order_auto[] = {"v4", "v3"};
  const std::string one[] = {choice};
  for (const std::string isa : forced ? std::vector<std::string>(one, one + 1)
                                      : std::vector<std::string>(order_auto, order_auto + 2)) {
    if (isa == "base") break;
    if (!cpu_supports(isa)) {
      if (forced) std::fprintf(stderr, "TurboMACE: TM_ISA=%s was requested but this CPU does not support it; using "
                               "the portable build\n", isa.c_str());
      continue;
    }
    if (const TmCpuTable* t = load_variant(isa, forced)) {
      g_table = t;
      g_name = "x86-64-" + isa;
      return;
    }
  }
#endif
}

std::once_flag g_once;

}  // namespace

const TmCpuTable& tm_cpu() {
  std::call_once(g_once, choose);
  return *g_table;
}

const char* tm_cpu_isa_name() {
  std::call_once(g_once, choose);
  return g_name.c_str();
}

extern "C" const char* turbomace_lammps_cpu_isa(void) { return tm_cpu_isa_name(); }

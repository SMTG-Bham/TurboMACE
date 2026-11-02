// Host side of the tm_bench_f32 pass-through glue (see tm_bench_glue.cpp).
#pragma once

#include "syn_util.hpp"

#include <dlfcn.h>

#include <cstring>

namespace tmg {

struct BenchParams {  // must match tm_bench_glue.cpp
  uint64_t variant = 0;
  uint32_t rank = 1;
  uint32_t n_scalars = 0;
  uint64_t geometry[5] = {1, 1, 1, 1, 1};
  uint32_t scalars[32] = {0};
  uint32_t n_aux = 0;
  uint32_t aux_sram = 0;
  uint64_t aux_key[4] = {0, 0, 0, 0};

  BenchParams& index_space(std::initializer_list<uint64_t> g) {
    rank = uint32_t(g.size());
    int i = 0;
    for (uint64_t v : g) geometry[i++] = v;
    return *this;
  }
  BenchParams& i32(int32_t v) {
    std::memcpy(&scalars[n_scalars++], &v, 4);
    return *this;
  }
  BenchParams& f32(float v) {
    std::memcpy(&scalars[n_scalars++], &v, 4);
    return *this;
  }
};

// Loads the glue library before synInitialize and prepends it to GC_KERNEL_PATH, so the graph
// compiler and this process share one instance (and therefore one ELF registry).
struct BenchGlue {
  int (*reg)(uint64_t, const void*, uint32_t) = nullptr;
  int (*reg_aux)(uint64_t, const void*, uint64_t, uint32_t, const uint64_t*) = nullptr;
  explicit BenchGlue(const std::string& path) {
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!h) throw std::runtime_error(std::string("dlopen: ") + dlerror());
    reg = reinterpret_cast<int (*)(uint64_t, const void*, uint32_t)>(dlsym(h, "tm_bench_register"));
    if (!reg) throw std::runtime_error("tm_bench_register not exported");
    reg_aux = reinterpret_cast<int (*)(uint64_t, const void*, uint64_t, uint32_t, const uint64_t*)>(
        dlsym(h, "tm_bench_register_aux"));
    std::string p = path;
    if (const char* old = std::getenv("GC_KERNEL_PATH"); old && *old) p += std::string(":") + old;
    setenv("GC_KERNEL_PATH", p.c_str(), 1);
  }
  void add(uint64_t key, const std::string& elf_path) const {
    FILE* f = std::fopen(elf_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + elf_path);
    std::vector<unsigned char> b;
    unsigned char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    if (reg(key, b.data(), uint32_t(b.size())) != 0) throw std::runtime_error("ELF registry full");
  }
};

}  // namespace tmg

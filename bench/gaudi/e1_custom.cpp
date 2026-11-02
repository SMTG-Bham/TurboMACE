// E1: custom TPC kernel route for the TurboMACE Gaudi2 port.
//
//   e1_custom run <glue.so> <kernel.o> <recipe-out>
//     Loads the glue library before Synapse (so the graph compiler and this process share one
//     instance), prepends it to GC_KERNEL_PATH, then builds and runs gemm -> custom -> gemm
//     graphs with the embedded ELF (variant 0) and with an ELF registered at run time
//     (variant 42). Checks both against a float64 host reference, checks they agree bitwise,
//     and serialises the variant-42 recipe.
//   e1_custom replay <recipe>
//     Fresh process with the default GC_KERNEL_PATH and nothing registered: deserialises the
//     recipe and runs it, which shows the kernel binary travels inside the recipe.
#include "syn_util.hpp"

#include <dlfcn.h>

#include <cmath>
#include <cstring>
#include <random>

using namespace tmg;

namespace {

struct E1Params {
  float alpha, beta;
  uint64_t variant;
};

constexpr int64_t M = 4096, K = 128;
constexpr float kAlpha = 0.5f, kBeta = 0.25f;

struct Data {
  std::vector<float> A, W1, W2, ref;
  Data() : A(M * K), W1(K * K), W2(K * K), ref(M * K) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (auto& v : A) v = U(rng);
    for (auto& v : W1) v = U(rng) / 8;
    for (auto& v : W2) v = U(rng) / 8;
    std::vector<double> t(K);
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < K; ++j) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += double(A[i * K + k]) * W1[k * K + j];
        t[j] = double(kAlpha) * acc + double(kBeta);
      }
      for (int64_t j = 0; j < K; ++j) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += t[k] * W2[k * K + j];
        ref[i * K + j] = float(acc);
      }
    }
  }
};

struct Buffers {
  const Device& dev;
  uint64_t A, W1, W2, C;
  float* host;
  Buffers(const Device& d, const Data& data) : dev(d) {
    A = d.dmalloc(M * K * 4);
    W1 = d.dmalloc(K * K * 4);
    W2 = d.dmalloc(K * K * 4);
    C = d.dmalloc(M * K * 4);
    host = static_cast<float*>(d.hmalloc(M * K * 4));
    std::memcpy(host, data.A.data(), M * K * 4);
    d.h2d(host, A, M * K * 4);
    d.sync();
    std::memcpy(host, data.W1.data(), K * K * 4);
    d.h2d(host, W1, K * K * 4);
    d.sync();
    std::memcpy(host, data.W2.data(), K * K * 4);
    d.h2d(host, W2, K * K * 4);
    d.sync();
  }
  std::vector<std::pair<std::string, uint64_t>> binding() const {
    return {{"A", A}, {"W1", W1}, {"W2", W2}, {"C", C}};
  }
  std::vector<float> result() const {
    dev.d2h(C, host, M * K * 4);
    dev.sync();
    return std::vector<float>(host, host + M * K);
  }
};

double rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
  double e = 0, m = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e = std::max(e, std::fabs(double(got[i]) - ref[i]));
    m = std::max(m, std::fabs(double(ref[i])));
  }
  return e / m;
}

void build(Graph& g, uint64_t variant) {
  auto tA = g.tensor("A", {K, M}, syn_type_single, true);
  auto tW1 = g.tensor("W1", {K, K}, syn_type_single, true);
  auto tW2 = g.tensor("W2", {K, K}, syn_type_single, true);
  auto t1 = g.tensor("t1", {K, M}, syn_type_single, false);
  auto t2 = g.tensor("t2", {K, M}, syn_type_single, false);
  auto tC = g.tensor("C", {K, M}, syn_type_single, true);
  synGEMMParams gp(false, false);
  g.node("gemm", "g1", {tA, tW1}, {t1}, &gp, sizeof(gp));
  E1Params p{kAlpha, kBeta, variant};
  g.node("tm_e1_axpy_f32", "axpy", {t1}, {t2}, &p, sizeof(p));
  g.node("gemm", "g2", {t2, tW2}, {tC}, &gp, sizeof(gp));
}

std::vector<unsigned char> slurp(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  std::vector<unsigned char> b;
  unsigned char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
  std::fclose(f);
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 5 && std::string(argv[1]) == "run") {
      const char* glue = argv[2];
      void* h = dlopen(glue, RTLD_NOW | RTLD_GLOBAL);
      if (!h) throw std::runtime_error(std::string("dlopen: ") + dlerror());
      auto reg = reinterpret_cast<int (*)(uint64_t, const void*, uint32_t)>(dlsym(h, "tm_e1_register"));
      if (!reg) throw std::runtime_error("tm_e1_register not exported");
      std::string path = glue;
      if (const char* old = std::getenv("GC_KERNEL_PATH"); old && *old) path += std::string(":") + old;
      setenv("GC_KERNEL_PATH", path.c_str(), 1);
      Data data;
      Device dev;
      const auto elf = slurp(argv[3]);
      if (reg(42, elf.data(), uint32_t(elf.size())) != 0) throw std::runtime_error("ELF registration failed");
      Buffers buf(dev, data);

      std::vector<float> out[2];
      const uint64_t variants[2] = {0, 42};
      for (int v = 0; v < 2; ++v) {
        Graph g;
        build(g, variants[v]);
        Recipe rec(dev, g, "e1");
        auto info = rec.bind(buf.binding());
        rec.launch(info);
        dev.sync();
        out[v] = buf.result();
        const int reps = 50;
        const double t0 = now_s();
        for (int r = 0; r < reps; ++r) rec.launch(info);
        dev.sync();
        std::fprintf(stderr, "variant %llu: compile %.3f s, %.1f us/launch, rel_err %.2e\n",
                     (unsigned long long)variants[v], rec.compile_s, (now_s() - t0) / reps * 1e6,
                     rel_err(out[v], data.ref));
        if (v == 1) SYN(synRecipeSerialize(rec.r, argv[4]));
      }
      const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
      std::fprintf(stderr, "embedded vs registered ELF bitwise equal: %d\n", same);
      const bool ok = same && rel_err(out[0], data.ref) < 1e-5;
      std::printf("{\"experiment\": \"E1-run\", \"ok\": %s, \"rel_err\": %.3e}\n", ok ? "true" : "false",
                  rel_err(out[0], data.ref));
      return ok ? 0 : 2;
    }
    if (argc == 3 && std::string(argv[1]) == "replay") {
      Data data;
      Device dev;
      synRecipeHandle r = nullptr;
      SYN(synRecipeDeSerialize(&r, argv[2]));
      uint64_t ws = 0, ws_addr = 0;
      SYN(synWorkspaceGetSize(&ws, r));
      if (ws) ws_addr = dev.dmalloc(ws);
      Buffers buf(dev, data);
      auto b = buf.binding();
      std::vector<const char*> names;
      for (auto& p : b) names.push_back(p.first.c_str());
      std::vector<uint64_t> ids(b.size());
      SYN(synTensorRetrieveIds(r, names.data(), ids.data(), uint32_t(b.size())));
      std::vector<synLaunchTensorInfoExt> info(b.size());
      for (size_t i = 0; i < b.size(); ++i) {
        info[i] = {};
        info[i].tensorName = b[i].first.c_str();
        info[i].pTensorAddress = b[i].second;
        info[i].tensorType = DATA_TENSOR;
        info[i].tensorId = ids[i];
      }
      SYN(synLaunchWithExternalEventsExt(dev.stream, info.data(), uint32_t(info.size()), ws_addr, r, nullptr, 0, 0));
      dev.sync();
      const double e = rel_err(buf.result(), data.ref);
      std::fprintf(stderr, "replayed recipe without glue library: rel_err %.2e\n", e);
      std::printf("{\"experiment\": \"E1-replay\", \"ok\": %s, \"rel_err\": %.3e}\n", e < 1e-5 ? "true" : "false", e);
      synRecipeDestroy(r);
      return e < 1e-5 ? 0 : 2;
    }
    std::fprintf(stderr, "usage: e1_custom run <glue.so> <kernel.o> <recipe-out> | replay <recipe>\n");
    return 64;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "E1 failed: %s\n", e.what());
    return 1;
  }
}

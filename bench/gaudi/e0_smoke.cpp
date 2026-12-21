// E0: Gaudi2 runtime smoke test and MME characterisation for the TurboMACE port.
//
// Measures, on the card assigned to this job:
//   * fp32 GEMM accuracy against a float64 host reference for the device data types
//     syn_type_single (IEEE), syn_type_tf32 and syn_type_hb_float, on the shapes the
//     MACE-MP-0-medium engine needs: [M,128]x[128,128], [E,64]x[64,1280], [E,1280]x[1280,64];
//   * MME throughput for each, graph compile time, launch latency, pinned H2D/D2H
//     bandwidth and bitwise repeatability.
// Prints one JSON object on stdout; progress goes to stderr.
//
// Build: g++ -O2 -std=c++17 -I/usr/include/habanalabs e0_smoke.cpp -L/usr/lib/habanalabs -lSynapse
#include "syn_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

using namespace tmg;

namespace {

struct GemmResult {
  std::string dtype, shape;
  bool ok = false;
  std::string error;
  double compile_s = 0, ms = 0, tflops = 0, rel_err = 0, abs_err = 0;
  bool repeatable = false;
};

const char* dtname(synDataType t) {
  switch (t) {
    case syn_type_single: return "single";
    case syn_type_tf32: return "tf32";
    case syn_type_hb_float: return "hb_float";
    default: return "?";
  }
}

// C[M,N] = A[M,K] B[K,N], row-major on the host. Synapse sizes are fastest-first, so
// A is {K, M}, B is {N, K} and C is {N, M}.
GemmResult run_gemm(const Device& dev, int64_t M, int64_t K, int64_t N, synDataType dt, int reps) {
  GemmResult res;
  res.dtype = dtname(dt);
  res.shape = "[" + std::to_string(M) + "," + std::to_string(K) + "]x[" + std::to_string(K) + "," +
              std::to_string(N) + "]";
  try {
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const uint64_t bA = uint64_t(M * K) * 4, bB = uint64_t(K * N) * 4, bC = uint64_t(M * N) * 4;
    float* hA = static_cast<float*>(dev.hmalloc(bA));
    float* hB = static_cast<float*>(dev.hmalloc(bB));
    float* hC = static_cast<float*>(dev.hmalloc(bC));
    float* hC2 = static_cast<float*>(dev.hmalloc(bC));
    for (int64_t i = 0; i < M * K; ++i) hA[i] = U(rng);
    for (int64_t i = 0; i < K * N; ++i) hB[i] = U(rng);
    const uint64_t dA = dev.dmalloc(bA), dB = dev.dmalloc(bB), dC = dev.dmalloc(bC);
    dev.h2d(hA, dA, bA);
    dev.h2d(hB, dB, bB);
    dev.sync();

    Graph g;
    auto tA = g.tensor("A", {uint64_t(K), uint64_t(M)}, dt, true);
    auto tB = g.tensor("B", {uint64_t(N), uint64_t(K)}, dt, true);
    auto tC = g.tensor("C", {uint64_t(N), uint64_t(M)}, syn_type_single, true);
    synGEMMParams gp(false, false);
    g.node("gemm", "gemm0", {tA, tB}, {tC}, &gp, sizeof(gp));
    Recipe rec(dev, g, "e0_gemm");
    res.compile_s = rec.compile_s;
    auto info = rec.bind({{"A", dA}, {"B", dB}, {"C", dC}});

    rec.launch(info);  // warm-up
    dev.sync();
    const double t0 = now_s();
    for (int r = 0; r < reps; ++r) rec.launch(info);
    dev.sync();
    res.ms = (now_s() - t0) / reps * 1e3;
    res.tflops = 2.0 * double(M) * double(K) * double(N) / (res.ms * 1e-3) / 1e12;

    dev.d2h(dC, hC, bC);
    rec.launch(info);
    dev.d2h(dC, hC2, bC);
    dev.sync();
    res.repeatable = std::memcmp(hC, hC2, bC) == 0;

    // float64 reference on a sample of rows spread over M.
    double max_err = 0, max_ref = 0;
    const int64_t rows = std::min<int64_t>(M, 512);
    for (int64_t s = 0; s < rows; ++s) {
      const int64_t i = s * (M / rows);
      for (int64_t j = 0; j < N; ++j) {
        double acc = 0;
        for (int64_t k = 0; k < K; ++k) acc += double(hA[i * K + k]) * double(hB[k * N + j]);
        max_err = std::max(max_err, std::fabs(acc - double(hC[i * N + j])));
        max_ref = std::max(max_ref, std::fabs(acc));
      }
    }
    res.abs_err = max_err;
    res.rel_err = max_ref > 0 ? max_err / max_ref : 0;
    res.ok = true;
    synDeviceFree(dev.id, dA, 0);
    synDeviceFree(dev.id, dB, 0);
    synDeviceFree(dev.id, dC, 0);
    for (void* p : {static_cast<void*>(hA), static_cast<void*>(hB), static_cast<void*>(hC),
                    static_cast<void*>(hC2)})
      synHostFree(dev.id, p, 0);
  } catch (const std::exception& e) {
    res.error = e.what();
  }
  return res;
}

}  // namespace

int main() {
  try {
    Device dev;
    uint64_t freeb = 0, totalb = 0;
    SYN(synDeviceGetMemoryInfo(dev.id, &freeb, &totalb));
    std::fprintf(stderr, "acquired module %u (device id %u), %.1f/%.1f GiB free\n", dev.module, dev.id,
                 freeb / 1073741824.0, totalb / 1073741824.0);

    // 1. GEMMs.
    struct Shape { int64_t M, K, N; };
    const Shape shapes[] = {{262144, 128, 128}, {393216, 64, 1280}, {393216, 1280, 64}};
    std::vector<GemmResult> gemms;
    for (synDataType dt : {syn_type_single, syn_type_tf32, syn_type_hb_float})
      for (const Shape& s : shapes) {
        gemms.push_back(run_gemm(dev, s.M, s.K, s.N, dt, 20));
        const auto& r = gemms.back();
        if (r.ok)
          std::fprintf(stderr, "gemm %-8s %-24s %8.3f ms %7.2f TFLOPS  rel_err %.2e  compile %.2f s  repeat %d\n",
                       r.dtype.c_str(), r.shape.c_str(), r.ms, r.tflops, r.rel_err, r.compile_s, r.repeatable);
        else
          std::fprintf(stderr, "gemm %-8s %-24s FAILED: %s\n", r.dtype.c_str(), r.shape.c_str(), r.error.c_str());
      }

    // 2. Launch latency: a tiny graph, launched and synchronised one at a time, and pipelined.
    GemmResult tiny = run_gemm(dev, 64, 128, 128, syn_type_single, 1);
    double lat_sync_us = 0, lat_pipe_us = 0;
    {
      const int64_t M = 64, K = 128, N = 128;
      const uint64_t dA = dev.dmalloc(M * K * 4), dB = dev.dmalloc(K * N * 4), dC = dev.dmalloc(M * N * 4);
      Graph g;
      auto tA = g.tensor("A", {uint64_t(K), uint64_t(M)}, syn_type_single, true);
      auto tB = g.tensor("B", {uint64_t(N), uint64_t(K)}, syn_type_single, true);
      auto tC = g.tensor("C", {uint64_t(N), uint64_t(M)}, syn_type_single, true);
      synGEMMParams gp(false, false);
      g.node("gemm", "tiny", {tA, tB}, {tC}, &gp, sizeof(gp));
      Recipe rec(dev, g, "e0_tiny");
      auto info = rec.bind({{"A", dA}, {"B", dB}, {"C", dC}});
      for (int i = 0; i < 20; ++i) rec.launch(info);
      dev.sync();
      const int n = 500;
      double t0 = now_s();
      for (int i = 0; i < n; ++i) {
        rec.launch(info);
        dev.sync();
      }
      lat_sync_us = (now_s() - t0) / n * 1e6;
      t0 = now_s();
      for (int i = 0; i < n; ++i) rec.launch(info);
      dev.sync();
      lat_pipe_us = (now_s() - t0) / n * 1e6;
      synDeviceFree(dev.id, dA, 0);
      synDeviceFree(dev.id, dB, 0);
      synDeviceFree(dev.id, dC, 0);
    }
    std::fprintf(stderr, "launch+sync %.1f us, pipelined launch %.1f us\n", lat_sync_us, lat_pipe_us);

    // 3. Pinned host <-> device bandwidth, plus a small-copy latency.
    double h2d_gbs = 0, d2h_gbs = 0, small_us = 0;
    {
      const uint64_t bytes = uint64_t(512) << 20;
      void* h = dev.hmalloc(bytes);
      std::memset(h, 1, bytes);
      const uint64_t d = dev.dmalloc(bytes);
      dev.h2d(h, d, bytes);
      dev.sync();
      const int reps = 5;
      double t0 = now_s();
      for (int i = 0; i < reps; ++i) dev.h2d(h, d, bytes);
      dev.sync();
      h2d_gbs = reps * bytes / (now_s() - t0) / 1e9;
      t0 = now_s();
      for (int i = 0; i < reps; ++i) dev.d2h(d, h, bytes);
      dev.sync();
      d2h_gbs = reps * bytes / (now_s() - t0) / 1e9;
      const int n = 200;
      t0 = now_s();
      for (int i = 0; i < n; ++i) {
        dev.h2d(h, d, 4096);
        dev.sync();
      }
      small_us = (now_s() - t0) / n * 1e6;
      synDeviceFree(dev.id, d, 0);
      synHostFree(dev.id, h, 0);
    }
    std::fprintf(stderr, "pinned H2D %.1f GB/s, D2H %.1f GB/s, 4 KiB H2D+sync %.1f us\n", h2d_gbs, d2h_gbs,
                 small_us);

    // JSON report.
    std::printf("{\n  \"experiment\": \"E0\",\n  \"module_id\": %u,\n", dev.module);
    std::printf("  \"slurm_job_id\": \"%s\",\n", std::getenv("SLURM_JOB_ID") ? std::getenv("SLURM_JOB_ID") : "");
    std::printf("  \"device_memory_total_bytes\": %llu,\n  \"gemm\": [\n", (unsigned long long)totalb);
    for (size_t i = 0; i < gemms.size(); ++i) {
      const auto& r = gemms[i];
      std::printf("    {\"dtype\": \"%s\", \"shape\": \"%s\", \"ok\": %s, \"error\": \"%s\", \"ms\": %.4f, "
                  "\"tflops\": %.3f, \"rel_err\": %.3e, \"abs_err\": %.3e, \"compile_s\": %.3f, "
                  "\"repeatable\": %s}%s\n",
                  r.dtype.c_str(), r.shape.c_str(), r.ok ? "true" : "false", r.error.c_str(), r.ms, r.tflops,
                  r.rel_err, r.abs_err, r.compile_s, r.repeatable ? "true" : "false",
                  i + 1 < gemms.size() ? "," : "");
    }
    std::printf("  ],\n  \"tiny_gemm_compile_s\": %.3f,\n  \"launch_sync_us\": %.2f,\n"
                "  \"launch_pipelined_us\": %.2f,\n  \"h2d_gbs\": %.2f,\n  \"d2h_gbs\": %.2f,\n"
                "  \"small_copy_sync_us\": %.2f\n}\n",
                tiny.compile_s, lat_sync_us, lat_pipe_us, h2d_gbs, d2h_gbs, small_us);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "E0 failed: %s\n", e.what());
    return 1;
  }
  return 0;
}

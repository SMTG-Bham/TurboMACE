// E2: TPC memory-bandwidth micro-benchmarks for the TurboMACE Gaudi2 port.
//
//   e2_bandwidth <tm_bench_glue.so> <dir with e2_*.o>
//
// Measures, on one Gaudi2:
//   stream   - contiguous [128, R] copy (peak achievable TPC read+write bandwidth);
//   gather   - out[r] = in[idx[r]] for rows of 256 B .. 2 KB (the conv's sender-row gathers);
//   spline   - one random 4 x n_out coefficient row per edge with Horner evaluation, (row, t)
//              loaded per edge, and the variant forming (row, t) from r on the scalar unit.
// Prints a JSON object on stdout.
#include "bench_util.hpp"

#include <algorithm>
#include <cmath>
#include <random>

using namespace tmg;

namespace {

struct Spec {
  std::string name;
  std::vector<uint64_t> sizes;  // fastest first
  synDataType dt;
  uint64_t bytes() const {
    uint64_t n = 4;
    for (auto s : sizes) n *= s;
    return n;
  }
};

struct Timed {
  double ms = 0, compile_s = 0;
};

// Single tm_bench node with persistent inputs/outputs; returns warm per-launch time.
Timed run_node(const Device& dev, const std::vector<Spec>& ins, const std::vector<Spec>& outs,
               const BenchParams& bp, const std::vector<uint64_t>& addrs, int reps) {
  Graph g;
  std::vector<synTensor> ti, to;
  for (auto& s : ins) ti.push_back(g.tensor(s.name, s.sizes, s.dt, true));
  for (auto& s : outs) to.push_back(g.tensor(s.name, s.sizes, s.dt, true));
  g.node("tm_bench_f32", "bench", ti, to, &bp, sizeof(bp));
  Recipe rec(dev, g, "e2");
  std::vector<std::pair<std::string, uint64_t>> b;
  size_t k = 0;
  for (auto& s : ins) b.push_back({s.name, addrs[k++]});
  for (auto& s : outs) b.push_back({s.name, addrs[k++]});
  auto info = rec.bind(b);
  rec.launch(info);
  dev.sync();
  const double t0 = now_s();
  for (int r = 0; r < reps; ++r) rec.launch(info);
  dev.sync();
  return {(now_s() - t0) / reps * 1e3, rec.compile_s};
}

template <class T>
uint64_t upload(const Device& dev, const std::vector<T>& v) {
  const uint64_t bytes = v.size() * sizeof(T);
  const uint64_t d = dev.dmalloc(bytes);
  void* h = dev.hmalloc(bytes);
  std::memcpy(h, v.data(), bytes);
  dev.h2d(h, d, bytes);
  dev.sync();
  synHostFree(dev.id, h, 0);
  return d;
}

template <class T>
std::vector<T> download(const Device& dev, uint64_t d, size_t n) {
  void* h = dev.hmalloc(n * sizeof(T));
  dev.d2h(d, h, n * sizeof(T));
  dev.sync();
  std::vector<T> v(static_cast<T*>(h), static_cast<T*>(h) + n);
  synHostFree(dev.id, h, 0);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: e2_bandwidth <tm_bench_glue.so> <kernel dir>\n");
    return 64;
  }
  try {
    BenchGlue glue(argv[1]);
    const std::string dir = argv[2];
    Device dev;
    glue.add(1, dir + "/e2_stream.o");
    glue.add(2, dir + "/e2_gather.o");
    glue.add(3, dir + "/e2_spline.o");
    glue.add(4, dir + "/e2_spline_r.o");
    glue.add(5, dir + "/e2_spline_il.o");
    glue.add(6, dir + "/e2_spline_all.o");
    std::mt19937_64 rng(11);
    std::string json = "{\n  \"experiment\": \"E2\",\n  \"module_id\": " + std::to_string(dev.module) + ",\n";
    const int members = 24 * 64;

    // 1. stream: 128 x 2M floats in and out (1 GiB each way).
    {
      const int64_t C = 128, R = int64_t(1) << 21;
      const uint64_t bytes = uint64_t(C * R) * 4;
      const uint64_t din = dev.dmalloc(bytes), dout = dev.dmalloc(bytes);
      const int rpm = int((R + members - 1) / members);
      BenchParams bp;
      bp.variant = 1;
      bp.index_space({uint64_t((R + rpm - 1) / rpm)}).i32(rpm).i32(int(C)).i32(int(R));
      auto t = run_node(dev, {{"in", {uint64_t(C), uint64_t(R)}, syn_type_single}},
                        {{"out", {uint64_t(C), uint64_t(R)}, syn_type_single}}, bp, {din, dout}, 10);
      const double gbs = 2.0 * bytes / (t.ms * 1e-3) / 1e9;
      std::fprintf(stderr, "stream  128x%lld: %.3f ms, %.0f GB/s (read+write)\n", (long long)R, t.ms, gbs);
      json += "  \"stream\": {\"ms\": " + std::to_string(t.ms) + ", \"gbs\": " + std::to_string(gbs) + "},\n";
      synDeviceFree(dev.id, din, 0);
      synDeviceFree(dev.id, dout, 0);
    }

    // 2. gather: R = 1M rows from Nsrc = 100k source rows, row widths 64..512 floats.
    json += "  \"gather\": [";
    {
      const int64_t Nsrc = 100000, R = int64_t(1) << 20;
      std::vector<int32_t> idx(R);
      std::uniform_int_distribution<int32_t> U(0, int32_t(Nsrc - 1));
      for (auto& v : idx) v = U(rng);
      const uint64_t didx = upload(dev, idx);
      bool first = true;
      for (int W : {64, 128, 256, 512}) {
        std::vector<float> src(size_t(Nsrc) * W);
        for (size_t i = 0; i < src.size(); ++i) src[i] = float(i % 1000003);
        const uint64_t din = upload(dev, src), dout = dev.dmalloc(uint64_t(R) * W * 4);
        const int rpm = int((R + members - 1) / members);
        BenchParams bp;
        bp.variant = 2;
        bp.index_space({uint64_t((R + rpm - 1) / rpm)}).i32(rpm).i32(W).i32(int(R));
        auto t = run_node(dev,
                          {{"in", {uint64_t(W), uint64_t(Nsrc)}, syn_type_single},
                           {"idx", {uint64_t(R)}, syn_type_int32}},
                          {{"out", {uint64_t(W), uint64_t(R)}, syn_type_single}}, bp, {din, didx, dout}, 10);
        auto got = download<float>(dev, dout, size_t(R) * W);
        bool ok = true;
        for (int64_t r = 0; r < R; r += 9973)
          for (int c = 0; c < W; ++c)
            ok &= got[size_t(r) * W + c] == src[size_t(idx[r]) * W + c];
        const double moved = double(R) * W * 4 * 2 + double(R) * 4;  // gathered reads + writes + indices
        const double gbs = moved / (t.ms * 1e-3) / 1e9;
        const double ns_per_row = t.ms * 1e6 / R;
        std::fprintf(stderr, "gather  W=%4d floats (%5d B rows): %.3f ms, %.0f GB/s, %.2f ns/row, correct %d\n", W,
                     W * 4, t.ms, gbs, ns_per_row, ok);
        json += std::string(first ? "" : ", ") + "{\"row_bytes\": " + std::to_string(W * 4) +
                ", \"ms\": " + std::to_string(t.ms) + ", \"gbs\": " + std::to_string(gbs) +
                ", \"ns_per_row\": " + std::to_string(ns_per_row) + ", \"correct\": " + (ok ? "true" : "false") + "}";
        first = false;
        synDeviceFree(dev.id, din, 0);
        synDeviceFree(dev.id, dout, 0);
      }
      synDeviceFree(dev.id, didx, 0);
    }
    json += "],\n  \"spline\": [";

    // 3. spline rows: n_out = 1280 columns (MP-0 medium layer 2), uniform grid of n_int rows.
    {
      const int64_t n_out = 1280, n_int = 4096, E = int64_t(1) << 20;
      const float r_max = 6.0f, inv_h = float(n_int) / r_max;
      std::vector<float> table(size_t(n_out) * 4 * n_int);
      std::uniform_real_distribution<float> U(-1.f, 1.f);
      for (auto& v : table) v = U(rng);
      std::vector<float> r(E), t(E);
      std::vector<int32_t> row(E);
      std::uniform_real_distribution<float> Ur(0.5f, r_max * 0.999f);
      for (int64_t i = 0; i < E; ++i) {
        r[i] = Ur(rng);
        const float x = r[i] * inv_h;
        row[i] = int32_t(x);
        t[i] = x - float(row[i]);
      }
      // Interleaved copy: [n_int][n_out/64][4][64], so a block's 4 coefficients are contiguous.
      std::vector<float> table_il(table.size());
      const int64_t nb = n_out / 64;
      for (int64_t rw = 0; rw < n_int; ++rw)
        for (int64_t k = 0; k < 4; ++k)
          for (int64_t c = 0; c < n_out; ++c)
            table_il[((rw * nb + c / 64) * 4 + k) * 64 + c % 64] = table[(rw * 4 + k) * n_out + c];
      const uint64_t dtab = upload(dev, table), drow = upload(dev, row), dt = upload(dev, t), dr = upload(dev, r);
      const uint64_t dtab_il = upload(dev, table_il);
      bool first = true;
      for (int variant : {3, 6})
        for (int epm : {32, 128, 512}) {
          const int64_t chunks = (E + epm - 1) / epm;
          const uint64_t dout = dev.dmalloc(uint64_t(n_out) * chunks * 4);
          BenchParams bp;
          bp.variant = uint64_t(variant);
          if (variant == 6) bp.index_space({uint64_t(chunks)});
          else bp.index_space({uint64_t(n_out / 64), uint64_t(chunks)});
          bp.i32(epm).i32(int(E));
          Timed tm;
          const Spec tab{"table", {uint64_t(n_out), 4, uint64_t(n_int)}, syn_type_single};
          const Spec out{"out", {uint64_t(n_out), uint64_t(chunks)}, syn_type_single};
          const Spec tab_il{"table", {64, 4, uint64_t(nb), uint64_t(n_int)}, syn_type_single};
          if (variant == 3 || variant == 6)
            tm = run_node(dev, {tab, {"row", {uint64_t(E)}, syn_type_int32}, {"t", {uint64_t(E)}, syn_type_single}},
                          {out}, bp, {dtab, drow, dt, dout}, 10);
          else if (variant == 5)
            tm = run_node(dev, {tab_il, {"row", {uint64_t(E)}, syn_type_int32}, {"t", {uint64_t(E)}, syn_type_single}},
                          {out}, bp, {dtab_il, drow, dt, dout}, 10);
          else {
            bp.f32(inv_h);
            tm = run_node(dev, {tab, {"r", {uint64_t(E)}, syn_type_single}}, {out}, bp, {dtab, dr, dout}, 10);
          }
          // Check chunk 0 and the last chunk against a float64 evaluation.
          auto got = download<float>(dev, dout, size_t(n_out) * chunks);
          double max_err = 0, max_ref = 0;
          for (int64_t ch : {int64_t(0), chunks - 1})
            for (int64_t c = 0; c < n_out; c += 37) {
              double acc = 0;
              for (int64_t ed = ch * epm; ed < std::min(E, (ch + 1) * epm); ++ed) {
                const double tt = t[ed];
                auto T = [&](int k) { return double(table[(size_t(row[ed]) * 4 + k) * n_out + c]); };
                acc += T(0) + tt * (T(1) + tt * (T(2) + tt * T(3)));
              }
              max_err = std::max(max_err, std::fabs(acc - got[size_t(ch) * n_out + c]));
              max_ref = std::max(max_ref, std::fabs(acc));
            }
          const double bytes = double(E) * n_out * 4 * 4;  // coefficient reads dominate
          const double gbs = bytes / (tm.ms * 1e-3) / 1e9;
          const double ns_edge = tm.ms * 1e6 / E;
          std::fprintf(stderr, "spline  %s epm=%4d: %.3f ms, %.0f GB/s of table rows, %.2f ns/edge (1280 cols), rel_err %.1e\n",
                       variant == 3 ? "(row,t)" : variant == 6 ? "allblk " : variant == 5 ? "interlv" : "r-only ", epm, tm.ms, gbs, ns_edge, max_err / max_ref);
          json += std::string(first ? "" : ", ") + "{\"ingest\": \"" + (variant == 3 ? "row_t" : variant == 6 ? "row_t_all_blocks" : variant == 5 ? "row_t_interleaved" : "r") +
                  "\", \"edges_per_member\": " + std::to_string(epm) + ", \"ms\": " + std::to_string(tm.ms) +
                  ", \"gbs\": " + std::to_string(gbs) + ", \"ns_per_edge\": " + std::to_string(ns_edge) +
                  ", \"rel_err\": " + std::to_string(max_err / max_ref) + "}";
          first = false;
          synDeviceFree(dev.id, dout, 0);
        }
    }
    json += "]\n}\n";
    std::printf("%s", json.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "E2 failed: %s\n", e.what());
    return 1;
  }
  return 0;
}

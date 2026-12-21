// Run one custom TPC kernel node from a text spec (used by the Python kernel experiments).
//
//   run_node <tm_bench_glue.so> <spec>
//
// Spec lines (dims fastest first, files are raw little-endian arrays):
//   elf <path>
//   index_space <d0> [<d1> ...]
//   scalar_i32 <value> | scalar_f32 <value>      (in kernel-argument order)
//   input  <name> f32|i32 <file> <dim0> [<dim1> ...]
//   output <name> f32|i32 <file> <dim0> [<dim1> ...]   (file "-": not copied back)
//   aux    <file> sram|hbm <dim0> [<dim1> ...]       (float32 constant, attached by the glue after
//                                                  the outputs; sram asks for on-chip placement)
//   gemm <M> <K> <N>                             (an independent fp32 GEMM [M,K]x[K,N] on zeroed
//                                                  device buffers, in the same graph; E4 overlap)
//   no_custom                                    (leave the custom node out: time the GEMMs alone)
//   reps <n>                                     (timed launches after one warm-up, default 10)
// Writes each output file after the warm-up launch and prints "ms <per-launch time>".
#include "bench_util.hpp"

#include <array>
#include <fstream>
#include <sstream>

using namespace tmg;

namespace {

struct TensorSpec {
  std::string name, file;
  synDataType dt = syn_type_single;
  std::vector<uint64_t> dims;
  uint64_t bytes() const {
    uint64_t n = 4;
    for (auto d : dims) n *= d;
    return n;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: run_node <tm_bench_glue.so> <spec>\n");
    return 64;
  }
  try {
    BenchGlue glue(argv[1]);
    std::ifstream in(argv[2]);
    if (!in) throw std::runtime_error(std::string("cannot open spec ") + argv[2]);
    std::string elf;
    BenchParams bp;
    bp.variant = 1;
    std::vector<uint64_t> space;
    std::vector<TensorSpec> ins, outs;
    std::vector<std::array<uint64_t, 3>> gemms;
    bool custom = true;
    int reps = 10;
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream ss(line);
      std::string key;
      if (!(ss >> key) || key[0] == '#') continue;
      if (key == "elf") ss >> elf;
      else if (key == "index_space") { uint64_t v; while (ss >> v) space.push_back(v); }
      else if (key == "scalar_i32") { int32_t v; ss >> v; bp.i32(v); }
      else if (key == "scalar_f32") { float v; ss >> v; bp.f32(v); }
      else if (key == "reps") ss >> reps;
      else if (key == "no_custom") custom = false;
      else if (key == "gemm") { std::array<uint64_t, 3> m{}; ss >> m[0] >> m[1] >> m[2]; gemms.push_back(m); }
      else if (key == "aux") {
        std::string file, where;
        ss >> file >> where;
        std::vector<uint64_t> dims;
        uint64_t d;
        while (ss >> d) dims.push_back(d);
        uint64_t n = 4;
        for (auto v : dims) n *= v;
        std::ifstream f(file, std::ios::binary);
        std::vector<char> buf(n);
        f.read(buf.data(), std::streamsize(n));
        if (uint64_t(f.gcount()) != n) throw std::runtime_error(file + " is shorter than its dims");
        if (!glue.reg_aux || bp.n_aux >= 4) throw std::runtime_error("cannot register aux tensor");
        const uint64_t key = 1000 + bp.n_aux;
        if (glue.reg_aux(key, buf.data(), n, uint32_t(dims.size()), dims.data()) != 0)
          throw std::runtime_error("aux registry full");
        if (where == "sram") bp.aux_sram |= 1u << bp.n_aux;
        bp.aux_key[bp.n_aux++] = key;
      }
      else if (key == "input" || key == "output") {
        TensorSpec t;
        std::string dt;
        ss >> t.name >> dt >> t.file;
        t.dt = dt == "i32" ? syn_type_int32 : syn_type_single;
        uint64_t d;
        while (ss >> d) t.dims.push_back(d);
        (key == "input" ? ins : outs).push_back(t);
      } else throw std::runtime_error("unknown spec key " + key);
    }
    if (custom && (space.empty() || space.size() > 5)) throw std::runtime_error("index_space needs 1-5 dims");
    if (!custom) space.assign(1, 1);
    bp.rank = uint32_t(space.size());
    for (size_t i = 0; i < space.size(); ++i) bp.geometry[i] = space[i];

    Device dev;
    if (custom) glue.add(1, elf);
    Graph g;
    std::vector<synTensor> ti, to;
    std::vector<std::pair<std::string, uint64_t>> bind;
    for (auto& t : ins) {
      ti.push_back(g.tensor(t.name, t.dims, t.dt, true));
      std::ifstream f(t.file, std::ios::binary);
      if (!f) throw std::runtime_error("cannot open " + t.file);
      std::vector<char> buf(t.bytes());
      f.read(buf.data(), std::streamsize(buf.size()));
      if (uint64_t(f.gcount()) != t.bytes()) throw std::runtime_error(t.file + " is shorter than its dims");
      const uint64_t d = dev.dmalloc(t.bytes());
      void* h = dev.hmalloc(t.bytes());
      std::memcpy(h, buf.data(), buf.size());
      dev.h2d(h, d, t.bytes());
      dev.sync();
      synHostFree(dev.id, h, 0);
      bind.push_back({t.name, d});
    }
    std::vector<uint64_t> out_addr;
    for (auto& t : outs) {
      to.push_back(g.tensor(t.name, t.dims, t.dt, true));
      out_addr.push_back(dev.dmalloc(t.bytes()));
      bind.push_back({t.name, out_addr.back()});
    }
    if (custom) g.node("tm_bench_f32", "kernel", ti, to, &bp, sizeof(bp));
    for (size_t i = 0; i < gemms.size(); ++i) {
      const uint64_t M = gemms[i][0], K = gemms[i][1], N = gemms[i][2];
      const std::string a = "gA" + std::to_string(i), b = "gB" + std::to_string(i), c = "gC" + std::to_string(i);
      auto tA = g.tensor(a, {K, M}, syn_type_single, true);
      auto tB = g.tensor(b, {N, K}, syn_type_single, true);
      auto tC = g.tensor(c, {N, M}, syn_type_single, true);
      for (auto [name, n] : {std::pair{a, M * K}, std::pair{b, K * N}, std::pair{c, M * N}}) {
        const uint64_t d = dev.dmalloc(n * 4);
        SYN(synMemsetD32Async(d, 0, n, dev.stream));
        bind.push_back({name, d});
      }
      synGEMMParams gp(false, false);
      g.node("gemm", "gemm" + std::to_string(i), {tA, tB}, {tC}, &gp, sizeof(gp));
    }
    dev.sync();
    Recipe rec(dev, g, "run_node");
    auto info = rec.bind(bind);
    rec.launch(info);
    dev.sync();
    for (size_t i = 0; i < outs.size(); ++i) {
      if (outs[i].file == "-") continue;
      void* h = dev.hmalloc(outs[i].bytes());
      dev.d2h(out_addr[i], h, outs[i].bytes());
      dev.sync();
      std::ofstream f(outs[i].file, std::ios::binary);
      f.write(static_cast<char*>(h), std::streamsize(outs[i].bytes()));
      synHostFree(dev.id, h, 0);
    }
    double ms = 0;
    if (reps > 0) {
      const double t0 = now_s();
      for (int r = 0; r < reps; ++r) rec.launch(info);
      dev.sync();
      ms = (now_s() - t0) / reps * 1e3;
    }
    std::printf("ms %.6f\ncompile_s %.4f\n", ms, rec.compile_s);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "run_node failed: %s\n", e.what());
    return 1;
  }
  return 0;
}

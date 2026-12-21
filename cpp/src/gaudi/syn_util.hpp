// Small helpers for the standalone Gaudi2 experiments in bench/gaudi (E0-E4).
// Not part of the engine: cpp/src/gaudi/syn.hpp will hold the RAII wrappers.
#pragma once

#include <synapse_api.h>
#include <synapse_common_types.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tmg {

inline void check(synStatus s, const char* what) {
  if (s == synSuccess) return;
  char buf[256] = {0};
  synStatusGetBriefDescription(s, buf, sizeof(buf));
  throw std::runtime_error(std::string(what) + " failed: " + buf + " (" + std::to_string(int(s)) + ")");
}
#define SYN(call) ::tmg::check((call), #call)

inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::string read_file(const std::string& p) {
  std::ifstream f(p);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

// Module ids of the cards assigned to this job. HABANA_VISIBLE_MODULES (module ids) wins;
// otherwise SLURM_JOB_GPUS lists /dev/accel/accelK minors, mapped through sysfs.
inline std::vector<uint32_t> assigned_modules() {
  std::vector<uint32_t> out;
  auto split = [](const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
    return v;
  };
  if (const char* hv = std::getenv("HABANA_VISIBLE_MODULES"); hv && *hv) {
    for (auto& t : split(hv)) out.push_back(uint32_t(std::stoul(t)));
    return out;
  }
  if (const char* sg = std::getenv("SLURM_JOB_GPUS"); sg && *sg) {
    for (auto& t : split(sg)) {
      const std::string p = "/sys/class/accel/accel" + t + "/device/module_id";
      const std::string m = read_file(p);
      if (m.empty()) throw std::runtime_error("cannot read " + p);
      out.push_back(uint32_t(std::stoul(m)));
    }
  }
  return out;
}

struct Device {
  synDeviceId id = 0;
  uint32_t module = 0;
  synStreamHandle stream = nullptr;
  Device() {
    SYN(synInitialize());
    auto mods = assigned_modules();
    if (mods.empty()) throw std::runtime_error("no Gaudi card assigned (HABANA_VISIBLE_MODULES / SLURM_JOB_GPUS unset)");
    // TM_GAUDI_CARD: index into the assigned cards (device "hpu:N"; default 0)
    size_t idx = 0;
    if (const char* c = std::getenv("TM_GAUDI_CARD"); c && *c) idx = std::stoul(c);
    if (idx >= mods.size())
      throw std::runtime_error("card index " + std::to_string(idx) + " but only " + std::to_string(mods.size()) +
                               " Gaudi card(s) assigned to this job");
    module = mods[idx];
    SYN(synDeviceAcquireByModuleId(&id, module));
    SYN(synStreamCreateGeneric(&stream, id, 0));
  }
  ~Device() {
    if (stream) synStreamDestroy(stream);
    synDeviceRelease(id);
    synDestroy();
  }
  uint64_t dmalloc(uint64_t bytes) const {
    uint64_t a = 0;
    SYN(synDeviceMalloc(id, bytes, 0, 0, &a));
    return a;
  }
  void* hmalloc(uint64_t bytes) const {
    void* p = nullptr;
    SYN(synHostMalloc(id, bytes, 0, &p));
    return p;
  }
  void h2d(const void* h, uint64_t d, uint64_t bytes) const {
    SYN(synMemCopyAsync(stream, uint64_t(h), bytes, d, HOST_TO_DRAM));
  }
  void d2h(uint64_t d, void* h, uint64_t bytes) const {
    SYN(synMemCopyAsync(stream, d, bytes, uint64_t(h), DRAM_TO_HOST));
  }
  void sync() const { SYN(synStreamSynchronize(stream)); }
};

// A graph whose persistent tensors each live in their own section. It also records how it was built
// (tensor descriptions and nodes) so that several graphs can be rebuilt as one (tmg_plan_fuse).
struct Graph {
  struct TDesc {
    std::string name;
    std::vector<uint64_t> sizes;
    synDataType dt;
  };
  struct SubNode {
    std::string guid, name;
    std::vector<uint8_t> params;
    std::vector<int> in, out;  // indices into tdesc
  };
  synGraphHandle g = nullptr;
  std::vector<synSectionHandle> sections;
  std::vector<synTensor> tensors;
  std::vector<std::string> persistent_names;
  std::vector<TDesc> tdesc;
  std::vector<SubNode> subs;
  explicit Graph(synDeviceType t = synDeviceGaudi2) { SYN(synGraphCreate(&g, t)); }
  ~Graph() {
    for (auto t : tensors) synTensorDestroy(t);
    for (auto s : sections) synSectionDestroy(s);
    if (g) synGraphDestroy(g);
  }
  // sizes are given fastest-dimension first (Synapse order).
  synTensor tensor(const std::string& name, std::vector<uint64_t> sizes, synDataType dt,
                   bool persistent) {
    synTensor t;
    SYN(synTensorHandleCreate(&t, g, DATA_TENSOR, name.c_str()));
    if (persistent) {
      synSectionHandle s;
      SYN(synSectionCreate(&s, 0, g));
      SYN(synSectionSetPersistent(s, true));
      SYN(synTensorAssignToSection(t, s, 0));
      sections.push_back(s);
      persistent_names.push_back(name);
    }
    synTensorGeometry geo{};
    geo.dims = uint32_t(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) geo.sizes[i] = sizes[i];
    SYN(synTensorSetGeometry(t, &geo, synGeometrySizes));
    synTensorDeviceFullLayout lay{};
    lay.deviceDataType = dt;
    SYN(synTensorSetDeviceFullLayout(t, &lay));
    tensors.push_back(t);
    tdesc.push_back({name, sizes, dt});
    return t;
  }
  synNodeId node(const char* guid, const std::string& name, std::vector<synTensor> in,
                 std::vector<synTensor> out, const void* params = nullptr, unsigned psize = 0) {
    SubNode sn{guid, name, {}, {}, {}};
    if (params) sn.params.assign((const uint8_t*)params, (const uint8_t*)params + psize);
    auto idx = [&](synTensor t) {
      for (size_t i = 0; i < tensors.size(); ++i)
        if (tensors[i] == t) return int(i);
      return -1;
    };
    for (auto t : in) sn.in.push_back(idx(t));
    for (auto t : out) sn.out.push_back(idx(t));
    subs.push_back(std::move(sn));
    synNodeId id = 0;
    SYN(synNodeCreateWithId(g, in.data(), out.data(), uint32_t(in.size()), uint32_t(out.size()),
                            params, psize, guid, name.c_str(), &id, nullptr, nullptr));
    pin_builtin(g, id, guid);
    return id;
  }
  // Built-in MME GEMMs: deterministic implementation and IEEE fp32. Without it the graph compiler chose
  // different GEMM implementations in different processes, and some changed results at float32 rounding
  // level even for identity products (TurboMACE issue #164: 1 process in 3 differed at 108 atoms).
  static void pin_builtin(synGraphHandle g, synNodeId id, const std::string& guid) {
    if (guid.rfind("gemm", 0) != 0 && guid.rfind("batch_gemm", 0) != 0) return;
    SYN(synNodeSetDeterministic(g, id, true));
    SYN(synNodeTypeSetPrecision(g, guid.c_str(), syn_type_single));
  }
};

struct Recipe {
  synRecipeHandle r = nullptr;
  uint64_t workspace = 0, ws_addr = 0;
  double compile_s = 0;
  const Device* dev = nullptr;
  Recipe(const Device& d, Graph& g, const std::string& name) : dev(&d) {
    const double t0 = now_s();
    SYN(synGraphCompile(&r, g.g, name.c_str(), nullptr));
    compile_s = now_s() - t0;
    SYN(synWorkspaceGetSize(&workspace, r));
    if (workspace) ws_addr = d.dmalloc(workspace);
  }
  // A recipe read back with synRecipeDeSerialize (or compiled elsewhere): takes ownership.
  Recipe(const Device& d, synRecipeHandle h) : r(h), dev(&d) {
    SYN(synWorkspaceGetSize(&workspace, r));
    if (workspace) ws_addr = d.dmalloc(workspace);
  }
  ~Recipe() {
    if (ws_addr) synDeviceFree(dev->id, ws_addr, 0);
    if (r) synRecipeDestroy(r);
  }
  // Launch with persistent tensors bound by name to device addresses.
  std::vector<synLaunchTensorInfoExt> bind(const std::vector<std::pair<std::string, uint64_t>>& b) const {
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
    return info;
  }
  void launch(const std::vector<synLaunchTensorInfoExt>& info) const { launch(info, dev->stream); }
  void launch(const std::vector<synLaunchTensorInfoExt>& info, synStreamHandle stream) const {
    SYN(synLaunchWithExternalEventsExt(stream, info.data(), uint32_t(info.size()), ws_addr, r, nullptr, 0, 0));
  }
};

}  // namespace tmg

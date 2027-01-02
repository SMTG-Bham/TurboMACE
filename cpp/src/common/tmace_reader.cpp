// Native .tmace reader and shared in-memory lowering; see turbomace/tmace_reader.hpp.
#include "turbomace/tmace_reader.hpp"
#include "turbomace/subnormal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace turbomace::tmace {
namespace {

constexpr int kFormatVersion = 2;  // turbomace.program.FORMAT_VERSION (2: several heads in one program)

// ---------------------------------------------------------------- a small JSON reader
struct J {
  enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<J> arr;
  std::vector<std::pair<std::string, J>> obj;

  const J* find(const std::string& k) const {
    for (const auto& kv : obj)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
  const J& at(const std::string& k) const {
    const J* v = find(k);
    if (!v) throw std::runtime_error("tmace: missing key '" + k + "'");
    return *v;
  }
  J& at(const std::string& k) {
    for (auto& kv : obj)
      if (kv.first == k) return kv.second;
    throw std::runtime_error("tmace: missing key '" + k + "'");
  }
  const J& operator[](size_t i) const { return arr.at(i); }
  bool has(const std::string& k) const { return find(k) != nullptr; }
  bool is_null() const { return t == Null; }
  double d() const {
    if (t == Num) return num;
    if (t == Bool) return b ? 1.0 : 0.0;
    throw std::runtime_error("tmace: expected a number");
  }
  int64_t i() const {
    const double v = d();
    if (v != std::floor(v)) throw std::runtime_error("tmace: expected an integer");
    return int64_t(v);
  }
  const std::string& s() const {
    if (t != Str) throw std::runtime_error("tmace: expected a string");
    return str;
  }
};

struct Parser {
  const char* p;
  const char* end;
  [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("tmace: bad JSON: ") + what); }
  void ws() {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  bool lit(const char* s) {
    const size_t n = std::strlen(s);
    if (size_t(end - p) >= n && std::memcmp(p, s, n) == 0) {
      p += n;
      return true;
    }
    return false;
  }
  static void utf8(std::string& o, uint32_t c) {
    if (c < 0x80) {
      o += char(c);
    } else if (c < 0x800) {
      o += char(0xC0 | (c >> 6));
      o += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      o += char(0xE0 | (c >> 12));
      o += char(0x80 | ((c >> 6) & 0x3F));
      o += char(0x80 | (c & 0x3F));
    } else {
      o += char(0xF0 | (c >> 18));
      o += char(0x80 | ((c >> 12) & 0x3F));
      o += char(0x80 | ((c >> 6) & 0x3F));
      o += char(0x80 | (c & 0x3F));
    }
  }
  uint32_t hex4() {
    if (end - p < 4) fail("short \\u escape");
    uint32_t c = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = *p++;
      c <<= 4;
      if (h >= '0' && h <= '9') c |= uint32_t(h - '0');
      else if (h >= 'a' && h <= 'f') c |= uint32_t(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') c |= uint32_t(h - 'A' + 10);
      else fail("bad \\u escape");
    }
    return c;
  }
  std::string string() {
    if (p >= end || *p != '"') fail("expected a string");
    ++p;
    std::string o;
    while (true) {
      if (p >= end) fail("unterminated string");
      const char c = *p++;
      if (c == '"') break;
      if (c != '\\') {
        o += c;
        continue;
      }
      if (p >= end) fail("unterminated escape");
      const char e = *p++;
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t c1 = hex4();
          if (c1 >= 0xD800 && c1 < 0xDC00 && lit("\\u")) {  // surrogate pair
            const uint32_t c2 = hex4();
            c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
          }
          utf8(o, c1);
          break;
        }
        default: fail("bad escape");
      }
    }
    return o;
  }
  J value() {
    ws();
    if (p >= end) fail("unexpected end");
    J v;
    if (*p == '{') {
      ++p;
      v.t = J::Obj;
      ws();
      if (p < end && *p == '}') {
        ++p;
        return v;
      }
      while (true) {
        ws();
        std::string k = string();
        ws();
        if (p >= end || *p != ':') fail("expected ':'");
        ++p;
        v.obj.emplace_back(std::move(k), value());
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == '}') {
          ++p;
          return v;
        }
        fail("expected ',' or '}'");
      }
    }
    if (*p == '[') {
      ++p;
      v.t = J::Arr;
      ws();
      if (p < end && *p == ']') {
        ++p;
        return v;
      }
      while (true) {
        v.arr.push_back(value());
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == ']') {
          ++p;
          return v;
        }
        fail("expected ',' or ']'");
      }
    }
    if (*p == '"') {
      v.t = J::Str;
      v.str = string();
      return v;
    }
    if (lit("true")) {
      v.t = J::Bool;
      v.b = true;
      return v;
    }
    if (lit("false")) {
      v.t = J::Bool;
      return v;
    }
    if (lit("null")) return v;
    if (lit("NaN")) {  // Python's json writes these for non-finite floats
      v.t = J::Num;
      v.num = std::nan("");
      return v;
    }
    if (lit("Infinity")) {
      v.t = J::Num;
      v.num = INFINITY;
      return v;
    }
    if (lit("-Infinity")) {
      v.t = J::Num;
      v.num = -INFINITY;
      return v;
    }
    std::string tok;
    while (p < end && (std::strchr("+-0123456789.eE", *p) != nullptr)) tok += *p++;
    if (tok.empty()) fail("unexpected character");
    char* e = nullptr;
    v.t = J::Num;
    v.num = std::strtod(tok.c_str(), &e);
    if (!e || *e) fail("bad number");
    return v;
  }
};

J parse(const std::string& text) {
  Parser ps{text.data(), text.data() + text.size()};
  J v = ps.value();
  ps.ws();
  if (ps.p != ps.end) ps.fail("trailing characters");
  return v;
}

// ---------------------------------------------------------------- arrays (data + shape, like numpy's)
struct Arr {
  std::vector<double> f;
  std::vector<int64_t> i;
  std::vector<int64_t> shape;
  bool is_int = false;
};

void flatten(const J& v, std::vector<double>& out, std::vector<int64_t>& shape, size_t depth) {
  if (v.t == J::Arr) {
    if (shape.size() <= depth) shape.push_back(int64_t(v.arr.size()));
    else if (shape[depth] != int64_t(v.arr.size())) throw std::runtime_error("tmace: ragged array in an attribute");
    for (const auto& x : v.arr) flatten(x, out, shape, depth + 1);
  } else {
    if (shape.size() != depth) throw std::runtime_error("tmace: ragged array in an attribute");
    out.push_back(v.d());
  }
}

// numpy.asarray(json value): the nested lists' shape (a scalar is 0-d)
Arr from_json(const J& v) {
  Arr a;
  flatten(v, a.f, a.shape, 0);
  return a;
}

struct Tensor {
  std::vector<int64_t> shape;
  std::vector<double> f;   // float tensors
  std::vector<int64_t> i;  // integer tensors
  bool is_int = false;
};

std::vector<double> to_f(const TensorView& t) {
  if (!t.size) return {};
  if (!t.is_int) return std::vector<double>(t.f, t.f + t.size);
  return std::vector<double>(t.i, t.i + t.size);
}
std::vector<int64_t> to_i(const TensorView& t) {
  if (!t.size) return {};
  if (t.is_int) return std::vector<int64_t>(t.i, t.i + t.size);
  std::vector<int64_t> o(t.size);
  for (size_t k = 0; k < o.size(); ++k) o[k] = int64_t(t.f[k]);
  return o;
}

template <class T>
void decode(const char* src, size_t n, std::vector<double>& f) {
  f.resize(n);
  for (size_t k = 0; k < n; ++k) {
    T v;
    std::memcpy(&v, src + k * sizeof(T), sizeof(T));
    f[k] = double(v);
  }
}
template <class T>
void decode_i(const char* src, size_t n, std::vector<int64_t>& o) {
  o.resize(n);
  for (size_t k = 0; k < n; ++k) {
    T v;
    std::memcpy(&v, src + k * sizeof(T), sizeof(T));
    o[k] = int64_t(v);
  }
}

double half_to_double(uint16_t h) {
  const int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
  double v;
  if (e == 0) v = std::ldexp(double(m), -24);
  else if (e == 31) v = m ? std::nan("") : INFINITY;
  else v = std::ldexp(double(m | 0x400), e - 25);
  return s ? -v : v;
}

// ---------------------------------------------------------------- lowering (turbomace.lowering.lower)
const std::map<std::string, int64_t> kAct = {{"identity", 0}, {"silu", 1}, {"tanh", 2}, {"abs", 3}, {"sigmoid", 4}};

int64_t act_code(const J& a) {
  if (a.is_null()) return -1;
  const auto it = kAct.find(a.at("fn").s());
  if (it == kAct.end()) throw std::runtime_error("tmace: unknown activation " + a.at("fn").s());
  return it->second;
}

struct Builder {
  Params p;
  std::map<std::string, OpCall::Weight> weights;
  void I(const std::string& k, std::vector<int64_t> v, std::vector<int64_t> shape = {}) {
    if (shape.empty()) shape = {int64_t(v.size())};
    p.I[k] = std::move(v);
    p.shape[k] = std::move(shape);
  }
  void F(const std::string& k, std::vector<double> v, std::vector<int64_t> shape = {}) {
    if (shape.empty()) shape = {int64_t(v.size())};
    p.F[k] = std::move(v);
    p.shape[k] = std::move(shape);
  }
  void i1(const std::string& k, int64_t v) { I(k, {v}); }
  void f1(const std::string& k, double v) { F(k, {v}); }
  void Fj(const std::string& k, const J& v) {  // _f64(json)
    Arr a = from_json(v);
    F(k, a.f, a.shape.empty() ? std::vector<int64_t>{} : a.shape);
  }
  void Ij(const std::string& k, const J& v, bool flat = false) {  // _i64(json) [.reshape(-1)]
    Arr a = from_json(v);
    std::vector<int64_t> iv(a.f.size());
    for (size_t q = 0; q < iv.size(); ++q) iv[q] = int64_t(a.f[q]);
    I(k, iv, flat || a.shape.empty() ? std::vector<int64_t>{int64_t(iv.size())} : a.shape);
  }
  void flat_irreps(const std::string& k, const J& irreps) {  // _flat: every entry of every block, 1-d
    std::vector<int64_t> v;
    for (const auto& b : irreps.arr)
      for (const auto& x : b.arr) v.push_back(x.i());
    I(k, v);
  }
  void weight(const std::string& k, const OpCall::Weight& value) {
    weights[k] = value;
    const auto& t = value.view;
    p.shape[k] = t.shape.empty() ? std::vector<int64_t>{int64_t(t.size)} : t.shape;
  }
};

bool default_fusion() {
  if (const char* e = std::getenv("TM_NL_FUSE")) {
    std::string v(e);
    while (!v.empty() && std::isspace((unsigned char)v.back())) v.pop_back();
    while (!v.empty() && std::isspace((unsigned char)v.front())) v.erase(v.begin());
    if (v == "0") return false;
  }
  return true;
}

TensorLookup tensor_lookup(const std::map<std::string, TensorView>& tensors) {
  return [&tensors](const std::string& name, bool) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("tmace: missing tensor " + name);
    return it->second;
  };
}

Lowered lower_parsed(const J& program, const TensorLookup& tensor, bool fuse);

// File-load counterpart of turbomace.embedding.select_head. Resolve names against the heads the file
// actually contains (meta.heads can also list heads omitted by a single-head export).
void select_head(J& prog, std::map<std::string, TensorView>& views, const std::string& head) {
  const J& meta = prog.at("meta");
  const std::string file_default = meta.has("head") ? meta.at("head").s() : "Default";
  const std::string& selected = head.empty() ? file_default : head;
  std::vector<std::string> names;
  if (const J* heads = meta.find("program_heads"))
    for (const auto& h : heads->arr) names.push_back(h.s());
  if (names.empty()) names.push_back(file_default);
  const auto it = std::find(names.begin(), names.end(), selected);
  if (it == names.end()) {
    std::string choices;
    for (const auto& name : names) choices += (choices.empty() ? "" : ", ") + name;
    throw std::runtime_error("tmace: unknown head '" + selected + "'; available heads: " + choices);
  }
  if (names.size() == 1) return;
  const size_t h = size_t(it - names.begin()), nh = names.size();
  auto& ops = prog.at("ops").arr;
  std::set<std::string> live;
  for (auto& op : ops) {
    if (op.at("op").s() != "energy" || !op.at("attrs").has("n_heads")) continue;
    auto& inputs = op.at("inputs").arr;
    auto& attrs = op.at("attrs");
    if (!live.empty() || attrs.at("n_heads").i() != int64_t(nh) || inputs.empty() ||
        inputs.back().s() != "head_index" || (inputs.size() - 1) % nh ||
        attrs.at("scales").arr.size() != nh || attrs.at("shifts").arr.size() != nh)
      throw std::runtime_error("tmace: inconsistent multi-head energy op");
    const size_t per = (inputs.size() - 1) / nh;
    if (attrs.at("n_scaled").i() < 0 || attrs.at("n_scaled").i() > int64_t(per))
      throw std::runtime_error("tmace: invalid number of scaled terms per head");
    const auto first = inputs.begin() + h * per;
    inputs = std::vector<J>(first, first + per);
    attrs.obj = {{"n_scaled", attrs.at("n_scaled")}, {"scale", attrs.at("scales")[h]}, {"shift", attrs.at("shifts")[h]}};

    // The row is a view of the original tensor. Other ops may still reference the full tensor.
    auto& key = op.at("params").at("e0").str;
    TensorView row = views.at(key);
    const size_t elements = meta.at("atomic_numbers").arr.size();
    if (row.shape != std::vector<int64_t>{int64_t(nh), int64_t(elements)})
      throw std::runtime_error("tmace: expected per-head per-element energy offsets");
    row.shape = {int64_t(elements)};
    row.size = elements;
    if (row.size) {
      if (row.is_int) row.i += h * elements;
      else row.f += h * elements;
    }
    do { key += "#head"; } while (views.count(key));
    views.emplace(key, std::move(row));
    live.insert(op.at("output").s());
  }
  if (live.empty()) throw std::runtime_error("tmace: missing multi-head energy op");
  // Keep the dependencies of the chosen energy, preserving op order for canonical lowering and fusion.
  std::vector<J> kept;
  for (auto op = ops.rbegin(); op != ops.rend(); ++op) {
    if (!live.count(op->at("output").s())) continue;
    for (const auto& input : op->at("inputs").arr) live.insert(input.s());
    kept.push_back(std::move(*op));
  }
  std::reverse(kept.begin(), kept.end());
  ops = std::move(kept);
}

}  // namespace

void materialize(OpCall& op) {
  for (const auto& [name, weight] : op.weights) {
    if (weight.integer) op.params.I[name] = to_i(weight.view);
    else op.params.F[name] = to_f(weight.view);
  }
  op.weights.clear();
}

void materialize(Lowered& lowered) {
  for (auto& op : lowered.ops) materialize(op);
}

namespace {
// Drop the ops marked dead and renumber the values without the removed intermediates (reserved ids 0-2 kept,
// value names whose id is gone dropped). Shared by the rewrites below.
void drop_ops(Lowered& L, const std::vector<char>& dead) {
  auto& ops = L.ops;
  if (std::find(dead.begin(), dead.end(), char(1)) == dead.end()) return;
  std::vector<OpCall> kept;
  for (size_t j = 0; j < ops.size(); ++j)
    if (!dead[j]) kept.push_back(std::move(ops[j]));
  std::set<int> used = {0, 1, 2};  // turbomace.lowering.RESERVED; public fusion also accepts sparse ids
  for (const auto& c : kept) {
    used.insert(c.in.begin(), c.in.end());
    used.insert(c.out);
  }
  std::map<int, int> nid;
  int n = 0;
  for (int v : used) nid[v] = n++;
  for (auto& c : kept) {
    for (int& v : c.in) v = nid.at(v);
    c.out = nid.at(c.out);
  }
  std::vector<std::pair<std::string, int>> ids;
  for (const auto& [name, old] : L.value_ids) {
    const auto id = nid.find(old);
    if (id != nid.end()) ids.emplace_back(name, id->second);
  }
  L.value_ids = std::move(ids);
  L.n_values = n;
  ops = std::move(kept);
}
}  // namespace

// gate(node_div(m1, rho) + res) -> nl_gate(m1, rho, res), narrowing the residual linear and renumbering
// values without the removed intermediates (reserved ids 0-2 kept). Policy belongs to the caller.
void fuse_nl_gate(Lowered& L) {
  auto& ops = L.ops;
  std::map<int, size_t> producer;
  std::map<int, int> uses;
  for (size_t j = 0; j < ops.size(); ++j) {
    producer[ops[j].out] = j;
    for (int v : ops[j].in) ++uses[v];
  }
  auto prod = [&](int v) -> long { auto it = producer.find(v); return it == producer.end() ? -1 : long(it->second); };
  auto used_once = [&](int v) { auto it = uses.find(v); return it != uses.end() && it->second == 1; };
  std::vector<char> dead(ops.size(), 0);
  for (size_t j = 0; j < ops.size(); ++j) {
    OpCall& c = ops[j];
    if (c.kind != "gate" || c.in.size() != 1) continue;
    const int s = c.in[0];
    const long ja = prod(s);
    if (ja < 0 || ops[size_t(ja)].kind != "add" || !used_once(s) || dead[size_t(ja)]) continue;
    if (ops[size_t(ja)].in.size() != 2) throw std::runtime_error("tmace: add needs two inputs");
    const int p = ops[size_t(ja)].in[0], q = ops[size_t(ja)].in[1];
    if (p == q) continue;
    long jd = -1;
    int res = -1;
    for (int t = 0; t < 2 && jd < 0; ++t) {
      const int d = t == 0 ? p : q, r = t == 0 ? q : p;
      const long k = prod(d);
      if (k >= 0 && ops[size_t(k)].kind == "node_div" && used_once(d) && !dead[size_t(k)]) {
        jd = k;
        res = r;
      }
    }
    if (jd < 0) continue;
    if (ops[size_t(jd)].in.size() != 2) throw std::runtime_error("tmace: node_div needs two inputs");
    const int m1 = ops[size_t(jd)].in[0], rho = ops[size_t(jd)].in[1];
    if (res == m1 || res == rho || m1 == rho) continue;
    const auto& xin = c.params.I.at("irreps_in");
    if (xin.size() % 3) throw std::runtime_error("tmace: gate irreps must contain triples");
    const int64_t nb = int64_t(xin.size() / 3);
    std::vector<int64_t> res_blocks;
    for (int64_t b = 0; b < nb; ++b) res_blocks.push_back(b);
    const long jr = prod(res);
    if (jr >= 0 && (ops[size_t(jr)].kind == "linear" || ops[size_t(jr)].kind == "elem_linear") && used_once(res) &&
        !ops[size_t(jr)].params.I.count("bias_blocks")) {
      Params& rp = ops[size_t(jr)].params;
      auto& paths = rp.I.at("paths");
      if (paths.size() % 2) throw std::runtime_error("tmace: linear paths must contain pairs");
      std::vector<int64_t> hit;
      for (size_t k = 1; k < paths.size(); k += 2) hit.push_back(paths[k]);
      std::sort(hit.begin(), hit.end());
      hit.erase(std::unique(hit.begin(), hit.end()), hit.end());
      if (!hit.empty() && int64_t(hit.size()) < nb) {
        const auto& io = rp.I.at("irreps_out");
        std::vector<int64_t> nio;
        for (int64_t bo : hit) {
          if (bo < 0 || size_t(bo) >= io.size() / 3)
            throw std::runtime_error("tmace: residual block index out of range");
          nio.insert(nio.end(), io.begin() + 3 * bo, io.begin() + 3 * bo + 3);
        }
        for (size_t k = 1; k < paths.size(); k += 2)
          paths[k] = int64_t(std::lower_bound(hit.begin(), hit.end(), paths[k]) - hit.begin());
        rp.shape["irreps_out"] = {int64_t(nio.size())};
        rp.I["irreps_out"] = std::move(nio);
        res_blocks = hit;
      }
    }
    Params np = c.params;
    np.I["res_blocks"] = res_blocks;
    np.shape["res_blocks"] = {int64_t(res_blocks.size())};
    for (const char* k : {"a", "b"}) {
      np.F[k] = ops[size_t(jd)].params.F.at(k);
      np.shape[k] = ops[size_t(jd)].params.shape.at(k);
    }
    c.kind = "nl_gate";
    c.in = {m1, rho, res};
    c.params = std::move(np);
    dead[size_t(ja)] = dead[size_t(jd)] = 1;
  }
  drop_ops(L, dead);
}

// ---------------------------------------------------------------- linear folding (#771)
namespace {
bool lin_kind(const OpCall& c) { return c.kind == "linear" || c.kind == "elem_linear"; }
bool has_bias(const OpCall& c) {
  const auto it = c.params.I.find("bias_blocks");
  return it != c.params.I.end() && !it->second.empty();
}
// a linear the rewrites read as plain matrices: one input, no polar accumulation hint
bool foldable(const OpCall& c) { return lin_kind(c) && c.in.size() == 1 && !c.params.I.count("accumulate_f64"); }

std::vector<double> real_param(const OpCall& c, const std::string& k) {
  if (const auto it = c.params.F.find(k); it != c.params.F.end()) return it->second;
  const auto jt = c.weights.find(k);
  if (jt == c.weights.end() || jt->second.integer) throw std::runtime_error("tmace: fold: missing weight " + k);
  return to_f(jt->second.view);
}
void set_real(OpCall& c, const std::string& k, std::vector<double> v, std::vector<int64_t> shape) {
  c.weights.erase(k);
  c.params.F[k] = std::move(v);
  c.params.shape[k] = std::move(shape);
}
void set_int(OpCall& c, const std::string& k, std::vector<int64_t> v) {
  c.params.shape[k] = {int64_t(v.size())};
  c.params.I[k] = std::move(v);
}
// mul and dimension of block b of flat irreps (mul, l, p triples)
int64_t blk_mul(const std::vector<int64_t>& ir, int64_t b) {
  if (b < 0 || size_t(3 * b + 2) >= ir.size()) throw std::runtime_error("tmace: fold: block index out of range");
  return ir[size_t(3 * b)];
}
int64_t ir_dim(const std::vector<int64_t>& ir) {
  int64_t d = 0;
  for (size_t k = 0; k + 2 < ir.size(); k += 3) d += ir[k] * (2 * ir[k + 1] + 1);
  return d;
}
bool all_scalar(const std::vector<int64_t>& ir) {
  for (size_t k = 0; k + 2 < ir.size(); k += 3)
    if (ir[k + 1] != 0) return false;
  return true;
}
// The weights of every path of a linear checked against its irreps: [mul_in][mul_out], [n_el][...] per element.
bool weights_ok(const OpCall& c, int64_t n_el) {
  const auto& pi = c.params.I.at("irreps_in");
  const auto& po = c.params.I.at("irreps_out");
  const auto& paths = c.params.I.at("paths");
  if (paths.size() % 2) return false;
  const bool el = c.kind == "elem_linear";
  if (el && (!c.params.I.count("n_el") || c.params.I.at("n_el").at(0) != n_el)) return false;
  for (size_t k = 0; k < paths.size() / 2; ++k) {
    const std::string w = "w" + std::to_string(k);
    size_t n = 0;
    if (const auto it = c.params.F.find(w); it != c.params.F.end()) n = it->second.size();
    else if (const auto jt = c.weights.find(w); jt != c.weights.end() && !jt->second.integer) n = jt->second.view.size;
    else return false;
    if (n != size_t((el ? n_el : 1) * blk_mul(pi, paths[2 * k]) * blk_mul(po, paths[2 * k + 1]))) return false;
  }
  return true;
}

// R after P as one linear reading P's input and writing `out`: the weights W_P W_R of every path pair through P's
// output blocks, summed per (input block, output block) in float64 (per element when either is an elem_linear).
// R's bias stays (it is added after both maps); P has none (the callers check).
OpCall compose(const OpCall& P, const OpCall& R, int out, int64_t n_el) {
  const auto& pin = P.params.I.at("irreps_in");
  const auto& pout = P.params.I.at("irreps_out");
  const auto& rout = R.params.I.at("irreps_out");
  const auto& pp = P.params.I.at("paths");
  const auto& rp = R.params.I.at("paths");
  const bool pe = P.kind == "elem_linear", re = R.kind == "elem_linear", oe = pe || re;
  const size_t ne = oe ? size_t(n_el) : 1;
  std::vector<std::pair<int64_t, int64_t>> np;
  std::vector<std::vector<double>> nw;
  std::vector<std::vector<int64_t>> ns;
  for (size_t kp = 0; kp < pp.size() / 2; ++kp) {
    const int64_t bi = pp[2 * kp], bm = pp[2 * kp + 1];
    const std::vector<double> wp = real_param(P, "w" + std::to_string(kp));
    for (size_t kr = 0; kr < rp.size() / 2; ++kr) {
      if (rp[2 * kr] != bm) continue;
      const int64_t bo = rp[2 * kr + 1];
      const std::vector<double> wr = real_param(R, "w" + std::to_string(kr));
      const size_t MI = size_t(blk_mul(pin, bi)), MM = size_t(blk_mul(pout, bm)), MO = size_t(blk_mul(rout, bo));
      size_t q = 0;
      while (q < np.size() && np[q] != std::make_pair(bi, bo)) ++q;
      if (q == np.size()) {
        np.emplace_back(bi, bo);
        nw.emplace_back(ne * MI * MO, 0.0);
        ns.push_back(oe ? std::vector<int64_t>{int64_t(ne), int64_t(MI), int64_t(MO)}
                        : std::vector<int64_t>{int64_t(MI), int64_t(MO)});
      }
      for (size_t e = 0; e < ne; ++e) {
        const double* a = wp.data() + (pe ? e * MI * MM : 0);
        const double* b = wr.data() + (re ? e * MM * MO : 0);
        double* o = nw[q].data() + e * MI * MO;
        for (size_t i = 0; i < MI; ++i)
          for (size_t m = 0; m < MM; ++m) {
            const double f = a[i * MM + m];
            if (f == 0.0) continue;
            for (size_t c = 0; c < MO; ++c) o[i * MO + c] += f * b[m * MO + c];
          }
      }
    }
  }
  OpCall c;
  c.kind = oe ? "elem_linear" : "linear";
  c.in = P.in;
  c.out = out;
  set_int(c, "irreps_in", pin);
  set_int(c, "irreps_out", rout);
  std::vector<int64_t> flat;
  for (const auto& [bi, bo] : np) flat.insert(flat.end(), {bi, bo});
  set_int(c, "paths", flat);
  if (oe) set_int(c, "n_el", {n_el});
  for (size_t k = 0; k < nw.size(); ++k) set_real(c, "w" + std::to_string(k), std::move(nw[k]), ns[k]);
  if (has_bias(R)) {
    set_int(c, "bias_blocks", R.params.I.at("bias_blocks"));
    for (int64_t bo : R.params.I.at("bias_blocks")) {
      const std::string b = "b" + std::to_string(bo);
      if (const auto it = R.weights.find(b); it != R.weights.end()) {
        c.weights[b] = it->second;
        c.params.shape[b] = R.params.shape.at(b);
      } else {
        set_real(c, b, R.params.F.at(b), R.params.shape.at(b));
      }
    }
  }
  return c;
}

struct Uses {
  std::map<int, size_t> producer;
  std::map<int, std::vector<size_t>> readers;
  explicit Uses(const std::vector<OpCall>& ops) {
    for (size_t j = 0; j < ops.size(); ++j) {
      producer[ops[j].out] = j;
      for (int v : ops[j].in) readers[v].push_back(j);
    }
  }
  long prod(int v) const { const auto it = producer.find(v); return it == producer.end() ? -1 : long(it->second); }
  std::vector<size_t> of(int v) const { const auto it = readers.find(v); return it == readers.end() ? std::vector<size_t>{} : it->second; }
  long sole(int v) const { const auto r = of(v); return r.size() == 1 ? long(r[0]) : -1; }
};

// 1. embed -> linear (scalars in and out, the embed's only reader): a per-species constant, so the embedding of
// the table T W (+ the linear's bias) in float64, and the linear goes (MACE's first up linear).
bool fold_embed(Lowered& L) {
  auto& ops = L.ops;
  const Uses U(ops);
  std::vector<char> dead(ops.size(), 0);
  bool any = false;
  for (size_t j = 0; j < ops.size(); ++j) {
    OpCall& E = ops[j];
    if (E.kind != "embed" || dead[j]) continue;
    const long jl = U.sole(E.out);
    if (jl < 0 || dead[size_t(jl)]) continue;
    const OpCall& Lin = ops[size_t(jl)];
    const int64_t nel = L.n_elements;
    if (!foldable(Lin) || Lin.in[0] != E.out || !weights_ok(Lin, nel)) continue;
    const auto& eir = E.params.I.at("irreps_out");
    const auto& lin = Lin.params.I.at("irreps_in");
    const auto& lout = Lin.params.I.at("irreps_out");
    if (eir != lin || !all_scalar(eir) || !all_scalar(lout)) continue;
    const std::vector<double> T = real_param(E, "table");
    const size_t D = size_t(ir_dim(eir)), DO = size_t(ir_dim(lout));
    if (T.size() != size_t(nel) * D) continue;
    std::vector<int64_t> ioff(eir.size() / 3, 0), ooff(lout.size() / 3, 0);
    for (size_t b = 1; b < ioff.size(); ++b) ioff[b] = ioff[b - 1] + eir[3 * (b - 1)];
    for (size_t b = 1; b < ooff.size(); ++b) ooff[b] = ooff[b - 1] + lout[3 * (b - 1)];
    std::vector<double> tab(size_t(nel) * DO, 0.0);
    const auto& paths = Lin.params.I.at("paths");
    const bool el = Lin.kind == "elem_linear";
    for (size_t k = 0; k < paths.size() / 2; ++k) {
      const int64_t bi = paths[2 * k], bo = paths[2 * k + 1];
      const size_t MI = size_t(eir[size_t(3 * bi)]), MO = size_t(lout[size_t(3 * bo)]);
      const std::vector<double> w = real_param(Lin, "w" + std::to_string(k));
      for (size_t e = 0; e < size_t(nel); ++e) {
        const double* we = w.data() + (el ? e * MI * MO : 0);
        for (size_t i = 0; i < MI; ++i) {
          const double x = T[e * D + size_t(ioff[size_t(bi)]) + i];
          for (size_t c = 0; c < MO; ++c) tab[e * DO + size_t(ooff[size_t(bo)]) + c] += x * we[i * MO + c];
        }
      }
    }
    if (has_bias(Lin))
      for (int64_t bo : Lin.params.I.at("bias_blocks")) {
        const std::vector<double> b = real_param(Lin, "b" + std::to_string(bo));
        const size_t MO = size_t(lout[size_t(3 * bo)]);
        if (b.size() != MO) throw std::runtime_error("tmace: fold: bias size");
        for (size_t e = 0; e < size_t(nel); ++e)
          for (size_t c = 0; c < MO; ++c) tab[e * DO + size_t(ooff[size_t(bo)]) + c] += b[c];
      }
    set_real(E, "table", std::move(tab), {nel, int64_t(DO)});
    set_int(E, "irreps_out", lout);
    E.out = Lin.out;
    dead[size_t(jl)] = 1;
    any = true;
  }
  drop_ops(L, dead);
  return any;
}

// 2. P -> node_div(., rho) -> R (each the only reader of the last, no biases): a per-node scale commutes with a
// linear map without bias, so R's composition with P reads P's input and the division follows it,
// R(P(x) / d) = (x W_P W_R) / d. One product per path instead of two (MACE's density-normalised message linear and
// its element-dependent skip linear).
bool fold_div(Lowered& L) {
  auto& ops = L.ops;
  const Uses U(ops);
  std::vector<char> dead(ops.size(), 0);
  bool any = false;
  for (size_t jp = 0; jp < ops.size(); ++jp) {
    if (dead[jp] || !foldable(ops[jp]) || has_bias(ops[jp])) continue;
    const long jd = U.sole(ops[jp].out);
    if (jd < 0 || dead[size_t(jd)] || ops[size_t(jd)].kind != "node_div" || ops[size_t(jd)].in.size() != 2 ||
        ops[size_t(jd)].in[0] != ops[jp].out || ops[size_t(jd)].in[1] == ops[jp].out)
      continue;
    const long jr = U.sole(ops[size_t(jd)].out);
    if (jr < 0 || dead[size_t(jr)] || !foldable(ops[size_t(jr)]) || has_bias(ops[size_t(jr)]) ||
        ops[size_t(jr)].in[0] != ops[size_t(jd)].out || !(long(jp) < jd && jd < jr))
      continue;
    const OpCall& P = ops[jp];
    const OpCall& R = ops[size_t(jr)];
    if (P.params.I.at("irreps_out") != R.params.I.at("irreps_in") || !weights_ok(P, L.n_elements) ||
        !weights_ok(R, L.n_elements))
      continue;
    OpCall div = ops[size_t(jd)];
    OpCall c = compose(P, R, P.out, L.n_elements);  // (P's value now holds the undivided composition)
    div.in = {P.out, div.in[1]};
    div.out = R.out;
    ops[size_t(jd)] = std::move(c);
    ops[size_t(jr)] = std::move(div);
    dead[jp] = 1;
    any = true;
  }
  drop_ops(L, dead);
  return any;
}

// 3. A plain linear P (no per-element weights, no bias) read only by linears is composed into each of them; P goes
// (MACE's product linear into the next layer's up and skip linears and the first readout). Only where P does not
// widen its input, so no reader gets more work than it had.
bool fold_into_readers(Lowered& L) {
  auto& ops = L.ops;
  const Uses U(ops);
  std::vector<char> dead(ops.size(), 0);
  bool any = false;
  for (size_t jp = 0; jp < ops.size(); ++jp) {
    const OpCall& P = ops[jp];
    if (dead[jp] || P.kind != "linear" || !foldable(P) || has_bias(P) || !weights_ok(P, L.n_elements)) continue;
    const auto rs = U.of(P.out);
    if (rs.empty()) continue;
    bool ok = true;
    const auto& pp = P.params.I.at("paths");
    for (size_t k = 0; ok && k < pp.size() / 2; ++k)
      ok = blk_mul(P.params.I.at("irreps_in"), pp[2 * k]) <= blk_mul(P.params.I.at("irreps_out"), pp[2 * k + 1]);
    for (size_t i : rs) {
      const OpCall& R = ops[i];
      ok = ok && !dead[i] && foldable(R) && R.in[0] == P.out && i > jp &&
           R.params.I.at("irreps_in") == P.params.I.at("irreps_out") && weights_ok(R, L.n_elements);
    }
    if (!ok) continue;
    for (size_t i : rs) ops[i] = compose(P, ops[i], ops[i].out, L.n_elements);
    dead[jp] = 1;
    any = true;
  }
  drop_ops(L, dead);
  return any;
}

// 4. L1(a + b), where L1 narrows (a plain linear without bias, the add's only reader) and a and b are linears read
// only by the add (no biases): L1 distributes over the add, L1(a) + L1(b), and composes into both arms, which then
// write L1's narrower width; L1 goes (MACE's readout MLP's first linear across the last layer's residual add).
bool fold_through_add(Lowered& L) {
  auto& ops = L.ops;
  const Uses U(ops);
  std::vector<char> dead(ops.size(), 0);
  bool any = false;
  for (size_t ja = 0; ja < ops.size(); ++ja) {
    OpCall& A = ops[ja];
    if (dead[ja] || A.kind != "add" || A.in.size() != 2 || A.in[0] == A.in[1]) continue;
    const long jl = U.sole(A.out);
    if (jl < 0 || dead[size_t(jl)]) continue;
    const OpCall& L1 = ops[size_t(jl)];
    if (L1.kind != "linear" || !foldable(L1) || has_bias(L1) || L1.in[0] != A.out || !weights_ok(L1, L.n_elements) ||
        ir_dim(L1.params.I.at("irreps_out")) >= ir_dim(L1.params.I.at("irreps_in")))
      continue;
    long arm[2];
    bool ok = true;
    for (int t = 0; t < 2; ++t) {
      arm[t] = U.prod(A.in[size_t(t)]);
      ok = ok && arm[t] >= 0 && !dead[size_t(arm[t])] && U.sole(A.in[size_t(t)]) == long(ja);
      if (!ok) break;
      const OpCall& P = ops[size_t(arm[t])];
      ok = foldable(P) && !has_bias(P) && P.params.I.at("irreps_out") == L1.params.I.at("irreps_in") &&
           weights_ok(P, L.n_elements);
    }
    if (!ok) continue;
    for (int t = 0; t < 2; ++t) {
      OpCall& P = ops[size_t(arm[t])];
      P = compose(P, L1, P.out, L.n_elements);
    }
    A.out = L1.out;
    dead[size_t(jl)] = 1;
    any = true;
  }
  drop_ops(L, dead);
  return any;
}
}  // namespace

bool default_lin_fold() {
  if (const char* e = std::getenv("TM_LIN_FOLD")) {
    std::string v(e);
    while (!v.empty() && std::isspace((unsigned char)v.back())) v.pop_back();
    while (!v.empty() && std::isspace((unsigned char)v.front())) v.erase(v.begin());
    if (v == "0") return false;
  }
  return true;
}

void fold_linears(Lowered& L) {
  // Programs whose intermediate values a host reads back by name (polar multipoles, the field's dipole, MACELES
  // charges, joint-embedding features) keep their ops as exported. So do the programs of a model with several heads:
  // a mixed-head batch of the multi-head program (which reads the head index as a node input) must give each structure
  // the bits of its head's single-head program, so neither is folded.
  if (L.long_range || L.field_model || L.les || L.node_inputs || L.multi_head) return;
  fold_embed(L);
  fold_div(L);
  for (int round = 0; round < 8; ++round) {
    const bool a = fold_into_readers(L);
    const bool b = fold_through_add(L);
    if (!a && !b) break;
  }
}

// ---------------------------------------------------------------- weights that round to zero in float32
namespace {
using Irreps3 = std::vector<int64_t>;  // (mul, l, parity) triples
Irreps3 blocks(const Irreps3& ir, size_t n) { return Irreps3(ir.begin(), ir.begin() + std::ptrdiff_t(3 * n)); }

// The scalar part of conv c -> linear l -> scalar symcon s when the weights of all other components round to zero in
// float32. False: the ops stay as they are.
bool prune_chain(OpCall& c, OpCall& l, OpCall& s, bool fp64) {
  for (const OpCall* op : {&c, &l, &s})
    if (!op->weights.empty()) return false;  // borrowed tensors: materialize first
  const Irreps3 mid = l.params.I.at("irreps_in"), ir = l.params.I.at("irreps_out");
  const std::vector<int64_t> ins = c.params.I.at("instructions"), paths = l.params.I.at("paths");
  const size_t np = paths.size() / 2, nb = ir.size() / 3;
  if (nb < 2 || np < 2 || ins.size() != 4 * np || mid.size() != 3 * np || c.params.I.at("irreps_out") != mid ||
      s.params.I.at("irreps_in") != ir || s.params.I.at("irreps_out") != blocks(ir, 1) || ir[1] != 0 || ir[2] != 1 ||
      l.params.I.count("bias_blocks") || l.params.I.count("accumulate_f64") || s.params.I.count("mono1"))
    return false;
  for (size_t b = 1; b < nb; ++b)
    if (ir[3 * b + 1] == 0) return false;
  size_t n = 0;  // paths of the scalars, which come first
  while (n < np && paths[2 * n + 1] == 0) ++n;
  if (n == 0 || n == np) return false;
  for (size_t j = 0; j < np; ++j) {
    const int64_t y = paths[2 * j + 1];
    if (paths[2 * j] != int64_t(j) || ins[4 * j + 1] != int64_t(j) || (j >= n && (y < 1 || y >= int64_t(nb))))
      return false;
    if (j < n) continue;
    for (double w : l.params.F.at("w" + std::to_string(j)))
      if (nonzero_in_fp32(w)) return false;
  }
  const std::vector<int64_t> mono = s.params.I.at("mono0"), idx = s.params.I.at("uidx0");
  const std::vector<double> val = s.params.F.at("uval0");
  const auto& shape = s.params.shape.at("mono0");
  if (shape.size() != 2 || shape[1] < 1 || idx.size() != 3 * val.size()) return false;
  const size_t width = size_t(shape[1]), n_mono = mono.size() / width;
  std::vector<int64_t> killed(n_mono, 0), new_mono;  // left out components of each monomial
  for (size_t m = 0; m < n_mono; ++m) {
    for (size_t k = 0; k < width; ++k) {  // component 0 is the scalar, -1 is padding
      if (mono[m * width + k] < -1) return false;
      killed[m] += mono[m * width + k] > 0;
    }
  }
  std::vector<int64_t> new_id(n_mono, -1), new_idx;
  std::vector<double> new_val;
  for (size_t m = 0; m < n_mono; ++m) {
    if (killed[m]) continue;
    new_id[m] = int64_t(new_mono.size() / width);
    new_mono.insert(new_mono.end(), mono.begin() + std::ptrdiff_t(m * width), mono.begin() + std::ptrdiff_t((m + 1) * width));
  }
  for (size_t q = 0; q < val.size(); ++q) {
    const int64_t m = idx[3 * q + 1];
    if (m < 0 || size_t(m) >= n_mono) return false;
    if (new_id[size_t(m)] < 0) {
      if (fp64 && killed[size_t(m)] < 2) return false;
      continue;
    }
    new_idx.insert(new_idx.end(), {idx[3 * q], new_id[size_t(m)], idx[3 * q + 2]});
    new_val.push_back(val[q]);
  }
  if (new_val.empty()) return false;

  auto ints = [](OpCall& op, const std::string& k, std::vector<int64_t> v, std::vector<int64_t> sh = {}) {
    op.params.shape[k] = sh.empty() ? std::vector<int64_t>{int64_t(v.size())} : std::move(sh);
    op.params.I[k] = std::move(v);
  };
  for (size_t j = n; j < np; ++j) {
    const std::string js = std::to_string(j);
    for (const std::string& k : {"cg_idx" + js, "cg_val" + js, "w" + js})
      for (OpCall* op : {&c, &l}) {
        op->params.I.erase(k);
        op->params.F.erase(k);
        op->params.shape.erase(k);
      }
  }
  ints(c, "irreps_out", blocks(mid, n));
  ints(c, "instructions", std::vector<int64_t>(ins.begin(), ins.begin() + std::ptrdiff_t(4 * n)));
  ints(l, "irreps_in", blocks(mid, n));
  ints(l, "irreps_out", blocks(ir, 1));
  ints(l, "paths", std::vector<int64_t>(paths.begin(), paths.begin() + std::ptrdiff_t(2 * n)));
  ints(s, "irreps_in", blocks(ir, 1));
  const int64_t rows = int64_t(new_mono.size() / width), terms = int64_t(new_val.size());
  ints(s, "mono0", std::move(new_mono), {rows, int64_t(width)});
  ints(s, "uidx0", std::move(new_idx), {terms, 3});
  s.params.shape["uval0"] = {terms};
  s.params.F["uval0"] = std::move(new_val);
  return true;
}

// As in _zero_projection._radial_scale, multiply successive scales and take
// the maximum at sums and between networks that run in parallel.
double radial_scale(const OpCall& op, const std::map<std::string, double>& peaks) {
  if (op.kind == "edge_mlp") {
    const auto& csts = op.params.reals("mlp_csts");
    double product = 1.0;
    for (size_t j = 0; j < csts.size(); ++j) {
      product *= peaks.at(j == 0 ? "w_r" : "w" + std::to_string(j));
      product *= std::max(1.0, std::abs(csts[j]));
    }
    return product;
  }
  const auto& groups = op.params.ints("groups");
  const auto& csts = op.params.reals("csts");
  double largest = 1.0;
  size_t a = 0;
  for (size_t g = 0; g < groups.size(); g += 5) {
    const auto prefix = "g" + std::to_string(g / 5) + "_";
    auto factor = [&](const std::string& name) {
      auto it = peaks.find(prefix + name);
      return it == peaks.end() ? 1.0 : it->second;
    };
    double product = std::max(factor("src"), factor("tgt"));
    for (int64_t j = 0; j < groups[g]; ++j) {
      const auto layer = std::to_string(j);
      product = std::max(product * factor("w" + layer), factor("b" + layer));
      product = std::max(product * factor("lng" + layer), factor("lnb" + layer));
      product *= std::max(1.0, std::abs(csts.at(a++)));
    }
    largest = std::max(largest, product);
  }
  return largest;
}

// Whether large factors could undo a tiny weight in float64 (turbomace._zero_projection.rescaled): the product of the
// largest magnitude in each tensor and each activation factor reaches 2^97, which brings 2^-150 up to half an ulp
// at 1. Also follow the largest factor per op through the graph, accounting for an input repeated in a monomial.
// Magnitudes below 1 count as 1. Values that are not finite count as large.
bool rescaled(const Lowered& L) {
  double gain = 1.0, peak = 1.0;
  std::map<int, double> paths;
  for (const auto& op : L.ops) {
    const bool radial = op.kind == "radial" || op.kind == "edge_mlp";
    std::map<std::string, double> peaks;
    double largest = 1.0;
    for (const auto& [key, v] : op.params.F) {
      // Lowering packs the constants of successive layers in one array. Each can amplify its input.
      if (key == "csts" || key == "mlp_csts") {
        for (double x : v) {
          if (!(std::abs(x) < 0x1p97)) return true;
          largest = std::max(largest, std::abs(x));
          gain *= std::max(1.0, std::abs(x));
          if (gain >= 0x1p97) return true;
        }
        continue;
      }
      double top = 1.0;
      for (double x : v) {
        if (!(std::abs(x) < 0x1p97)) return true;
        top = std::max(top, std::abs(x));
      }
      gain *= top;
      if (gain >= 0x1p97) return true;
      if (radial) {
        // The native parameter arrays also include the cutoff radius and basis
        // frequencies. They are not network weights on the repeated path.
        const bool group = key.size() > 1 && key[0] == 'g' && key[1] >= '0' && key[1] <= '9';
        if (!group && key.rfind("w", 0) != 0) continue;
        peaks[key] = top;
      }
      largest = std::max(largest, top);
    }
    if (radial) largest = std::max(largest, radial_scale(op, peaks));
    double upstream = 1.0;
    for (int id : op.in) {
      auto it = paths.find(id);
      if (it == paths.end()) continue;
      if (op.kind == "conv")
        largest *= it->second;
      else
        upstream = std::max(upstream, it->second);
    }
    largest *= upstream;
    if (op.kind == "symcon" && upstream > 1.0) {
      int64_t width = 1;
      for (const auto& [key, shape] : op.params.shape)
        if (key.rfind("mono", 0) == 0 && shape.size() == 2) width = std::max(width, shape[1]);
      for (int64_t j = 1; j < width; ++j) {
        largest *= upstream;
        if (!std::isfinite(largest)) return true;
      }
    }
    if (!std::isfinite(largest)) return true;
    peak = std::max(peak, largest);
    paths[op.out] = largest;
  }
  // Only a deep or rescaled path needs a second pass over the candidate weights.
  if (peak >= 0x1p97)
    for (const auto& op : L.ops)
      if (op.kind == "linear" || op.kind == "elem_linear" || op.kind == "symcon")
        for (const auto& [key, v] : op.params.F)
          if (key.rfind("w", 0) == 0)
            for (double x : v)
              if (std::abs(x) <= 0x1p-150 && peak * std::abs(x) >= 0x1p-53) return true;
  return false;
}
}  // namespace

void drop_dead_weights(Lowered& L, bool fp64, bool flush) {
  if (!env_on("TM_ZERO_PROJECTION") || L.long_range || L.field_model || L.les) return;
  if (fp64 && rescaled(L)) return;
  std::map<int, int> uses;
  for (const auto& op : L.ops)
    for (int v : op.in) ++uses[v];
  for (size_t j = 0; j + 2 < L.ops.size(); ++j) {
    OpCall &c = L.ops[j], &l = L.ops[j + 1], &s = L.ops[j + 2];
    if (c.kind == "conv" && l.kind == "linear" && s.kind == "symcon" && c.in.size() == 3 &&
        l.in == std::vector<int>{c.out} && s.in == std::vector<int>{l.out} && uses[c.out] == 1 && uses[l.out] == 1 &&
        prune_chain(c, l, s, fp64))
      break;
  }
  if (!fp64 || !flush || !env_on_prefix("TM_FLUSH_SUBNORMAL")) return;
  for (auto& op : L.ops)
    if (op.kind == "linear" || op.kind == "elem_linear" || op.kind == "symcon")
      for (auto& [key, v] : op.params.F)
        if (key[0] == 'w')
          for (double& w : v)
            if (!nonzero_in_fp32(w)) w = 0.0;
}

Lowered read(const std::string& path) { return read(path, nullptr); }

Lowered read(const std::string& path, const char* head) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("tmace: cannot open " + path);
  uint64_t hlen = 0;
  unsigned char lb[8];
  if (!in.read(reinterpret_cast<char*>(lb), 8)) throw std::runtime_error("tmace: " + path + " is too short");
  for (int k = 7; k >= 0; --k) hlen = (hlen << 8) | lb[k];  // little endian
  if (hlen > (uint64_t(1) << 32)) throw std::runtime_error("tmace: implausible header size in " + path);
  std::string htext(size_t(hlen), '\0');
  if (!in.read(htext.data(), std::streamsize(hlen))) throw std::runtime_error("tmace: truncated header in " + path);
  const J header = parse(htext);
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  const J* md = header.find("__metadata__");
  if (!md || !md->has("turbomace")) throw std::runtime_error("tmace: " + path + " has no turbomace metadata");
  J prog = parse(md->at("turbomace").s());
  if (prog.at("format_version").i() > kFormatVersion)
    throw std::runtime_error("tmace: " + path + " uses format version " + std::to_string(prog.at("format_version").i()) +
                             ", this reader supports <= " + std::to_string(kFormatVersion));

  std::map<std::string, Tensor> T;
  for (const auto& [name, info] : header.obj) {
    if (name == "__metadata__") continue;
    Tensor t;
    for (const auto& x : info.at("shape").arr) t.shape.push_back(x.i());
    size_t n = 1;
    for (int64_t s : t.shape) n *= size_t(s);
    const int64_t b = info.at("data_offsets")[0].i(), e = info.at("data_offsets")[1].i();
    if (b < 0 || e < b || size_t(e) > data.size()) throw std::runtime_error("tmace: tensor " + name + " out of range");
    const char* src = data.data() + b;
    const std::string& dt = info.at("dtype").s();
    const size_t bytes = size_t(e - b);
    auto need = [&](size_t w) {
      if (bytes != n * w) throw std::runtime_error("tmace: tensor " + name + " has the wrong size");
    };
    if (dt == "F64") { need(8); decode<double>(src, n, t.f); }
    else if (dt == "F32") { need(4); decode<float>(src, n, t.f); }
    else if (dt == "F16") {
      need(2);
      t.f.resize(n);
      for (size_t k = 0; k < n; ++k) {
        uint16_t h;
        std::memcpy(&h, src + 2 * k, 2);
        t.f[k] = half_to_double(h);
      }
    }
    else if (dt == "I64") { need(8); t.is_int = true; decode_i<int64_t>(src, n, t.i); }
    else if (dt == "I32") { need(4); t.is_int = true; decode_i<int32_t>(src, n, t.i); }
    else if (dt == "I16") { need(2); t.is_int = true; decode_i<int16_t>(src, n, t.i); }
    else if (dt == "I8") { need(1); t.is_int = true; decode_i<int8_t>(src, n, t.i); }
    else if (dt == "U8" || dt == "BOOL") { need(1); t.is_int = true; decode_i<uint8_t>(src, n, t.i); }
    else throw std::runtime_error("tmace: tensor " + name + " has unsupported dtype " + dt);
    T.emplace(name, std::move(t));
  }
  std::map<std::string, TensorView> views;
  for (const auto& [name, t] : T)
    views.emplace(name, TensorView{t.f.data(), t.i.data(), t.is_int ? t.i.size() : t.f.size(), t.shape, t.is_int});
  if (head) select_head(prog, views, head);
  auto lowered = lower_parsed(prog, tensor_lookup(views), default_fusion());
  materialize(lowered);
  return lowered;
}

Lowered lower(const std::string& program_json, const std::map<std::string, TensorView>& T, bool fuse) {
  return lower(program_json, tensor_lookup(T), fuse);
}

Lowered lower(const std::string& program_json, const TensorLookup& lookup, bool fuse) {
  auto lowered = lower_borrowed(program_json, lookup, fuse);
  materialize(lowered);
  return lowered;
}

Lowered lower_borrowed(const std::string& program_json, const TensorLookup& lookup, bool fuse) {
  return lower_parsed(parse(program_json), lookup, fuse);
}

namespace {

Lowered lower_parsed(const J& prog, const TensorLookup& lookup, bool fuse) {
  auto tensor = [&](const J& params, const std::string& role, bool integer = false) {
    const auto& name = params.at(role).s();
    return OpCall::Weight{lookup(name, integer), integer, name};
  };

  Lowered L;
  const J& meta = prog.at("meta");
  for (const auto& z : meta.at("atomic_numbers").arr) L.atomic_numbers.push_back(int(z.i()));
  L.n_elements = int(L.atomic_numbers.size());
  L.sh_lmax = int(meta.at("sh_lmax").i());
  L.r_max = meta.at("r_max").d();
  // a model with several heads (a multi-head program, or one head's program of such a model: meta heads)
  for (const char* k : {"program_heads", "heads"})
    if (const J* h = meta.find(k)) L.multi_head = L.multi_head || h->arr.size() > 1;
  if (meta.has("sh_frame")) {  // edge harmonics frame (turbomace.lowering: "xyz" or PolarMACE's "yzx")
    const std::string f = meta.at("sh_frame").s();
    if (f != "xyz" && f != "yzx") throw std::runtime_error("tmace: edge harmonics frame " + f + " is not supported");
    L.sh_yzx = f == "yzx";
  }

  std::map<std::string, int> ids = {{"Y", 0}, {"r", 1}, {"E", 2}};  // turbomace.lowering.RESERVED
  const J& ops = prog.at("ops");
  for (const auto& op : ops.arr) {
    for (const auto& x : op.at("inputs").arr)
      if (!ids.count(x.s())) ids.emplace(x.s(), int(ids.size()));
    if (!ids.count(op.at("output").s())) ids.emplace(op.at("output").s(), int(ids.size()));
  }
  L.n_values = int(ids.size());
  L.value_ids.resize(ids.size());
  for (const auto& [name, id] : ids) L.value_ids[size_t(id)] = {name, id};

  std::set<std::string> polar_linears;
  if (meta.has("polar")) {
    // Widen the polar readout/field subgraph, retaining fp32 message-passing linears.
    // Use dependencies rather than exporter-generated names so older checkpoints work too.
    std::map<std::string, const J*> producers;
    std::vector<std::string> backbone_roots, polar_roots;
    for (const auto& op : ops.arr) {
      const auto& name = op.at("output").s();
      const auto& kind = op.at("op").s();
      producers[name] = &op;
      if (kind == "conv" || kind == "symcon") backbone_roots.push_back(name);
      if (kind == "fukui" || kind == "lr_feat" || kind == "lr_energy" || kind == "node_mlp" ||
          kind == "dot_uvu" || kind == "scale_uvu") polar_roots.push_back(name);
    }
    auto ancestors = [&](std::vector<std::string> pending) {
      std::set<std::string> seen;
      while (!pending.empty()) {
        const auto name = pending.back();
        pending.pop_back();
        if (!seen.insert(name).second) continue;
        const auto it = producers.find(name);
        if (it != producers.end())
          for (const auto& input : it->second->at("inputs").arr) pending.push_back(input.s());
      }
      return seen;
    };
    polar_linears = ancestors(polar_roots);
    for (const auto& name : ancestors(backbone_roots)) polar_linears.erase(name);
  }

  for (const auto& op : ops.arr) {
    const std::string k = op.at("op").s();
    const J& a = op.at("attrs");
    const J& prm = op.at("params");
    Builder B;
    if (k == "embed") {
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.weight("table", tensor(prm, "table"));
    } else if (k == "linear" || k == "elem_linear") {
      // CPU fp32 polar source maps need wider accumulation before charge normalization.
      // Backends with their own accumulation policy may ignore this lowering hint.
      // Small polar backbones also need wider products: signed charge normalization
      // can amplify BLAS-dependent float32 reduction differences across batch shapes.
      // Keep the dependency-based policy for the wide, expensive backbone maps.
      const bool small_polar = meta.has("polar") && std::all_of(
          a.at("paths").arr.begin(), a.at("paths").arr.end(), [&](const J& path) {
            return a.at("irreps_in").arr.at(size_t(path.arr.at(0).i())).arr.at(0).i() <= 64 &&
                   a.at("irreps_out").arr.at(size_t(path.arr.at(1).i())).arr.at(0).i() <= 64;
          });
      if (small_polar || polar_linears.count(op.at("output").s())) B.i1("accumulate_f64", 1);
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.Ij("paths", a.at("paths"), true);
      for (size_t j = 0; j < a.at("paths").arr.size(); ++j) {
        const auto w = tensor(prm, "w" + std::to_string(j));
        B.weight("w" + std::to_string(j), w);
        if (k == "elem_linear") B.i1("n_el", w.view.shape.at(0));
      }
      if (a.has("bias_blocks") && !a.at("bias_blocks").arr.empty()) {
        B.Ij("bias_blocks", a.at("bias_blocks"));
        for (const auto& bo : a.at("bias_blocks").arr)
          B.weight("b" + std::to_string(bo.i()), tensor(prm, "b" + std::to_string(bo.i())));
      }
    } else if (k == "radial" || k == "edge_mlp") {
      const J &b = a.at("basis"), &c = a.at("cutoff"), &t = a.at("transform");
      const std::string& bt = b.at("type").s();
      if (bt == "bessel") {
        B.i1("basis", 0);
        B.Fj("basis_w", b.at("w"));
        B.f1("prefactor", b.at("prefactor").d());
      } else if (bt == "gaussian") {
        B.i1("basis", 1);
        B.Fj("basis_w", b.at("w"));
        B.f1("gcoeff", b.at("coeff").d());
      } else if (bt == "chebyshev") {
        B.i1("basis", 2);
        B.i1("n_basis", b.at("n").i());
      } else {
        throw std::runtime_error("tmace: unknown radial basis " + bt);
      }
      B.f1("cutoff_rmax", c.at("r_max").d());
      B.i1("cutoff_p", c.at("p").i());
      const std::string& tt = t.at("type").s();
      if (tt == "none") B.i1("transform", 0);
      else if (tt == "agnesi") {
        B.i1("transform", 1);
        B.f1("t_q", t.at("q").d());
        B.f1("t_p", t.at("p").d());
        B.f1("t_a", t.at("a").d());
      } else if (tt == "soft") {
        B.i1("transform", 2);
        B.f1("t_alpha", t.at("alpha").d());
      } else {
        throw std::runtime_error("tmace: unknown radial transform " + tt);
      }
      if (tt != "none") B.Fj("radii", t.at("radii"));
      B.i1("apply_cutoff", a.at("apply_cutoff").i());
      B.i1("n_out", a.at("n_out").i());
      std::vector<int64_t> groups, acts, flags;
      std::vector<double> csts, eps;
      if (k == "edge_mlp") {
        B.f1("r_max", a.at("r_max").d());
        std::vector<int64_t> ma;
        std::vector<double> mc;
        for (const auto& x : a.at("acts").arr) {
          ma.push_back(act_code(x));
          mc.push_back(x.is_null() ? 1.0 : x.at("cst").d());
        }
        B.I("mlp_acts", ma);
        B.F("mlp_csts", mc);
        B.weight("w_r", tensor(prm, "w_r"));
        for (size_t j = 1; j < a.at("acts").arr.size(); ++j)
          B.weight("w" + std::to_string(j), tensor(prm, "w" + std::to_string(j)));
      }
      if (a.has("groups")) {
        size_t g = 0;
        for (const auto& grp : a.at("groups").arr) {
          const bool pair = grp.has("pair_inputs") && grp.at("pair_inputs").d() != 0.0;
          const size_t nl = grp.at("acts").arr.size();
          groups.insert(groups.end(), {int64_t(nl), grp.at("post").s() == "tanh_sq" ? 1 : 0, grp.at("col").i(),
                                       grp.at("ncol").i(), int64_t(pair)});
          const std::string gp = "g" + std::to_string(g) + "_";
          for (size_t j = 0; j < nl; ++j) {
            const J& act = grp.at("acts")[j];
            acts.push_back(act_code(act));
            csts.push_back(act.is_null() ? 1.0 : act.at("cst").d());
            const bool bias = grp.has("bias") && grp.at("bias")[j].d() != 0.0;
            const bool ln = grp.has("ln_eps") && !grp.at("ln_eps")[j].is_null();
            flags.push_back(int64_t(bias));
            flags.push_back(int64_t(ln));
            eps.push_back(ln ? grp.at("ln_eps")[j].d() : 0.0);
            const std::string js = std::to_string(j);
            B.weight(gp + "w" + js, tensor(prm, gp + "w" + js));
            if (bias) B.weight(gp + "b" + js, tensor(prm, gp + "b" + js));
            if (ln) {
              B.weight(gp + "lng" + js, tensor(prm, gp + "lng" + js));
              B.weight(gp + "lnb" + js, tensor(prm, gp + "lnb" + js));
            }
          }
          if (pair) {
            B.weight(gp + "src", tensor(prm, gp + "src"));
            B.weight(gp + "tgt", tensor(prm, gp + "tgt"));
          }
          ++g;
        }
      }
      B.I("groups", groups);
      B.I("acts", acts);
      B.F("csts", csts);
      B.I("lflags", flags);
      B.F("ln_eps", eps);
    } else if (k == "zbl") {
      B.Fj("c", a.at("c"));
      B.Fj("radii", a.at("radii"));
      B.Fj("Z", a.at("Z"));
      B.f1("a_exp", a.at("a_exp").d());
      B.f1("a_prefactor", a.at("a_prefactor").d());
      B.i1("p", a.at("p").i());
    } else if (k == "conv") {
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      std::vector<int64_t> ins;
      size_t j = 0;
      for (const auto& x : a.at("instructions").arr) {
        ins.insert(ins.end(), {x.at("in_block").i(), x.at("out_block").i(), x.at("sh_off").i(), x.at("w_off").i()});
        B.weight("cg_idx" + std::to_string(j), tensor(prm, "cg_idx" + std::to_string(j), true));
        B.weight("cg_val" + std::to_string(j), tensor(prm, "cg_val" + std::to_string(j)));
        ++j;
      }
      B.I("instructions", ins);
    } else if (k == "edge_sum") {
      B.i1("col", a.at("col").i());
    } else if (k == "node_div") {
      B.f1("a", a.at("a").d());
      B.f1("b", a.at("b").d());
    } else if (k == "add") {
    } else if (k == "gate") {
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.i1("n_scalars", a.at("n_scalars").i());
      B.I("acts", {act_code(a.at("act_scalars")), act_code(a.at("act_gates"))});
      B.F("csts", {a.at("act_scalars").at("cst").d(), a.at("act_gates").at("cst").d()});
      B.Ij("gated", a.at("gated"), true);
    } else if (k == "act") {
      const auto it = kAct.find(a.at("fn").s());
      if (it == kAct.end()) throw std::runtime_error("tmace: unknown activation " + a.at("fn").s());
      B.i1("fn", it->second);
      B.f1("cst", a.at("cst").d());
    } else if (k == "symcon") {
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.i1("agnostic", a.at("agnostic").i());
      for (size_t j = 0; j < a.at("blocks").arr.size(); ++j) {
        const std::string js = std::to_string(j);
        B.weight("mono" + js, tensor(prm, "mono" + js, true));
        B.weight("uidx" + js, tensor(prm, "uidx" + js, true));
        B.weight("uval" + js, tensor(prm, "uval" + js));
        B.weight("w" + js, tensor(prm, "w" + js));
      }
    } else if (k == "node_input") {
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      L.node_inputs = true;
    } else if (k == "field_input") {
      L.field_model = true;
      B.flat_irreps("irreps_out", a.at("irreps_out"));  // 1x1o: the system's external field at each atom
    } else if (k == "fukui") {
      B.flat_irreps("irreps", a.at("irreps"));
    } else if (k == "dot_uvu" || k == "scale_uvu") {
      B.flat_irreps("irreps_in1", a.at("irreps_in1"));
      B.flat_irreps("irreps_in2", a.at("irreps_in2"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.Ij("paths", a.at("paths"), true);
      for (size_t j = 0; j < a.at("paths").arr.size(); ++j)
        B.weight("w" + std::to_string(j), tensor(prm, "w" + std::to_string(j)));
    } else if (k == "field_tp") {  // a MACEField field block's coupling, any l: per path K [mi, mo], C [di, 3, do]
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      B.flat_irreps("irreps_out", a.at("irreps_out"));
      B.Ij("paths", a.at("paths"), true);
      for (size_t j = 0; j < a.at("paths").arr.size(); ++j) {
        B.weight("w" + std::to_string(j), tensor(prm, "w" + std::to_string(j)));
        B.weight("c" + std::to_string(j), tensor(prm, "c" + std::to_string(j)));
      }
    } else if (k == "node_mlp") {
      B.Ij("widths", a.at("widths"), true);
      std::vector<int64_t> acts, flags;
      std::vector<double> csts, eps;
      for (size_t j = 0; j < a.at("acts").arr.size(); ++j) {
        const J& act = a.at("acts")[j];
        acts.push_back(act_code(act));
        csts.push_back(act.is_null() ? 1.0 : act.at("cst").d());
        const bool bias = a.at("bias")[j].d() != 0.0, ln = !a.at("ln_eps")[j].is_null();
        flags.push_back(int64_t(bias));
        flags.push_back(int64_t(ln));
        eps.push_back(ln ? a.at("ln_eps")[j].d() : 0.0);
        const std::string js = std::to_string(j);
        B.weight("w" + js, tensor(prm, "w" + js));
        if (bias) B.weight("b" + js, tensor(prm, "b" + js));
        if (ln) {
          B.weight("lng" + js, tensor(prm, "lng" + js));
          B.weight("lnb" + js, tensor(prm, "lnb" + js));
        }
      }
      B.I("acts", acts);
      B.F("csts", csts);
      B.I("lflags", flags);
      B.F("ln_eps", eps);
    } else if (k == "lr_feat" || k == "lr_energy") {
      L.long_range = true;
      B.flat_irreps("irreps_in", a.at("irreps_in"));
      if (k == "lr_feat") B.flat_irreps("irreps_out", a.at("irreps_out"));
      static const std::map<std::string, int64_t> kModes = {
          {"auto", 0}, {"realspace", 1}, {"pbc", 2}, {"slab", 3}, {"mixed_periodic", 4}, {"molecule_in_box", 5}};
      const auto mode = kModes.find(a.at("mode").s());
      if (mode == kModes.end()) throw std::runtime_error("tmace: unknown pbc_handling " + a.at("mode").s());
      // the cell of an open system under 'pbc' / 'slab': "box" (mace-torch's box around the atoms; also when
      // the attribute is missing, as in files written before) or "given" (the structure's cell): flag 8 of the code
      // (polar::H_OPEN_BOX)
      const std::string open_cell = a.has("open_cell") ? a.at("open_cell").s() : std::string("box");
      if (open_cell != "box" && open_cell != "given")
        throw std::runtime_error("tmace: polar open_cell must be 'box' or 'given', not " + open_cell);
      B.i1("mode", mode->second | (open_cell == "box" ? 8 : 0));
      B.i1("multipoles_l", a.at("multipoles_l").i());
      B.i1("field_l", a.at("field_l").i());
      for (const char* key : {"kspace_cutoff", "field_constant", "density_width", "rs_feat_offset",
                              "rs_energy_offset"})
        B.f1(key, a.at(key).d());
      B.i1("field_si", a.at("field_si").d() != 0.0);
      B.i1("energy_si", a.at("energy_si").d() != 0.0);
      for (const char* pre : {"dens", "feat"}) {  // sigma^2 per width, [width][l] prefactors padded to l <= 1
        const J& basis = a.at(std::string(pre) == "dens" ? "density_basis" : "feature_basis");
        B.Fj(std::string(pre) + "_sigma2", basis.at("sigma2"));
        std::vector<double> pref;
        for (const auto& w : basis.at("pref").arr) {
          pref.push_back(w[0].d());
          pref.push_back(w.arr.size() > 1 ? w[1].d() : 0.0);
        }
        B.F(std::string(pre) + "_pref", pref);
      }
      for (const char* key : {"si_feat", "si_energy", "rs_l0", "rs_l1", "rs_tau", "ext_matrix", "norms"}) {
        std::vector<double> v;
        std::vector<int64_t> shape;
        flatten(a.at(key), v, shape, 0);
        B.F(key, v);
      }
    } else if (k == "lr_les") {
      // MACELES latent Ewald summation: the constants of the model's Les module; output_scale is in the
      // program's linear les_q already
      L.les = true;
      for (const char* key : {"sigma", "dl", "coulomb"}) B.f1(key, a.at(key).d());
    } else if (k == "energy") {
      if (a.has("n_heads")) {
        // several heads in one program: inputs are each head's terms (n_scaled scaled, then the unscaled ones)
        // head after head, then the per-atom head index; per-head scales, shifts and e0 [n_heads, n_el]. No scalar
        // scale/shift, so an engine whose energy op knows no heads (CUDA, HIP, Metal) fails to build instead of
        // summing every head's terms.
        const int64_t nh = a.at("n_heads").i();
        const int64_t n_in = int64_t(op.at("inputs").arr.size());
        if (nh < 1 || (n_in - 1) % nh != 0 || a.at("scales").arr.size() != size_t(nh) ||
            a.at("shifts").arr.size() != size_t(nh))
          throw std::runtime_error("tmace: energy op: inconsistent heads");
        B.i1("n_heads", nh);
        B.i1("n_scaled", a.at("n_scaled").i());
        B.Fj("scales", a.at("scales"));
        B.Fj("shifts", a.at("shifts"));
      } else {
        B.i1("n_scaled", a.has("n_scaled") ? a.at("n_scaled").i() : int64_t(op.at("inputs").arr.size()));
        B.f1("scale", a.at("scale").d());
        B.f1("shift", a.at("shift").d());
      }
      B.weight("e0", tensor(prm, "e0"));
    } else {
      throw std::runtime_error("tmace: cannot lower op " + k);
    }
    OpCall c;
    c.kind = k;
    for (const auto& x : op.at("inputs").arr) c.in.push_back(ids.at(x.s()));
    c.out = ids.at(op.at("output").s());
    c.params = std::move(B.p);
    c.weights = std::move(B.weights);
    L.ops.push_back(std::move(c));
  }
  if (fuse) fuse_nl_gate(L);
  return L;
}

}  // namespace

}  // namespace turbomace::tmace

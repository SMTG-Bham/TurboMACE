#pragma once
// TurboMACE engine: executes an exported op program (forward + hand-written VJP).
//
// Internal graph conventions (set up once per neighbour-list version):
//   * nodes are permuted so that each element's atoms are contiguous
//     (enables zero-copy per-element GEMMs);
//   * edges are sorted by receiver (CSR ``row_ptr``) so node reductions are
//     deterministic gathers; a transpose CSR groups edges by sender.
// Feature values are block-major: block b of irreps (mul, l) is a contiguous
// [N, 2l+1, mul] array starting at N * off[b].

#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/precision.hpp"

namespace turbomace {

#ifndef TM_CPU_F32
using real = double;  // feature type of the float64 CPU engine (and host-side CUDA setup)
#endif

// Edges shorter than this (or with a non-finite length) have no defined direction: the engines reject them
// instead of evaluating garbage (zero vector, NaN, or a length that underflows to 0 although the components
// do not).
constexpr double kMinEdgeLength = 1e-12;

struct Irreps {
  struct Block {
    int mul, l, p;
    int64_t off;  // per-node offset of this block
  };
  std::vector<Block> b;
  int64_t dim = 0;  // per-node dimension
  static Irreps from(const std::vector<int64_t>& flat);  // [mul, l, p]*n
  int64_t block_dim(int i) const { return int64_t(2 * b[i].l + 1) * b[i].mul; }
};

// Parameters handed over from Python for one op.
struct Params {
  std::map<std::string, std::vector<int64_t>> I;
  std::map<std::string, std::vector<double>> F;
  std::map<std::string, std::vector<int64_t>> shape;
  const std::vector<int64_t>& ints(const std::string& k) const;
  const std::vector<double>& reals(const std::string& k) const;
  int64_t i(const std::string& k) const { return ints(k).at(0); }
  double f(const std::string& k) const { return reals(k).at(0); }
  bool has(const std::string& k) const { return I.count(k) || F.count(k); }
};

enum class Kind { NodeFeat, NodeScalar, Edge };

TM_PREC_BEGIN
#ifdef TM_CPU_F32
using real = float;  // feature type of the float32 CPU engine
#endif

struct Value {
  Kind kind = Kind::NodeFeat;
  Irreps ir;          // NodeFeat
  int64_t cols = 1;   // Edge / NodeScalar columns
  bool needs_grad = false;
  void* provider = nullptr;  // non-materialised values (radial functions)
  std::vector<real> data, grad;
  int64_t width() const { return kind == Kind::NodeFeat ? ir.dim : cols; }
};
TM_PREC_END

struct Graph {
  int64_t N = 0, E = 0, S = 0;
  int n_el = 0;
  std::vector<int32_t> species;     // internal node order
  std::vector<int32_t> system;      // internal node -> system
  std::vector<int64_t> elem_ptr;    // [n_el+1] node ranges per element
  std::vector<int32_t> sender, receiver;  // internal edge order (sorted by receiver)
  std::vector<int64_t> row_ptr;     // [N+1] edges per receiver
  std::vector<int64_t> send_ptr;    // [N+1] transpose CSR
  std::vector<int64_t> send_edges;  // edge ids grouped by sender (ascending edge id)
  std::vector<double> vec, r, unit;  // [E,3], [E], [E,3] (float64 in every build)
};

TM_PREC_BEGIN
class Engine;
TM_PREC_END

// Build the internal graph (species-sorted nodes, receiver-sorted edges,
// transpose CSR) from user-ordered arrays. Shared by all backends.
void build_graph_host(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                      std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E,
                      int64_t S, const int32_t* species, const int32_t* system,
                      const int32_t* sender, const int32_t* receiver);

TM_PREC_BEGIN
struct Op {
  std::vector<int> in;
  int out = -1;
  virtual ~Op() = default;
  virtual void declare(Engine& eng) = 0;  // shape of the output value
  virtual void prepare(Engine&, const Graph&) {}  // per-graph setup (e.g. spline tables)
  virtual void forward(Engine& eng, const Graph& g) = 0;
  virtual void backward(Engine&, const Graph&) {}
  virtual std::string name() const = 0;
  // Per-atom energy (by model element) that the op leaves out of its feature-precision output so that the
  // engine adds it in float64: element reference energies and the shift can be thousands of eV, which would
  // cost a float32 node energy most of its resolution.
  virtual double node_offset(int /*species*/) const { return 0.0; }
};

std::unique_ptr<Op> make_op(const std::string& kind, std::vector<int> in, int out,
                            const Params& p);
TM_PREC_END

struct Options {
  bool spline = true;        // splined radial functions (else exact MLP)
  double spline_tol = 1e-7;   // max error of the radial splines relative to column max
  double spline_rmin = 0.4;   // below this (unphysical) distance accuracy is not enforced
  int64_t spline_mem_budget = int64_t(512) << 20;

  void validate() const {
    if (!std::isfinite(spline_tol) || spline_tol <= 0)
      throw std::invalid_argument("spline_tol must be finite and positive");
    if (spline_mem_budget < 0)
      throw std::invalid_argument("spline_mem_budget must be nonnegative");
    if (!std::isfinite(spline_rmin) || spline_rmin <= 0)
      throw std::invalid_argument("spline_rmin must be finite and positive");
  }
};

TM_PREC_BEGIN
class Engine {
 public:
  explicit Engine(int n_values, int n_elements, int sh_lmax, double r_max);
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p);
  void set_options(const Options& o) {
    o.validate();
    if (o.spline_rmin >= r_max)
      throw std::invalid_argument("spline_rmin must be below the model cutoff");
    opt = o;
    prepared = false;
  }
  void set_present_elements(const std::vector<int32_t>& els);

  // positions [N,3], species [N] (model element index), system [N] (sorted not
  // required), edges sender/receiver [E] (user node ids), shifts [E,3]
  // (cartesian); outputs are caller-provided buffers.
  // positions, shifts and all outputs are float64 regardless of the feature type
  void compute(int64_t N, int64_t E, int64_t S, const double* positions,
               const int32_t* species, const int32_t* system, const int32_t* sender,
               const int32_t* receiver, const double* shifts, int64_t nl_version,
               bool need_forces, bool need_virial, double* energy, double* forces,
               double* virial, double* node_energy);

  Value& val(int id) { return values.at(id); }
  const std::vector<int64_t>& internal_to_user_nodes() const { return node_perm; }
  // per-atom inputs (user order) for node_input ops, keyed by value id
  void set_input(int id, const std::vector<double>& v) {
    inputs[id] = std::vector<real>(v.begin(), v.end());
  }
  const std::vector<real>& input(int id) const {
    auto it = inputs.find(id);
    static const std::vector<real> empty;
    return it == inputs.end() ? empty : it->second;
  }
  Options opt;
  int sh_lmax;
  double r_max;
  int n_elements;
  std::vector<int32_t> present;  // present elements (model indices); empty = all
  int Y_id = -1, R_id = -1, r_id = -1, E_id = -1;  // well-known values
  double last_spline_error = 0.0;
  // Messages about fallbacks the engine took (e.g. exact radial MLP instead of spline tables);
  // the Python layer turns them into TurboMACEWarning.
  std::vector<std::string> notices;
  void notify(const std::string& m) {
    for (const auto& n : notices)
      if (n == m) return;
    notices.push_back(m);
  }

 private:
  void build_graph(int64_t N, int64_t E, int64_t S, const int32_t* species,
                   const int32_t* system, const int32_t* sender, const int32_t* receiver);
  std::vector<Value> values;
  std::vector<std::unique_ptr<Op>> ops;
  Graph g;
  int64_t graph_version = -1;
  std::vector<int64_t> node_perm, node_inv;  // internal <- user, user <- internal
  std::vector<int64_t> edge_perm;            // internal edge -> user edge
  std::vector<double> g_vec;                 // dE/dvec per internal edge
  std::map<int, std::vector<real>> inputs;
  bool prepared = false;
};
TM_PREC_END

}  // namespace turbomace

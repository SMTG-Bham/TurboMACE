#include "context_lifecycle.cuh"

#include <cassert>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace vanderfast;
namespace {
int current_device = 7;
cudaError_t sync_status = cudaSuccess;
std::vector<int> events;
}
extern "C" cudaError_t cudaGetDevice(int* value) { *value = current_device; return cudaSuccess; }
extern "C" cudaError_t cudaSetDevice(int value) { current_device = value; return cudaSuccess; }
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) { events.push_back(4); return sync_status; }
namespace vanderfast {
Error::Error(ErrorCode code, const std::string& message) : std::runtime_error(message), code_(code) {}
[[noreturn]] void fail(ErrorCode code, const std::string& message) { throw Error(code, message); }
namespace cuda {
[[noreturn]] void throw_cuda_error(cudaError_t, const char*, const char*, int) {
  fail(ErrorCode::CudaRuntime, "injected runtime failure");
}
}
}
struct State {
  std::mutex mutex;
  bool poisoned = false;
  int device = 2;
  int failure = 0;
  struct Neighbors { void invalidate() { events.push_back(5); } } neighbors;
  struct Stream { cudaStream_t get() { return nullptr; } } stream;
  struct Bridge {
    void begin(cudaStream_t, cudaStream_t) { events.push_back(1); }
    void finish(cudaStream_t, cudaStream_t) { events.push_back(3); }
  } bridge;
  std::vector<int> numbers;
  bool first = true;
  bool has_first_part() const { return first; }
  void first_part(const Geometry&, const double*) {
    events.push_back(6);
    inject();
  }
  int run(const Geometry&, unsigned, void*, const double* = nullptr, const DeviceResult* = nullptr, bool = false) {
    events.push_back(2);
    inject();
    return 11;
  }
  void inject() const {
    if (failure == 1) fail(ErrorCode::InvalidGeometry, "invalid");
    if (failure == 2) fail(ErrorCode::CudaRuntime, "runtime");
    if (failure == 3) throw std::bad_alloc();
    if (failure == 4) fail(ErrorCode::OutOfDeviceMemory, "allocation");
  }
};
template<class Call> void error(Call&& call, ErrorCode expected) {
  try { call(); assert(false); } catch (const Error& e) { assert(e.code() == expected); }
}
int main() {
  Geometry geometry;
  DeviceResult output;
  output.energy = 1;
  auto evaluate = [&](State& state) { cuda::evaluate_resident(state, geometry, 0, kEnergy, output, 0, false); };
  State state;
  evaluate(state);
  assert((events == std::vector<int>{1, 2, 3}) && current_device == 7);
  for (int failure : {1, 2, 3, 4}) {
    for (cudaError_t status : {cudaSuccess, cudaErrorLaunchFailure}) {
      State failing;
      failing.failure = failure;
      sync_status = status;
      events.clear();
      try { evaluate(failing); assert(false); } catch (const std::exception&) {}
      assert((events == std::vector<int>{1, 2, 4, 5}));
      assert(failing.poisoned == (failure == 2 || status != cudaSuccess));
      assert(current_device == 7);
      failing.failure = 0;
      sync_status = cudaSuccess;
      if (failing.poisoned) error([&] { evaluate(failing); }, ErrorCode::ContextPoisoned);
      else evaluate(failing); // invalid input/allocation errors leave the context reusable
    }
  }
  // An evaluation in two parts waits for the caller's stream once, and drains what it queued if the first part fails.
  geometry.n_atoms = 1;
  auto prepare = [&](State& state) { return cuda::prepare_resident(state, geometry, 8, 0); };
  state.numbers = {1};
  events.clear();
  assert(prepare(state));
  cuda::evaluate_resident(state, geometry, 8, kEnergy, output, 0, true);
  assert((events == std::vector<int>{1, 6, 2, 3}) && current_device == 7);
  for (int failure : {1, 2, 3, 4}) {
    State failing;
    failing.numbers = {1};
    failing.failure = failure;
    events.clear();
    try { prepare(failing); assert(false); } catch (const std::exception&) {}
    assert((events == std::vector<int>{1, 6, 4, 5}) && current_device == 7);
    assert(failing.poisoned == (failure == 2));
  }
  state.first = false;
  events.clear();
  assert(!prepare(state) && events.empty());
  state.numbers.clear();
  geometry.n_atoms = 0;
  output.energy = 0;
  error([&] { evaluate(state); }, ErrorCode::InvalidArgument);
  output.energy = 1;
  geometry.n_atoms = 1;
  error([&] { evaluate(state); }, ErrorCode::InvalidArgument);
  geometry.n_atoms = 0;
  geometry.positions = reinterpret_cast<const double*>(1);
  error([&] { evaluate(state); }, ErrorCode::InvalidArgument);
  geometry.positions = nullptr;
  assert(events.empty());
  state.mutex.lock();
  std::thread busy([&] { error([&] { evaluate(state); }, ErrorCode::ContextBusy); });
  busy.join();
  state.mutex.unlock();
  assert(events.empty());
  assert(cuda::evaluate_host(state, geometry, kEnergy) == 11);
  for (int failure : {1, 2}) {
    State failing;
    failing.failure = failure;
    events.clear();
    error([&] { cuda::evaluate_host(failing, geometry, kEnergy); },
          failure == 1 ? ErrorCode::InvalidGeometry : ErrorCode::CudaRuntime);
    assert((events == std::vector<int>{2, 5}));
    assert(failing.poisoned == (failure == 2));
  }
}

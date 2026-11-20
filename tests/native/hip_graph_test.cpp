#include "hip_graph.hpp"

#include <functional>
#include <vector>

using turbomace::hip_detail::GraphReplay;
using turbomace::hip_detail::RuntimeError;
using Result = GraphReplay::Result;

struct TestHipGraph { int device; std::vector<std::function<void()>> work; };
struct TestHipGraphExec { int device; std::vector<std::function<void()>> work; };
namespace graph_test {
std::unordered_map<hipStream_t, hipStreamCaptureStatus> capture;
std::unordered_map<hipStream_t, std::vector<std::function<void()>>> pending;
struct Submitted { hipGraphExec_t exec; std::vector<std::function<void()>> work; };
std::unordered_map<hipStream_t, std::vector<Submitted>> inflight;
size_t graph_count = 0, exec_count = 0, begins = 0, ends = 0, launches = 0, updates = 0, instantiates = 0;
bool reject_update = false;
std::string fail_after_launch;
void enqueue(hipStream_t stream, std::function<void()> work) {
  assert(stream && stream->device == hip_test::current_device);
  if (capture[stream] == hipStreamCaptureStatusActive) pending[stream].push_back(std::move(work));
  else { assert(capture[stream] == hipStreamCaptureStatusNone); work(); }
}
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(!stream || stream->device == hip_test::current_device);
  if (const auto status = hip_test::maybe_fail("hipStreamSynchronize"); status != hipSuccess) return status;
  if (stream) {
    assert(graph_test::capture[stream] == hipStreamCaptureStatusNone);
    auto submitted = std::move(graph_test::inflight[stream]);
    graph_test::inflight[stream].clear();
    for (auto& item : submitted) for (auto& work : item.work) work();
  }
  return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
  assert(stream && stream->device == hip_test::current_device && mode == hipStreamCaptureModeRelaxed);
  ++graph_test::begins;
  if (const auto status = hip_test::maybe_fail("hipStreamBeginCapture"); status != hipSuccess) return status;
  assert(graph_test::capture[stream] == hipStreamCaptureStatusNone);
  graph_test::capture[stream] = hipStreamCaptureStatusActive;
  graph_test::pending[stream].clear();
  return hipSuccess;
}
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph) {
  assert(stream && stream->device == hip_test::current_device);
  // An unconditional EndCapture after a failed EndCapture would fail this assertion.
  assert(graph_test::capture[stream] != hipStreamCaptureStatusNone);
  ++graph_test::ends;
  graph_test::capture[stream] = hipStreamCaptureStatusNone;
  *graph = nullptr;
  if (const auto status = hip_test::maybe_fail("hipStreamEndCapture"); status != hipSuccess) return status;
  *graph = new TestHipGraph{hip_test::current_device, std::move(graph_test::pending[stream])};
  ++graph_test::graph_count;
  return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus* status) {
  assert(stream && stream->device == hip_test::current_device);
  if (const auto result = hip_test::maybe_fail("hipStreamIsCapturing"); result != hipSuccess) return result;
  *status = graph_test::capture[stream];
  return hipSuccess;
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
  assert(graph->device == hip_test::current_device);
  --graph_test::graph_count; delete graph; return hipSuccess;
}
hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
  assert(exec->device == hip_test::current_device);
  for (const auto& [stream, submitted] : graph_test::inflight) {
    (void)stream;
    for (const auto& item : submitted) assert(item.exec != exec);
  }
  --graph_test::exec_count; delete exec; return hipSuccess;
}
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, hipGraphNode_t*, char*, size_t) {
  assert(graph->device == hip_test::current_device);
  ++graph_test::instantiates;
  if (const auto status = hip_test::maybe_fail("hipGraphInstantiate"); status != hipSuccess) return status;
  *exec = new TestHipGraphExec{hip_test::current_device, graph->work};
  ++graph_test::exec_count; return hipSuccess;
}
hipError_t hipGraphExecUpdate(hipGraphExec_t exec, hipGraph_t graph, hipGraphNode_t*, hipGraphExecUpdateResult* result) {
  assert(exec->device == hip_test::current_device && graph->device == hip_test::current_device);
  ++graph_test::updates;
  if (const auto status = hip_test::maybe_fail("hipGraphExecUpdate"); status != hipSuccess) return status;
  *result = graph_test::reject_update ? hipGraphExecUpdateErrorTopologyChanged : hipGraphExecUpdateSuccess;
  if (*result == hipGraphExecUpdateSuccess) exec->work = graph->work;
  return hipSuccess;
}
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
  assert(exec->device == hip_test::current_device && stream->device == hip_test::current_device);
  assert(graph_test::capture[stream] == hipStreamCaptureStatusNone);
  ++graph_test::launches;
  // A failing launch may already have executed some work. Never rerun it eagerly.
  const auto status = hip_test::maybe_fail("hipGraphLaunch");
  if (status != hipSuccess) for (auto& work : exec->work) work();
  else graph_test::inflight[stream].push_back({exec,exec->work});
  if (!graph_test::fail_after_launch.empty()) hip_test::inject(graph_test::fail_after_launch.c_str());
  return status;
}

template <class Call> void runtime_failure(Call&& call) {
  bool caught = false;
  try { call(); } catch (const RuntimeError&) { caught = true; }
  assert(caught);
}

int main(int argc, char** argv) {
  if (argc > 1) return turbomace::hip_detail::experimental_graph_enabled() != (std::string(argv[1]) == "1");
  hipStream_t user = nullptr;
  assert(hipStreamCreateWithFlags(&user, hipStreamNonBlocking) == hipSuccess);
  hip_test::current_device = 1;  // Every helper operation restores the caller's device.
  GraphReplay::Key key{};
  int output = 0, callbacks = 0;
  hipStream_t bound = user;
  auto pipeline = [&](hipStream_t stream) {
    struct Restore { hipStream_t& bound; hipStream_t saved; ~Restore() { bound = saved; } } restore{bound,bound};
    bound = stream;
    ++callbacks;
    graph_test::enqueue(stream, [&] { ++output; });
  };
  // Disabled mode makes no HIP resource calls and preserves eager behavior.
  {
    GraphReplay eager(0);
    hip_test::current_device = 0;
    const auto before = hip_test::stream_creates;
    hip_test::last_error = hipErrorInvalidValue;
    assert(eager.run(key,user,pipeline) == Result::EagerDisabled);
    assert(hip_test::stream_creates == before && output == 1 && hip_test::last_error == hipErrorInvalidValue);
    (void)hipGetLastError();
    hip_test::current_device = 1;
  }
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(graph.run(key,user,pipeline) == Result::Captured);
    const auto calls = callbacks;
    assert(graph.run(key,user,pipeline) == Result::Replayed && callbacks == calls);
    assert(output == 4 && graph.ready() && bound == user && hip_test::current_device == 1);
    ++key[0];  // New geometry/key cannot launch the previous executable.
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(!graph.ready());
    assert(graph.run(key,user,pipeline) == Result::Updated);
    graph_test::reject_update = true;
    ++key[1];
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(graph.run(key,user,pipeline) == Result::Reinstantiated);
    graph_test::reject_update = false;
    graph.invalidate();
    assert(!graph.ready());
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    hip_test::inject("hipGraphExecUpdate");
    assert(graph.run(key,user,pipeline) == Result::Reinstantiated);
  }
  assert(graph_test::graph_count == 0 && graph_test::exec_count == 0);
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    const auto previous_output = output;
    auto changed_schedule = [&](hipStream_t stream) {
      assert(graph.callback_active());
      if (stream != user) graph.invalidate();  // May be called by a preparing op.
      pipeline(stream);
    };
    assert(graph.run(key,user,changed_schedule) == Result::EagerFallback);
    assert(output == previous_output + 1 && !graph.ready());
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(graph.run(key,user,pipeline) == Result::Captured);
  }
  for (const char* operation : {"hipEventRecord", "hipStreamWaitEvent"}) {
    const auto previous_output = output;
    {
      GraphReplay graph(0,true);
      assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
      assert(graph.run(key,user,pipeline) == Result::Captured);
      const auto previous_callbacks = callbacks;
      graph_test::fail_after_launch = operation;
      runtime_failure([&] { graph.run(key,user,pipeline); });
      graph_test::fail_after_launch.clear();
      assert(graph.poisoned() && callbacks == previous_callbacks && bound == user);
      // The failing post-launch event has not waited for the queued graph.
      assert(output == previous_output + 2);
    }
    // Destruction drains the queued graph once before releasing its executable.
    assert(output == previous_output + 3 && hip_test::current_device == 1);
  }
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    hip_test::last_error = hipErrorInvalidValue;  // Earlier generic failure.
    hip_test::inject("hipStreamBeginCapture");
    const auto previous_output = output;
    runtime_failure([&] { graph.run(key,user,pipeline); });
    assert(output == previous_output);  // No optional fallback swallowed it.
    hip_test::fail_operation.clear();
  }
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(graph.run(key,user,pipeline) == Result::Captured);
    hip_test::last_error = hipErrorInvalidValue;  // Unrelated later caller error.
  }
  assert(hipGetLastError() == hipErrorInvalidValue);  // Ordinary destruction preserves it.
  // Preparation failures fall back exactly once, with no stale launch or retry loop.
  for (const char* operation : {"hipStreamCreateWithFlags", "hipEventCreateWithFlags", "hipStreamBeginCapture",
                                "hipStreamEndCapture", "hipGraphInstantiate"}) {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    const auto previous_output = output;
    const auto previous_launches = graph_test::launches;
    hip_test::inject(operation);
    assert(graph.run(key,user,pipeline) == Result::EagerFallback);
    assert(output == previous_output + 1 && graph_test::launches == previous_launches);
    assert(graph.run(key,user,pipeline) == Result::EagerFallback);
    assert(output == previous_output + 2 && bound == user && hip_test::current_device == 1);
  }
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    auto invalidated = [&](hipStream_t stream) {
      if (stream == user) return pipeline(stream);
      graph_test::capture[stream] = hipStreamCaptureStatusInvalidated;
      throw RuntimeError("unsupported operation during capture");
    };
    const auto previous_output = output;
    assert(graph.run(key,user,invalidated) == Result::EagerFallback);
    assert(output == previous_output + 1);
  }
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    auto failed_cleanup = [&](hipStream_t) {
      hip_test::inject("hipStreamIsCapturing");
      throw RuntimeError("capture failure followed by unknown capture state");
    };
    const auto previous_output = output;
    runtime_failure([&] { graph.run(key,user,failed_cleanup); });
    assert(graph.poisoned() && output == previous_output && bound == user && hip_test::current_device == 1);
    runtime_failure([&] { graph.run(key,user,pipeline); });
  }
  (void)hipGetLastError();  // Caller acknowledges the failed-cleanup runtime error.
  {
    GraphReplay graph(0,true);
    assert(graph.run(key,user,pipeline) == Result::EagerWarmup);
    assert(graph.run(key,user,pipeline) == Result::Captured);
    const auto previous_output = output, previous_callbacks = callbacks;
    hip_test::inject("hipGraphLaunch");
    runtime_failure([&] { graph.run(key,user,pipeline); });
    assert(output == previous_output + 1 && callbacks == previous_callbacks && graph.poisoned());
    runtime_failure([&] { graph.run(key,user,pipeline); });
    assert(output == previous_output + 1 && bound == user && hip_test::current_device == 1);
  }
  assert(graph_test::graph_count == 0 && graph_test::exec_count == 0);
  assert(hip_test::streams.size() == 1 && hip_test::events.empty());
  hip_test::current_device = 0;
  assert(hipStreamDestroy(user) == hipSuccess);
  assert(hip_test::streams.empty());
  std::puts("HIP graph ownership/recovery checks passed (host stand-ins; no GPU acceptance)");
  return 0;
}

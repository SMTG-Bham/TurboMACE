#pragma once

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

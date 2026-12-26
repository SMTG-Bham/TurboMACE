#include "hip_graph_stub.hpp"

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

// Optional actual-SDK semantic check, compiled only by an explicit developer command.
#include "hip_graph.hpp"

void hip_graph_api_check(int device, hipStream_t stream, void (*pipeline)(hipStream_t)) {
  turbomace::hip_detail::GraphReplay replay(device, true);
  turbomace::hip_detail::GraphReplay::Key key{};
  (void)replay.run(key, stream, pipeline);
  replay.invalidate();
}

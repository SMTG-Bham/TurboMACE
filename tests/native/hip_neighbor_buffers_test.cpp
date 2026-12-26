// The private raw-pointer entry points must validate all spans before launch.
#include "hip_neighbors.hpp"
#include <cassert>

hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }

namespace turbomace {
int assigned = 0, counted = 0, filled = 0;
void hip_nl_assign(int64_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t) {
  ++assigned;
}
void hip_nl_pairs(bool fill, int64_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                  uintptr_t, uintptr_t, double, bool, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                  uintptr_t, uintptr_t, uintptr_t, int64_t, bool) {
  if (fill) ++filled;
  else ++counted;
}
}  // namespace turbomace

int main() {
  using namespace turbomace;
  using namespace turbomace::hip_detail;
  Stream st(0), wrong(1);
  DeviceBuffer<double> x, wrapped;
  DeviceBuffer<NlSys> table;
  DeviceBuffer<int64_t> sys, bin, order, starts, offsets, bad;
  DeviceBuffer<int32_t> wrap, snd, rcv, shift, err;
  x.ensure(6); wrapped.ensure(6); table.ensure(1);
  sys.ensure(2); bin.ensure(2); order.ensure(2); starts.ensure(3); offsets.ensure(2); bad.ensure(1);
  wrap.ensure(6); snd.ensure(2); rcv.ensure(2); shift.ensure(6); err.ensure(1);
  auto reject = [](auto operation) {
    try { operation(); assert(false); } catch (const std::invalid_argument&) {}
  };
  auto assign = [&](hipStream_t stream, uintptr_t out, int64_t n = 2) {
    neighbor_assign(n, uintptr_t(x.p), uintptr_t(sys.p), uintptr_t(table.p), uintptr_t(bin.p),
                    uintptr_t(wrap.p), out, uintptr_t(err.p), uintptr_t(stream), 1);
  };
  assign(st.handle, uintptr_t(wrapped.p));
  reject([&] { assign(wrong.handle, uintptr_t(wrapped.p)); });
  reject([&] { assign(st.handle, uintptr_t(x.p)); });
  reject([&] { assign(st.handle, uintptr_t(wrapped.p) + 1); });
  reject([&] { assign(st.handle, uintptr_t(wrapped.p), 20); });
  reject([&] { assign(st.handle, uintptr_t(wrapped.p), INT64_MAX); });
  assert(assigned == 1);
  auto pairs = [&](bool fill, int64_t edges, uintptr_t output, int64_t bins = 2) {
    neighbor_pairs(fill, 2, uintptr_t(x.p), uintptr_t(sys.p), uintptr_t(table.p), uintptr_t(bin.p),
                   uintptr_t(wrap.p), uintptr_t(wrapped.p), uintptr_t(order.p), uintptr_t(starts.p),
                   2.5, false, uintptr_t(offsets.p), output, fill ? uintptr_t(rcv.p) : 0,
                   fill ? uintptr_t(shift.p) : 0, uintptr_t(err.p), uintptr_t(bad.p), uintptr_t(st.handle),
                   -1, 1, bins, edges);
  };
  pairs(false, 0, 0);
  pairs(true, 2, uintptr_t(snd.p));
  reject([&] { pairs(false, 2, 0); });
  reject([&] { pairs(true, 30, uintptr_t(snd.p)); });
  reject([&] { pairs(true, 2, uintptr_t(rcv.p)); });
  reject([&] { pairs(true, 2, uintptr_t(x.p)); });
  reject([&] { pairs(true, 2, 0); });
  reject([&] { pairs(true, 2, uintptr_t(snd.p), INT64_MAX); });
  assert(counted == 1 && filled == 1);
}

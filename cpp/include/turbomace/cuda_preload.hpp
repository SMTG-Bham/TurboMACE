#pragma once

// Python file loader hint. Each implementation queries one kernel from its own
// translation unit to trigger lazy CUDA code loading. No model state is shared.
namespace turbomace {
namespace f32 {
void preload_modules(int device);
void preload_engine();
void preload_graph();
void preload_conv();
void preload_radial();
}
namespace d64 {
void preload_modules(int device);
void preload_engine();
void preload_graph();
void preload_conv();
void preload_radial();
}
}

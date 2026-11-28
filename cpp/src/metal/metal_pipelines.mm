// Metal backend: pipeline states, run-time shader compilation and the MPS GEMMs (see metal_engine_impl.h).

#include "metal_engine_impl.h"

namespace turbomace {

id<MTLComputePipelineState> MetalEngineImpl::pso(const std::string& name, id<MTLLibrary> from) {
  const std::string key = name + "@" + (from ? std::to_string(reinterpret_cast<uintptr_t>((__bridge void*)from)) : "");
  auto it = psos.find(key);
  if (it != psos.end()) return it->second;
  id<MTLFunction> fn = [(from ? from : lib) newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!fn) fail("kernel " + name + " not found");
  NSError* err = nil;
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) fail("pipeline " + name + ": " + (err ? [[err localizedDescription] UTF8String] : "?"));
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "metal pipeline %-22s max threads/group %4lu  simd width %lu  static tg mem %lu B\n", name.c_str(),
            (unsigned long)[p maxTotalThreadsPerThreadgroup], (unsigned long)[p threadExecutionWidth],
            (unsigned long)[p staticThreadgroupMemoryLength]);
  psos[key] = p;
  pso_names[(__bridge const void*)p] = name;
  return p;
}
// fast_math only for sources without transcendental functions (the specialised conv / symmetric
// contraction kernels are pure multiply-adds): it lets the compiler fuse them into FMAs
id<MTLLibrary> MetalEngineImpl::compile(const std::string& src, const char* what, bool fast_math) {
  NSError* err = nil;
  MTLCompileOptions* o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  o.fastMathEnabled = fast_math ? YES : NO;  // NO: exp/tanh/pow keep their full float32 accuracy
#pragma clang diagnostic pop
  id<MTLLibrary> l = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&err];
  if (!l) fail(std::string("compiling ") + what + " shaders failed: " + (err ? [[err localizedDescription] UTF8String] : "?"));
  return l;
}

void MetalEngineImpl::gemm_mps(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda,
                               Slice B, int64_t ldb, float beta, Slice C, int64_t ldc) {
  ++dispatch_count["MPS gemm"];
  gpu_since_host = true;
  end_encoder();
  if (!cb) cb = [queue commandBuffer];
  ++cb_dispatches;
  @autoreleasepool {
    auto desc = [](int64_t rows, int64_t cols, int64_t ld) {
      return [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows) columns:NSUInteger(cols)
                                                  rowBytes:NSUInteger(ld) * sizeof(float)
                                                  dataType:MPSDataTypeFloat32];
    };
    if (replay && (mps_epoch != epoch || mps_matrices.size() > 4096)) {  // a new graph: its buffers may have moved
      mps_matrices.clear();
      mps_epoch = epoch;
    }
    auto matrix = [&](const Slice& s, int64_t rows, int64_t cols, int64_t ld) -> MPSMatrix* {
      if (!replay) return [[MPSMatrix alloc] initWithBuffer:s.b offset:s.off descriptor:desc(rows, cols, ld)];
      __strong MPSMatrix*& c = mps_matrices[std::make_tuple((__bridge const void*)s.b, s.off, rows, cols, ld)];
      if (!c) c = [[MPSMatrix alloc] initWithBuffer:s.b offset:s.off descriptor:desc(rows, cols, ld)];
      return c;
    };
    MPSMatrix* mA = matrix(A, tA ? k : m, tA ? m : k, lda);
    MPSMatrix* mB = matrix(B, tB ? n : k, tB ? k : n, ldb);
    MPSMatrix* mC = matrix(C, m, n, ldc);
    auto make = [&] {
      return [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                               transposeLeft:tA
                                              transposeRight:tB
                                                  resultRows:NSUInteger(m)
                                               resultColumns:NSUInteger(n)
                                             interiorColumns:NSUInteger(k)
                                                       alpha:double(alpha)
                                                        beta:double(beta)];
    };
    MPSMatrixMultiplication* mm = nil;
    if (replay) {
      if (mps_kernels.size() > 4096) mps_kernels.clear();
      __strong MPSMatrixMultiplication*& c = mps_kernels[std::make_tuple(tA, tB, m, n, k, alpha, beta)];
      if (!c) c = make();
      mm = c;
    } else {
      mm = make();
    }
    [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
  }
}

}  // namespace turbomace

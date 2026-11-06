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
  end_encoder();
  if (!cb) cb = [queue commandBuffer];
  @autoreleasepool {
    auto desc = [](int64_t rows, int64_t cols, int64_t ld) {
      return [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows) columns:NSUInteger(cols)
                                                  rowBytes:NSUInteger(ld) * sizeof(float)
                                                  dataType:MPSDataTypeFloat32];
    };
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A.b offset:A.off descriptor:desc(tA ? k : m, tA ? m : k, lda)];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B.b offset:B.off descriptor:desc(tB ? n : k, tB ? k : n, ldb)];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C.b offset:C.off descriptor:desc(m, n, ldc)];
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                    transposeLeft:tA
                                                                   transposeRight:tB
                                                                       resultRows:NSUInteger(m)
                                                                    resultColumns:NSUInteger(n)
                                                                  interiorColumns:NSUInteger(k)
                                                                            alpha:double(alpha)
                                                                             beta:double(beta)];
    [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
  }
}

}  // namespace turbomace

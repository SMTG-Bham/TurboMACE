// Metal backend: pipeline states, run-time shader compilation and the MPS GEMMs (see metal_engine_impl.h).

#include "metal_engine_impl.h"

namespace turbomace {

id<MTLComputePipelineState> MetalEngineImpl::pso(const std::string& name, id<MTLLibrary> from, bool quintic) {
  const std::string key = name + (quintic ? "#q@" : "@") + (from ? std::to_string(reinterpret_cast<uintptr_t>((__bridge void*)from)) : "");
  auto it = psos.find(key);
  if (it != psos.end()) return it->second;
  NSError* err = nil;
  MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
  [cv setConstantValue:&quintic type:MTLDataTypeBool atIndex:0];  // sp_quintic (spline_msl.inc)
  id<MTLFunction> fn = [(from ? from : lib) newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                                                constantValues:cv
                                                         error:&err];
  if (!fn) fail("kernel " + name + " not found" + (err ? std::string(": ") + [[err localizedDescription] UTF8String] : ""));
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

Slice MetalEngineImpl::mps_scratch(size_t bytes, uint64_t below, uint64_t above) {
  auto fits = [&](size_t off) {
    return off + bytes <= size_t([gemm_scratch.buf length]) &&
           !near_mps_boundary([gemm_scratch.buf gpuAddress] + off, bytes, below, above);
  };
  if (gemm_scratch.buf && fits(gemm_scratch.off)) return Slice{gemm_scratch.buf, gemm_scratch.off};
  // a buffer of the result's size; if that lands near a boundary, one with room for the result on either side of the
  // boundary's window (below it at offset 0, or above it)
  for (size_t len : {bytes, 2 * bytes + size_t(below + above) + 4096}) {
    gemm_scratch.release();
    gemm_scratch.ensure((len + sizeof(float) - 1) / sizeof(float));
    const uint64_t a = [gemm_scratch.buf gpuAddress], b = next_mps_boundary(a, above);
    const size_t past = b + above > a ? size_t((b + above - a + 255) & ~uint64_t(255)) : 0;  // the first offset above it
    for (size_t off : {size_t(0), past})
      if (fits(off)) {
        gemm_scratch.n -= off / sizeof(float);  // the view from off on (bytes() reports it, release drops it)
        gemm_scratch.off = off;
        return Slice{gemm_scratch.buf, off};
      }
  }
  fail("no GEMM scratch buffer away from the 2 GiB GPU address boundaries (a result of " +
       std::to_string(bytes >> 20) + " MiB)");
}

void MetalEngineImpl::gemm_mps(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda,
                               Slice B, int64_t ldb, float beta, Slice C, int64_t ldc) {
  ++dispatch_count["MPS gemm"];
  gpu_since_host = true;
  end_encoder();
  if (!cb) cb = [queue commandBuffer];
  ++cb_dispatches;
  // the result's bytes: m rows ldc floats apart, the last one n wide (see kMpsBoundary)
  const size_t c_bytes = (size_t(m - 1) * size_t(ldc) + size_t(n)) * sizeof(float);
  const uint64_t above = kMpsAbove + 64 * uint64_t(ldc) * sizeof(float);
  const bool guard =
      gemm_guard == 1 || (gemm_guard != 0 && near_mps_boundary([C.b gpuAddress] + C.off, c_bytes, kMpsBelow, above));
  const Slice C_out = C;
  auto blit = [&](const Slice& from, const Slice& to) {
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:from.b sourceOffset:from.off toBuffer:to.b destinationOffset:to.off size:c_bytes];
    [bl endEncoding];
  };
  if (guard) {
    ++dispatch_count["MPS gemm via scratch"];
    C = mps_scratch(c_bytes, kMpsBelow, above);
    if (beta != 0.0f || ldc != n) blit(C_out, C);  // the old values (beta) and the columns between the rows
  }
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
  if (guard) blit(C, C_out);
}

}  // namespace turbomace

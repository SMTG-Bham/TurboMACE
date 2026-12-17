// Shared MSL spline evaluation, included as an adjacent C++ string literal.
R"MSL(
// Spline rows are stored interleaved ([column][coefficients]), so a column is one contiguous read: the four
// coefficients of a cubic, as in the rows of the exact radial mode, or the six of a quintic (MRadial::quintic).
// MetalEngineImpl::pso sets the constant, so each pipeline has only the form it reads.
constant bool sp_quintic [[function_constant(0)]];
constant int sp_nk = sp_quintic ? 6 : 4;
inline fp sp_val(device const fp* row, fp t, long c, long n_out) {
  if (sp_quintic) {
    device const packed_float3* p = (device const packed_float3*)row + 2 * c;
    const float3 a = float3(p[0]), b = float3(p[1]);
    return a.x + t * (a.y + t * (a.z + t * (b.x + t * (b.y + t * b.z))));
  }
  const float4 v = ((device const float4*)row)[c];
  return v.x + t * (v.y + t * (v.z + t * v.w));
}
inline fp sp_der(device const fp* row, fp t, fp ih, long c, long n_out) {
  if (sp_quintic) {
    device const packed_float3* p = (device const packed_float3*)row + 2 * c;
    const float3 a = float3(p[0]), b = float3(p[1]);
    return (a.y + t * (2.0f * a.z + t * (3.0f * b.x + t * (4.0f * b.y + 5.0f * t * b.z)))) * ih;
  }
  const float4 v = ((device const float4*)row)[c];
  return (v.y + t * (2.0f * v.z + 3.0f * t * v.w)) * ih;
}
)MSL"

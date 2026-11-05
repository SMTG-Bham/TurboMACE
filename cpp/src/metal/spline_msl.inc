// Shared MSL spline evaluation, included as an adjacent C++ string literal.
R"MSL(// Spline rows are stored interleaved ([column][4 coefficients]) so one float4 load fetches a column.
inline fp sp_val(device const fp* row, fp t, long c, long n_out) {
  const float4 v = ((device const float4*)row)[c];
  return v.x + t * (v.y + t * (v.z + t * v.w));
}
inline fp sp_der(device const fp* row, fp t, fp ih, long c, long n_out) {
  const float4 v = ((device const float4*)row)[c];
  return (v.y + t * (2.0f * v.z + 3.0f * t * v.w)) * ih;
}
)MSL"

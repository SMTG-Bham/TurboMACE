// Included by the generated HIP convolution translation unit. Each receiver
// owns one block. The same lookup supplies every channel and partition, and
// the same negative row excludes the cutoff edge from both passes.
__global__ void k_hip_conv_locations(DSpline sp, RowRange rows, const int32_t* snd,
                                     const int32_t* species, const int32_t* species_r,
                                     const double* r, int32_t* loc_q, fp* loc_t) {
  const int64_t n = blockIdx.x;
  for (int64_t e = rows.begin[n] + threadIdx.x; e < rows.end[n]; e += blockDim.x) {
    long long q = -1;
    fp t = 0, ih = 0;
    const bool live = sp.locate_q(species[snd[e]], species_r[n], r[e], q, t, ih);
    loc_q[e] = live ? int32_t(q) : -1;
    loc_t[2*e] = t;
    loc_t[2*e+1] = ih;
  }
}

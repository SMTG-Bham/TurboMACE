// Included inside the generated HIP convolution's private namespace, after ConvDev and conv_stage_T.
// One workgroup per (sender, physical-wave-wide slab). Every lane visits exactly the same edges,
// including in an incomplete slab. No cross-workgroup reduction, no wave-local LDS barrier.
template <int Width>
__global__ void k_conv_bwd_send_wave(int64_t N, int64_t NH, int64_t n0, const int32_t* __restrict__ snodes,
                                     ConvDev c, DSpline sp, WSrc ws, const int64_t* __restrict__ send_ptr,
                                     const int32_t* __restrict__ send_edges, int64_t sbase,
                                     const int32_t* __restrict__ rcv, const int64_t* __restrict__ vrow,
                                     const int32_t* __restrict__ species, const double* __restrict__ r,
                                     const fp* __restrict__ Y, int nY, const fp* __restrict__ GO, fp* __restrict__ GH) {
  static_assert(Width == 32 || Width == 64);
  extern __shared__ fp acc[];
  const int64_t b = blockIdx.x;
  const int64_t s = snodes ? snodes[b] : b;
  const int lane = threadIdx.x, u = int(blockIdx.y) * Width + lane, C = c.C;
  const int pitch = C < Width ? C : Width;
  fp* tbuf = acc + int64_t(c.nci) * pitch;
  if (u < C)
    for (int i = 0; i < c.nci; ++i) acc[int64_t(i) * pitch + lane] = 0;
  int par = 0;
  for (int64_t q = send_ptr[b]; q < send_ptr[b + 1]; ++q) {
    const int64_t e = sbase + send_edges[q];
    const int64_t n = rcv ? int64_t(rcv[e]) : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    if (!ws.Wm && !sp.locate(species[s], species[n], r[e], row, t, ih)) continue;  // uniform
    fp* Ts = tbuf + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, lane, Width);
    __syncthreads();
    par ^= 1;  // double buffering protects readers while the next edge is staged
    if (u < C) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
        const fp* go = GO + N * c.out_off[k] + (n - n0) * c.d2[k] * C + u;
        fp* gh = acc + (c.in_off[k] / C) * pitch + lane;
        for (int g = c.sk_ptr[k]; g < c.sk_ptr[k + 1]; ++g) {
          fp a = 0;
          for (int j = c.sg_ptr[g]; j < c.sg_ptr[g + 1]; ++j)
            a += Ts[c.sord_t[j]] * go[int64_t(c.sord_M[j]) * C];
          gh[int64_t(c.sm1[g]) * pitch] += w * a;
        }
      }
    }
  }
  // A lane reads only its own partials, in the same edge order as the block sender.
  if (u < C)
    for (int i = 0; i < c.nci; ++i)
      GH[NH * c.ic_off[i] + (s * c.ic_d[i] + c.ic_m[i]) * int64_t(C) + u] += acc[int64_t(i) * pitch + lane];
}

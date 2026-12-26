// Included in the generated convolution translation unit after ConvDev.
// Each thread owns an entire sender component. Preserve the order of the
// transpose, including for rows with many duplicate sender/receiver pairs.
__global__ void k_conv_gather(int64_t NH, const int32_t* snodes, ConvDev c,
                              const int64_t* send_ptr, const int32_t* send_edges,
                              int64_t base, const fp* edge_grad, fp* grad) {
  const int64_t b = blockIdx.x;
  const int64_t s = snodes ? snodes[b] : b;
  for (int64_t col = threadIdx.x; col < c.in_dim; col += blockDim.x) {
    fp sum = 0;
    for (int64_t q = send_ptr[b]; q < send_ptr[b+1]; ++q)
      sum += edge_grad[(base + send_edges[q]) * c.in_dim + col];
    const int component = int(col / c.C);
    const int64_t dst = NH * c.ic_off[component] +
        (s * c.ic_d[component] + c.ic_m[component]) * c.C + col % c.C;
    grad[dst] += sum;
  }
}

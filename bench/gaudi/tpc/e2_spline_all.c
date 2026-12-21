// E2: spline rows with one member handling every 64-column block of its edges, so per-edge
// scalar loads are amortised over NB blocks and 4*NB independent vector loads are in flight.
// NB is a compile-time constant (as in model-specialised kernels); accumulators stay in registers.
// table is [n_out, 4, n_int]; out[n_out, n_chunks]. Index space: dim 0 = edge chunks.
#ifndef NB
#define NB 20
#endif
void main(tensor table, tensor idx, tensor tt, tensor out, int edges_per_member, int E)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 ct = {0, 0, 0, 0, 0};
    int5 cx = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    for (int m = s[0]; m < e[0]; m++) {
        const int e0 = m * edges_per_member;
        int e1 = e0 + edges_per_member;
        if (e1 > E) e1 = E;
        float64 acc[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) acc[b] = 0;
        for (int ed = e0; ed < e1; ed++) {
            cx[0] = ed;
            const int row = s_i32_ld_g((__global__ int*)gen_addr(cx, idx));
            const float t = s_f32_ld_g((__global__ float*)gen_addr(cx, tt));
            ct[2] = row;
#pragma unroll
            for (int b = 0; b < NB; b++) {
                ct[0] = b * 64;
                ct[1] = 0; float64 A = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 1; float64 B = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 2; float64 C = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 3; float64 D = v_f32_ld_tnsr_b(ct, table);
                acc[b] += A + t * (B + t * (C + t * D));
            }
        }
        co[1] = m;
#pragma unroll
        for (int b = 0; b < NB; b++) {
            co[0] = b * 64;
            v_f32_st_tnsr(co, out, acc[b]);
        }
    }
}

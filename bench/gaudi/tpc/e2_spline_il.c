// E2: spline rows in the interleaved layout: table is [64, 4, n_out/64, n_int] (fastest first), so
// the 4 coefficients of one 64-column block are one contiguous 1 KB run.
// Otherwise as e2_spline.c: (cubic coefficients A..D per row),
// each edge reads one random row; per-edge (row, t) come from two scalar loads.
// Index space: dim 0 = 64-column blocks, dim 1 = edge chunks. out[n_out, n_chunks] = sum over
// the chunk's edges, so writes are negligible.
void main(tensor table, tensor idx, tensor tt, tensor out, int edges_per_member, int E)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 ct = {0, 0, 0, 0, 0};
    int5 cx = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    for (int cb = s[0]; cb < e[0]; cb++) {
        ct[2] = cb;
        co[0] = cb * 64;
        for (int m = s[1]; m < e[1]; m++) {
            const int e0 = m * edges_per_member;
            int e1 = e0 + edges_per_member;
            if (e1 > E) e1 = E;
            float64 acc = 0;
            for (int ed = e0; ed < e1; ed++) {
                cx[0] = ed;
                const int row = s_i32_ld_g((__global__ int*)gen_addr(cx, idx));
                const float t = s_f32_ld_g((__global__ float*)gen_addr(cx, tt));
                ct[3] = row;
                ct[1] = 0; float64 A = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 1; float64 B = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 2; float64 C = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 3; float64 D = v_f32_ld_tnsr_b(ct, table);
                acc += A + t * (B + t * (C + t * D));
            }
            co[1] = m;
            v_f32_st_tnsr(co, out, acc);
        }
    }
}

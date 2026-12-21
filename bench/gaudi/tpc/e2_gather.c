// E2: out[r, :] = in[idx[r], :] for rows of W floats. Index space: dim 0 = row chunks.
void main(tensor in, tensor idx, tensor out, int rows_per_member, int W, int R)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 ci = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    int5 cx = {0, 0, 0, 0, 0};
    for (int m = s[0]; m < e[0]; m++) {
        const int r0 = m * rows_per_member;
        int r1 = r0 + rows_per_member;
        if (r1 > R) r1 = R;
        for (int r = r0; r < r1; r++) {
            cx[0] = r;
            ci[1] = s_i32_ld_g((__global__ int*)gen_addr(cx, idx));
            co[1] = r;
            for (int ch = 0; ch < W; ch += 64) {
                ci[0] = ch;
                co[0] = ch;
                v_f32_st_tnsr(co, out, v_f32_ld_tnsr_b(ci, in));
            }
        }
    }
}

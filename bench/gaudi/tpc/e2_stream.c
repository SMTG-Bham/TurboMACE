// E2: streaming copy of a [C, R] float32 tensor. Index space: dim 0 = row chunks.
void main(tensor in, tensor out, int rows_per_member, int C, int R)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 c = {0, 0, 0, 0, 0};
    for (int m = s[0]; m < e[0]; m++) {
        const int r0 = m * rows_per_member;
        int r1 = r0 + rows_per_member;
        if (r1 > R) r1 = R;
        for (int r = r0; r < r1; r++) {
            c[1] = r;
#pragma unroll 2
            for (int ch = 0; ch < C; ch += 64) {
                c[0] = ch;
                float64 v = v_f32_ld_tnsr_b(c, in);
                v_f32_st_tnsr(c, out, v);
            }
        }
    }
}

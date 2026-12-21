// E1 test kernel: y = alpha * x + beta over a [C, rows] float32 tensor (C fastest).
// Index space: dim 0 = 64-channel vectors, dim 1 = rows.
void main(tensor x, tensor y, float alpha, float beta)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 c = {0, 0, 0, 0, 0};
    for (int d0 = s[0] * 64; d0 < e[0] * 64; d0 += 64) {
        c[0] = d0;
        for (int d1 = s[1]; d1 < e[1]; d1++) {
            c[1] = d1;
            float64 v = v_f32_ld_tnsr_b(c, x);
            v = v * alpha + beta;
            v_f32_st_tnsr(c, y, v);
        }
    }
}

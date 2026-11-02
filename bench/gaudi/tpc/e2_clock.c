// E2 calibration: each index-space member runs `iters` iterations of 16 independent vector MACs
// on registers (one VPU op per bundle when perfectly packed), then stores one vector.
void main(tensor out, int iters)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 c = {0, 0, 0, 0, 0};
    for (int m = s[0]; m < e[0]; m++) {
        float64 a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6, a6 = 7, a7 = 8;
        float64 a8 = 1, a9 = 2, a10 = 3, a11 = 4, a12 = 5, a13 = 6, a14 = 7, a15 = 8;
        const float64 x = 0.999f;
        for (int i = 0; i < iters; i++) {
            a0 = v_f32_mac_b(a0, 0.5f, x, 0, 1, 0);  a1 = v_f32_mac_b(a1, 0.5f, x, 0, 1, 0);
            a2 = v_f32_mac_b(a2, 0.5f, x, 0, 1, 0);  a3 = v_f32_mac_b(a3, 0.5f, x, 0, 1, 0);
            a4 = v_f32_mac_b(a4, 0.5f, x, 0, 1, 0);  a5 = v_f32_mac_b(a5, 0.5f, x, 0, 1, 0);
            a6 = v_f32_mac_b(a6, 0.5f, x, 0, 1, 0);  a7 = v_f32_mac_b(a7, 0.5f, x, 0, 1, 0);
            a8 = v_f32_mac_b(a8, 0.5f, x, 0, 1, 0);  a9 = v_f32_mac_b(a9, 0.5f, x, 0, 1, 0);
            a10 = v_f32_mac_b(a10, 0.5f, x, 0, 1, 0); a11 = v_f32_mac_b(a11, 0.5f, x, 0, 1, 0);
            a12 = v_f32_mac_b(a12, 0.5f, x, 0, 1, 0); a13 = v_f32_mac_b(a13, 0.5f, x, 0, 1, 0);
            a14 = v_f32_mac_b(a14, 0.5f, x, 0, 1, 0); a15 = v_f32_mac_b(a15, 0.5f, x, 0, 1, 0);
        }
        c[1] = m;
        v_f32_st_tnsr(c, out, a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15);
    }
}
